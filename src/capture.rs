//! The capture log's file: whole JSONL records appended under one lock, optional size-based rotation with a bounded number
//! of kept segments (`--capture-max-mib`, `--capture-keep`), and reopening at its path for external rotation (`SIGHUP`).
//!
//! Rotation renames `FILE.(K-1)` to `FILE.K`, ..., `FILE` to `FILE.1`, and starts a new `FILE`, before a record that
//! would take the active file past the limit, so a record is never split across segments. A record larger than the limit
//! goes whole into a segment of its own. Every file is created `0600` (`private.rs`).

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The capture log: the active file and its rotation policy.
pub struct CaptureLog {
    path: PathBuf,
    /// Rotate before the active file would grow past this many bytes; None never rotates.
    max_bytes: Option<u64>,
    /// Rotated segments kept (`FILE.1` to `FILE.K`); older ones are removed.
    keep: usize,
    inner: Mutex<Active>,
}

struct Active {
    w: BufWriter<File>,
    /// Bytes in the active file: its size when opened plus what was written since.
    size: u64,
}

fn open_active(path: &Path) -> io::Result<Active> {
    let f = crate::private::append(path)?;
    let size = f.metadata()?.len();
    Ok(Active { w: BufWriter::new(f), size })
}

impl CaptureLog {
    /// Open (or create, `0600`) the log at `path` for appending.
    pub fn open(path: &Path, max_bytes: Option<u64>, keep: usize) -> io::Result<Self> {
        let active = open_active(path)?;
        Ok(CaptureLog { path: path.to_path_buf(), max_bytes: max_bytes.filter(|&m| m > 0), keep, inner: Mutex::new(active) })
    }

    /// The path of rotated segment `n` (`FILE.n`).
    pub fn segment(path: &Path, n: usize) -> PathBuf {
        let mut s = path.as_os_str().to_owned();
        s.push(format!(".{n}"));
        PathBuf::from(s)
    }

    /// Append one record (a line that ends in `\n`) and flush it, rotating first when it would take the active file past
    /// the limit. A failed rotation keeps writing to the current file.
    pub fn write_line(&self, line: &[u8]) -> io::Result<()> {
        let mut a = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(max) = self.max_bytes {
            if a.size > 0 && a.size + line.len() as u64 > max {
                if let Err(e) = self.rotate(&mut a) {
                    eprintln!("understudy: rotating the capture log {}: {e}", self.path.display());
                }
            }
        }
        a.w.write_all(line)?;
        a.w.flush()?;
        a.size += line.len() as u64;
        Ok(())
    }

    /// Shift the segments, move the active file to `FILE.1` (or remove it when `keep` is 0), and open a new one.
    fn rotate(&self, a: &mut Active) -> io::Result<()> {
        a.w.flush()?;
        // segments past the bound, including any a larger --capture-keep left before
        for n in self.stale_segments() {
            std::fs::remove_file(Self::segment(&self.path, n))?;
        }
        for i in (1..self.keep).rev() {
            let from = Self::segment(&self.path, i);
            if from.exists() {
                std::fs::rename(&from, Self::segment(&self.path, i + 1))?;
            }
        }
        if self.keep == 0 {
            std::fs::remove_file(&self.path)?;
        } else {
            std::fs::rename(&self.path, Self::segment(&self.path, 1))?;
        }
        *a = open_active(&self.path)?;
        Ok(())
    }

    /// The numbers of the segments `FILE.n` beside the log with `n` past `keep`.
    fn stale_segments(&self) -> Vec<usize> {
        let (Some(name), parent) = (self.path.file_name().and_then(|n| n.to_str()), self.path.parent()) else { return vec![] };
        let dir = match parent {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let Ok(entries) = std::fs::read_dir(dir) else { return vec![] };
        entries
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter_map(|f| {
                let s = f.strip_prefix(name)?.strip_prefix('.')?;
                let n: usize = s.parse().ok()?;
                // `FILE.7` only: not `FILE.07`, `FILE.+7`, or `FILE.7.gz`
                (s == n.to_string() && n > self.keep).then_some(n)
            })
            .collect()
    }

    /// Close the active file and open the log's path again (created `0600` when missing): after an external tool renamed
    /// the file, records go to a new file at the path. On failure the current file stays in use.
    pub fn reopen(&self) -> io::Result<()> {
        let mut a = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        a.w.flush()?;
        *a = open_active(&self.path)?;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("understudy-capture-{name}-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn lines(p: &Path) -> Vec<String> {
        std::fs::read_to_string(p).map(|s| s.lines().map(String::from).collect()).unwrap_or_default()
    }

    #[test]
    fn rotation_keeps_whole_records_and_the_bound() {
        let d = tmp("rotate");
        let p = d.join("c.jsonl");
        let log = Arc::new(CaptureLog::open(&p, Some(1000), 3).unwrap());
        let threads: Vec<_> = (0..8)
            .map(|t| {
                let log = log.clone();
                std::thread::spawn(move || {
                    for i in 0..50 {
                        log.write_line(format!("{{\"t\":{t},\"i\":{i},\"pad\":\"{}\"}}\n", "x".repeat(40)).as_bytes()).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert!(p.exists() && CaptureLog::segment(&p, 3).exists());
        assert!(!CaptureLog::segment(&p, 4).exists(), "at most 3 rotated segments");
        for f in [p.clone(), CaptureLog::segment(&p, 1), CaptureLog::segment(&p, 2), CaptureLog::segment(&p, 3)] {
            assert!(std::fs::metadata(&f).unwrap().len() <= 1000, "{}", f.display());
            for l in lines(&f) {
                assert!(serde_json::from_str::<serde_json::Value>(&l).unwrap().is_object(), "{l}");
            }
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_record_over_the_limit_is_written_whole_and_keep_zero_discards() {
        let d = tmp("big");
        let p = d.join("c.jsonl");
        let log = CaptureLog::open(&p, Some(10), 0).unwrap();
        log.write_line(b"{\"a\":\"0123456789abcdef\"}\n").unwrap();
        log.write_line(b"{\"b\":1}\n").unwrap();
        assert_eq!(lines(&p), vec!["{\"b\":1}"]);
        assert!(!CaptureLog::segment(&p, 1).exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn reopen_follows_an_external_rename() {
        let d = tmp("reopen");
        let p = d.join("c.jsonl");
        let log = CaptureLog::open(&p, None, 0).unwrap();
        log.write_line(b"{\"n\":1}\n").unwrap();
        std::fs::rename(&p, d.join("old.jsonl")).unwrap();
        log.write_line(b"{\"n\":2}\n").unwrap();
        log.reopen().unwrap();
        log.write_line(b"{\"n\":3}\n").unwrap();
        assert_eq!(lines(&d.join("old.jsonl")), vec!["{\"n\":1}", "{\"n\":2}"]);
        assert_eq!(lines(&p), vec!["{\"n\":3}"]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o600);
        }
        std::fs::remove_dir_all(&d).unwrap();
    }
}
