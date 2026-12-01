//! Files that hold traffic-derived data (snapshots, the capture log, the rules LLM cache, and the encode cache) are
//! private to the user that runs Understudy: directories are created `0700` and files `0600`, whatever the umask. On
//! platforms without Unix permissions these are the ordinary calls.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

/// Mode of a directory Understudy creates for traffic-derived data.
pub const DIR_MODE: u32 = 0o700;
/// Mode of a file Understudy creates for traffic-derived data.
pub const FILE_MODE: u32 = 0o600;

/// Create `dir` and any missing parents (each new one `0700`), then make `dir` itself `0700`.
pub fn create_dir_all(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        std::fs::DirBuilder::new().recursive(true).mode(DIR_MODE).create(dir)?;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(DIR_MODE))
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(dir)
    }
}

/// Open a file for appending, creating it `0600`; an existing file is made `0600` too.
pub fn append(path: &Path) -> io::Result<File> {
    let mut o = OpenOptions::new();
    o.create(true).append(true);
    open(o, path)
}

/// Create (or truncate) a file, `0600`.
pub fn create(path: &Path) -> io::Result<File> {
    let mut o = OpenOptions::new();
    o.create(true).write(true).truncate(true);
    open(o, path)
}

fn open(mut o: OpenOptions, path: &Path) -> io::Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        o.mode(FILE_MODE);
        let f = o.open(path)?;
        f.set_permissions(std::fs::Permissions::from_mode(FILE_MODE))?;
        Ok(f)
    }
    #[cfg(not(unix))]
    {
        o.open(path)
    }
}
