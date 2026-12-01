package runner

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/endgame-labs/understudy/bench/internal/ds"
)

func TestNormalizeSystem(t *testing.T) {
	cases := map[string]string{"hunch": "hunch", "understudent": "understudent-deep",
		"understudent:probe": "understudent-probe", "understudent-neighbors": "understudent-neighbors"}
	for in, want := range cases {
		if got, err := NormalizeSystem(in); err != nil || got != want {
			t.Errorf("%s: %s %v", in, got, err)
		}
	}
	for _, bad := range []string{"understudent:bert", "jev", ""} {
		if _, err := NormalizeSystem(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
	if SystemName("understudent-neighbors", "split") != "understudent-neighbors-split" {
		t.Error("split name")
	}
}

func TestLastJSONObject(t *testing.T) {
	pretty := "progress 1/2\n{\"a\": 1}\nmore\n{\n  \"items\": 20,\n  \"x\": {\n    \"y\": null\n  }\n}\n"
	if got := string(LastJSONObject([]byte(pretty))); got != `{"items":20,"x":{"y":null}}` {
		t.Fatalf("pretty: %s", got)
	}
	if got := string(LastJSONObject([]byte("log\n{\"system\": \"hunch\", \"n\": 3}\n"))); got != `{"system":"hunch","n":3}` {
		t.Fatalf("one line: %s", got)
	}
	if LastJSONObject([]byte("Traceback\nValueError: x\n")) != nil {
		t.Fatal("found an object in a traceback")
	}
}

func TestUnderstudyExtraAddsEncodeCache(t *testing.T) {
	c := Config{Root: "/r", UnderstudyArgs: []string{"--target", "0.97"}}
	if got := strings.Join(c.UnderstudyExtra(), " "); got != "--target 0.97" {
		t.Fatal(got)
	}
	c.EncodeCache = ".claude/scratch/x"
	if got := strings.Join(c.UnderstudyExtra(), " "); got != "--target 0.97 --encode-cache /r/.claude/scratch/x" {
		t.Fatal(got)
	}
	c.EncodeCache = "/abs"
	if got := c.UnderstudyExtra(); got[len(got)-1] != "/abs" || len(c.UnderstudyArgs) != 2 {
		t.Fatal(got, c.UnderstudyArgs)
	}
}

func TestNewUnderstudentSystemNamesAreAccepted(t *testing.T) {
	for _, n := range []string{"shape", "blend", "memo", "net", "checklist"} {
		for _, spec := range []string{"understudent:" + n, "understudent-" + n} {
			got, err := NormalizeSystem(spec)
			if err != nil || got != "understudent-"+n {
				t.Fatalf("%s: %q %v", spec, got, err)
			}
		}
	}
}

func TestHunchIsAnOptionalBaseline(t *testing.T) {
	for _, s := range DefaultSystems {
		if s == "hunch" {
			t.Fatal("hunch must not be a default system")
		}
	}
	if n, err := NormalizeSystem("hunch"); err != nil || n != "hunch" {
		t.Fatalf("hunch still selectable: %q %v", n, err)
	}
}

// A system that fails makes the run fail (so CI catches it), after every other system has run.
func TestAFailedSystemFailsTheRun(t *testing.T) {
	root := t.TempDir()
	src := filepath.Join("..", "..", "..", "data", "tool_failed")
	dst := filepath.Join(root, "data", "tool_failed")
	if err := os.MkdirAll(dst, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"question.json", "items.jsonl", "lead.rune.jsonl"} {
		b, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dst, f), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// a stand-in binary: deep fails (no model), as it does with no checkpoint fetched
	bin := filepath.Join(root, "understudy")
	script := "#!/bin/sh\ncase \"$*\" in *deep*) echo 'Error: no EmbeddingGemma 2 model found' >&2; exit 1;; esac\nexit 0\n"
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	var logs []string
	c := Config{Root: root, Run: "r", Lead: "rune", Datasets: []string{"tool_failed"}, Systems: []string{"understudent-keywords", "understudent-deep"},
		Modes: []string{"replay"}, UnderstudyBin: bin, Parallel: 1, Log: func(f string, a ...any) { logs = append(logs, fmt.Sprintf(f, a...)) }}
	err := Run(context.Background(), c)
	if err == nil || !strings.Contains(err.Error(), "understudent-deep") {
		t.Fatalf("want a failure naming deep, got %v\n%s", err, strings.Join(logs, "\n"))
	}
	if _, serr := os.Stat(ds.RunPath(root, "r", "tool_failed", "timing.understudent-keywords.json")); serr != nil {
		t.Errorf("the other system still ran: %v", serr)
	}
}
