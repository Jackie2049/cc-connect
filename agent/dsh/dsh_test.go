package dsh

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/chenhg5/cc-connect/core"
)

func TestNewDefaults(t *testing.T) {
	// The default command is PATH-checked like gemini's CLI; provide a stub.
	binDir := t.TempDir()
	stub := filepath.Join(binDir, "dsh-jsonrpc-agent")
	if err := os.WriteFile(stub, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	agent, err := New(map[string]any{
		"work_dir":     t.TempDir(),
		"session_root": t.TempDir(),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	a := agent.(*Agent)
	if a.command != "dsh-jsonrpc-agent" {
		t.Errorf("default command = %q", a.command)
	}
	if a.provider != "deepseek-official" {
		t.Errorf("default provider = %q", a.provider)
	}
	if a.model != "deepseek-v4-flash" {
		t.Errorf("default model = %q", a.model)
	}
	if a.Name() != "dsh" {
		t.Errorf("Name = %q", a.Name())
	}
}

func TestNewCustomOptions(t *testing.T) {
	dir := t.TempDir()
	// An absolute path skips the PATH check (remote launcher style).
	fake := filepath.Join(dir, "launcher")
	if err := os.WriteFile(fake, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	agent, err := New(map[string]any{
		"work_dir":     dir,
		"command":      fake,
		"args":         []any{"--flag", "value"},
		"provider":     "custom",
		"model":        "m1",
		"max_tokens":   float64(1024),
		"session_root": dir,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	a := agent.(*Agent)
	if len(a.args) != 2 || a.args[0] != "--flag" || a.args[1] != "value" {
		t.Errorf("args = %v", a.args)
	}
	if a.provider != "custom" || a.model != "m1" || a.maxTokens != 1024 {
		t.Errorf("provider/model/maxTokens = %q/%q/%d", a.provider, a.model, a.maxTokens)
	}
}

func TestNewSSHLauncherSkipsPathCheck(t *testing.T) {
	// command="ssh" is a remote launcher; it must not require a local
	// dsh-jsonrpc-agent binary.
	if _, err := New(map[string]any{
		"work_dir": t.TempDir(),
		"command":  "ssh",
		"args":     []any{"gpu1", "/opt/dsh/dsh-jsonrpc-agent"},
	}); err != nil {
		t.Fatalf("ssh launcher should be accepted without PATH lookup: %v", err)
	}
}

func TestNewMissingCommandFails(t *testing.T) {
	_, err := New(map[string]any{
		"work_dir": t.TempDir(),
		"command":  "definitely-not-a-real-binary-xyz",
	})
	if err == nil || !strings.Contains(err.Error(), "not found") {
		t.Fatalf("expected lookup error, got: %v", err)
	}
}

func TestProviderEnvMapping(t *testing.T) {
	a := &Agent{}
	a.SetProviders([]core.ProviderConfig{
		{Name: "deepseek", APIKey: "sk-test", BaseURL: "https://api.example.com/v1", Model: "deepseek-v4-pro"},
	})
	if err := a.SetProvider("deepseek"); err != nil {
		t.Fatalf("SetProvider: %v", err)
	}
	if a.ActiveProvider() != "deepseek" {
		t.Errorf("ActiveProvider = %q", a.ActiveProvider())
	}
	env := a.envForSession()
	var gotKey, gotURL string
	for _, kv := range env {
		switch {
		case strings.HasPrefix(kv, "DEEPSEEK_API_KEY="):
			gotKey = strings.TrimPrefix(kv, "DEEPSEEK_API_KEY=")
		case strings.HasPrefix(kv, "DEEPSEEK_BASE_URL="):
			gotURL = strings.TrimPrefix(kv, "DEEPSEEK_BASE_URL=")
		}
	}
	if gotKey != "sk-test" || gotURL != "https://api.example.com/v1" {
		t.Errorf("env mapping wrong: key=%q url=%q", gotKey, gotURL)
	}
	if err := a.SetProvider("nope"); err == nil {
		t.Error("SetProvider(unknown) should fail")
	}
}

func TestStartSessionGeneratesAndResumesIDs(t *testing.T) {
	a := &Agent{workDir: t.TempDir(), provider: "p", model: "m"}

	s1, err := a.StartSession(context.Background(), "")
	if err != nil {
		t.Fatalf("StartSession: %v", err)
	}
	defer s1.Close()
	if id := s1.CurrentSessionID(); !strings.HasPrefix(id, "cc-") {
		t.Errorf("fresh session id = %q, want cc- prefix", id)
	}

	s2, err := a.StartSession(context.Background(), core.ContinueSession)
	if err != nil {
		t.Fatalf("StartSession(continue): %v", err)
	}
	defer s2.Close()
	if id := s2.CurrentSessionID(); !strings.HasPrefix(id, "cc-") {
		t.Errorf("continue session id = %q, want fresh cc- id", id)
	}

	s3, err := a.StartSession(context.Background(), "cc-known-id")
	if err != nil {
		t.Fatalf("StartSession(known): %v", err)
	}
	defer s3.Close()
	if id := s3.CurrentSessionID(); id != "cc-known-id" {
		t.Errorf("known session id = %q, want cc-known-id", id)
	}
}

func writeFakeSession(t *testing.T, root, project, id string, age time.Time) {
	t.Helper()
	dir := filepath.Join(root, project, id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "session.jsonl")
	if err := os.WriteFile(path, []byte("{...}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, age, age); err != nil {
		t.Fatal(err)
	}
}

func TestListAndDeleteSessions(t *testing.T) {
	root := t.TempDir()
	now := time.Now()
	writeFakeSession(t, root, "--proj--", "cc-old", now.Add(-2*time.Hour))
	writeFakeSession(t, root, "--proj--", "cc-new", now.Add(-1*time.Hour))
	// Noise that must be ignored: non-session dirs and dirs without a transcript.
	if err := os.MkdirAll(filepath.Join(root, "--proj--", "empty"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "--proj--", "stray.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}

	a := &Agent{sessionRoot: root}
	sessions, err := a.ListSessions(context.Background())
	if err != nil {
		t.Fatalf("ListSessions: %v", err)
	}
	if len(sessions) != 2 {
		t.Fatalf("expected 2 sessions, got %+v", sessions)
	}
	if sessions[0].ID != "cc-new" {
		t.Errorf("sessions must sort newest-first, got %q first", sessions[0].ID)
	}

	if err := a.DeleteSession(context.Background(), "cc-old"); err != nil {
		t.Fatalf("DeleteSession: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "--proj--", "cc-old")); !os.IsNotExist(err) {
		t.Error("session dir should be removed")
	}
	if err := a.DeleteSession(context.Background(), "cc-missing"); err == nil {
		t.Error("deleting an unknown session should fail")
	}
	// Path traversal must be rejected.
	if err := a.DeleteSession(context.Background(), "../cc-new"); err == nil {
		t.Error("path traversal must be rejected")
	}

	a.sessionRoot = ""
	if _, err := a.ListSessions(context.Background()); err == nil {
		t.Error("ListSessions without session_root should fail")
	}
}

func TestProjectMemoryFile(t *testing.T) {
	dir := t.TempDir()
	a := &Agent{workDir: dir}
	if got := a.ProjectMemoryFile(); got != filepath.Join(dir, "DSH.md") {
		t.Errorf("ProjectMemoryFile = %q", got)
	}
}
