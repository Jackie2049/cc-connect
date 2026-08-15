package dsh

// Integration tests against the REAL dsh-jsonrpc-agent runtime. Skipped
// unless DSH_INTEGRATION=1 and the runtime binary exists — the runtime is
// normally obtained with `pip install deepseek-harness-sdk`.
//
// Setup:
//   export DSH_INTEGRATION=1
//   export DSH_INTEGRATION_RUNTIME=<path to dsh-jsonrpc-agent-*>
//   export DSH_CORDIS_CONFIG=<path to bundled cordis.yml>
//   DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL must point at a reachable
//   OpenAI-compatible endpoint (see tests/mock in the PR description).
//
// Run:
//   DSH_INTEGRATION=1 go test ./agent/dsh/ -count=1 -run Integration -v

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/chenhg5/cc-connect/core"
)

func integrationEnv(t *testing.T) (binary string, cordis string) {
	t.Helper()
	if os.Getenv("DSH_INTEGRATION") != "1" {
		t.Skip("set DSH_INTEGRATION=1 to run dsh runtime integration tests")
	}
	binary = os.Getenv("DSH_INTEGRATION_RUNTIME")
	if binary == "" {
		// Best-effort auto-discovery of the bundled runtime via the Python
		// helper package, mirroring the SDK's own resolution.
		out, err := exec.Command("/tmp/dsh-venv/bin/python", "-c",
			"from deepseek_harness_runtime import resolve_bundled_launch_args, bundled_default_config_path; "+
				"print(resolve_bundled_launch_args()[0]); print(bundled_default_config_path())").Output()
		if err != nil {
			t.Skipf("DSH_INTEGRATION_RUNTIME not set and bundled runtime not found: %v", err)
		}
		lines := strings.Split(strings.TrimSpace(string(out)), "\n")
		binary, cordis = strings.TrimSpace(lines[0]), strings.TrimSpace(lines[1])
	}
	if _, err := os.Stat(binary); err != nil {
		t.Fatalf("runtime binary not found: %v", err)
	}
	if cordis == "" {
		cordis = os.Getenv("DSH_CORDIS_CONFIG")
	}
	if cordis == "" {
		// The bundled carrier keeps cordis.yml next to the binary.
		candidate := filepath.Join(filepath.Dir(binary), "cordis.yml")
		if _, err := os.Stat(candidate); err == nil {
			cordis = candidate
		}
	}
	return binary, cordis
}

func newIntegrationAgent(t *testing.T) (*Agent, string) {
	t.Helper()
	binary, _ := integrationEnv(t)

	workDir := t.TempDir()
	sessionRoot := t.TempDir()

	// env flows through opts exactly like a real config.toml; the engine
	// later calls SetSessionEnv, which must NOT clobber these.
	agent, err := New(map[string]any{
		"work_dir":     workDir,
		"command":      binary,
		"session_root": sessionRoot,
		"provider":     "deepseek-official",
		"model":        "mock-model",
		"env": map[string]any{
			"DEEPSEEK_API_KEY":  "sk-mock",
			"DEEPSEEK_BASE_URL": mockLLMBaseURL(),
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	a := agent.(*Agent)

	// Provider credentials through the cc-connect provider mechanism too.
	a.SetProviders([]core.ProviderConfig{{
		Name: "deepseek-official", APIKey: "sk-mock", BaseURL: mockLLMBaseURL(), Model: "mock-model",
	}})
	_ = a.SetProvider("deepseek-official")
	return a, sessionRoot
}

func mockLLMBaseURL() string {
	if v := os.Getenv("DSH_INTEGRATION_BASE_URL"); v != "" {
		return v
	}
	return "http://127.0.0.1:18234/v1"
}

func TestIntegrationFullTurnWithToolCall(t *testing.T) {
	a, sessionRoot := newIntegrationAgent(t)

	sess, err := a.StartSession(context.Background(), "")
	if err != nil {
		t.Fatalf("StartSession: %v", err)
	}
	defer sess.Close()

	if err := sess.Send("Say the integration phrase.", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}

	var events []core.Event
	deadline := time.After(120 * time.Second)
	for {
		select {
		case evt, ok := <-sess.Events():
			if !ok {
				t.Fatalf("events channel closed early; got %+v", events)
			}
			events = append(events, evt)
			if evt.Type == core.EventResult && evt.Done {
				goto done
			}
		case <-deadline:
			t.Fatalf("timed out; events so far: %+v", summarize(events))
		}
	}
done:
	res := events[len(events)-1]
	if res.Error != nil {
		t.Fatalf("turn ended with error: %v", res.Error)
	}

	var toolUse *core.Event
	var toolResult *core.Event
	var finalText *core.Event
	for i := range events {
		switch events[i].Type {
		case core.EventToolUse:
			if toolUse == nil {
				toolUse = &events[i]
			}
		case core.EventToolResult:
			if toolResult == nil {
				toolResult = &events[i]
			}
		case core.EventText:
			finalText = &events[i]
		}
	}
	if toolUse == nil {
		t.Errorf("expected a tool_use event (mock asks bash to run echo); events: %+v", summarize(events))
	} else {
		t.Logf("tool_use: name=%q input=%q", toolUse.ToolName, toolUse.ToolInput)
	}
	if toolResult == nil {
		t.Errorf("expected a tool_result event; events: %+v", summarize(events))
	} else if !strings.Contains(toolResult.Content, "integration-ok") {
		t.Errorf("tool_result should contain the actual bash output \"integration-ok\", got: %q", toolResult.Content)
	}
	if finalText == nil || !strings.Contains(finalText.Content, "mock model final response") {
		t.Errorf("final text missing or wrong: %+v", finalText)
	}

	// The runtime must have persisted the session transcript.
	sid := sess.CurrentSessionID()
	if !strings.HasPrefix(sid, "cc-") {
		t.Errorf("session id = %q", sid)
	}
	transcript := findTranscript(t, sessionRoot, sid)
	if transcript == "" {
		t.Fatalf("no session.jsonl persisted under %s for %s", sessionRoot, sid)
	}
	if !strings.HasSuffix(transcript, ".zstd") {
		data, err := os.ReadFile(transcript)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(data), "Say the integration phrase.") {
			t.Errorf("transcript does not contain the user prompt")
		}
	} else {
		t.Logf("transcript is zstd-compressed (%s), skipping content check", filepath.Base(transcript))
	}

	// ListSessions must surface the persisted session.
	sessions, err := a.ListSessions(context.Background())
	if err != nil {
		t.Fatalf("ListSessions: %v", err)
	}
	found := false
	for _, s := range sessions {
		if s.ID == sid {
			found = true
		}
	}
	if !found {
		t.Errorf("ListSessions did not include %q: %+v", sid, sessions)
	}
}

func TestIntegrationMultiTurnConversation(t *testing.T) {
	a, _ := newIntegrationAgent(t)

	sess, err := a.StartSession(context.Background(), "")
	if err != nil {
		t.Fatalf("StartSession: %v", err)
	}
	defer sess.Close()
	sid := sess.CurrentSessionID()

	for i, msg := range []string{"first question", "second question"} {
		if err := sess.Send(msg, nil, nil); err != nil {
			t.Fatalf("Send %d: %v", i, err)
		}
		done := false
		deadline := time.After(120 * time.Second)
		for !done {
			select {
			case evt := <-sess.Events():
				if evt.Type == core.EventResult && evt.Done {
					if evt.Error != nil {
						t.Fatalf("turn %d failed: %v", i, evt.Error)
					}
					done = true
				}
			case <-deadline:
				t.Fatalf("turn %d timed out", i)
			}
		}
	}

	// Same session id across turns and the runtime process stayed alive.
	if got := sess.CurrentSessionID(); got != sid {
		t.Errorf("session id drifted: %q vs %q", got, sid)
	}
	if !sess.Alive() {
		t.Error("runtime should remain alive between turns")
	}
}

// TestIntegrationRemoteLauncherForm proves the ssh-style launcher shape
// works by driving the runtime through `sh -c`, the same argv pattern an
// `ssh host dsh-jsonrpc-agent` remote config would produce.
func TestIntegrationRemoteLauncherForm(t *testing.T) {
	binary, cordis := integrationEnv(t)

	workDir := t.TempDir()
	sessionRoot := t.TempDir()
	extra := []string{
		"DEEPSEEK_API_KEY=sk-mock",
		"DEEPSEEK_BASE_URL=" + mockLLMBaseURL(),
	}
	if cordis != "" {
		extra = append(extra, "DSH_CORDIS_CONFIG="+cordis)
	}

	agent, err := New(map[string]any{
		"work_dir":     workDir,
		"command":      "sh",
		"args":         []any{"-c", fmt.Sprintf("exec %q", binary)},
		"session_root": sessionRoot,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	a := agent.(*Agent)
	a.SetSessionEnv(extra)

	sess, err := a.StartSession(context.Background(), "cc-remote-form")
	if err != nil {
		t.Fatalf("StartSession: %v", err)
	}
	defer sess.Close()

	if err := sess.Send("hello via launcher", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	deadline := time.After(120 * time.Second)
	for {
		select {
		case evt := <-sess.Events():
			if evt.Type == core.EventResult && evt.Done {
				if evt.Error != nil {
					t.Fatalf("launcher-form turn failed: %v", evt.Error)
				}
				if evt.SessionID != "cc-remote-form" {
					t.Errorf("session id = %q, want cc-remote-form", evt.SessionID)
				}
				return
			}
		case <-deadline:
			t.Fatal("timed out")
		}
	}
}

// ── helpers ──────────────────────────────────────────────────────

func findTranscript(t *testing.T, root, sid string) string {
	t.Helper()
	projects, err := os.ReadDir(root)
	if err != nil {
		return ""
	}
	for _, p := range projects {
		if !p.IsDir() {
			continue
		}
		for _, name := range []string{"session.jsonl", "session.jsonl.zstd"} {
			candidate := filepath.Join(root, p.Name(), sid, name)
			if _, err := os.Stat(candidate); err == nil {
				return candidate
			}
		}
	}
	return ""
}

func summarize(events []core.Event) []string {
	out := make([]string, 0, len(events))
	for _, e := range events {
		s := string(e.Type)
		if e.ToolName != "" {
			s += ":" + e.ToolName
		}
		if e.Error != nil {
			s += ":" + e.Error.Error()
		}
		out = append(out, s)
	}
	return out
}
