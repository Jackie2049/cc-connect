package dsh

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/chenhg5/cc-connect/core"
)

// ── mock SDK runtime ─────────────────────────────────────────────
//
// The test binary re-executes itself as a scriptable dsh-jsonrpc-agent
// replacement (same pattern as agent/claudecode's TestHelperProcess).
// Behavior is selected by `mode`; every session/prompt is appended to the
// file in DSH_TEST_LOG so tests can assert on what the agent sent.

func dshHelperCommand(mode string, logPath string) *exec.Cmd {
	cmd := exec.Command(os.Args[0], "-test.run=TestDSHRuntimeHelper", "--", mode)
	cmd.Env = append(os.Environ(),
		"GO_WANT_HELPER_PROCESS=1",
		"DSH_TEST_LOG="+logPath,
	)
	return cmd
}

func helperWriteLine(v any) {
	data, _ := json.Marshal(v)
	fmt.Fprintf(os.Stdout, "%s\n", data)
}

func helperNotify(method string, params map[string]any) {
	helperWriteLine(map[string]any{"jsonrpc": "2.0", "method": method, "params": params})
}

func helperSessionEvent(sessionID, eventType string, data map[string]any) {
	helperNotify("session.event", map[string]any{
		"sessionId": sessionID,
		"event":     map[string]any{"type": eventType, "data": data},
	})
}

// TestDSHRuntimeHelper is not a real test: it is the mock runtime process.
func TestDSHRuntimeHelper(t *testing.T) {
	if os.Getenv("GO_WANT_HELPER_PROCESS") != "1" {
		return
	}
	mode := os.Args[len(os.Args)-1]
	logPath := os.Getenv("DSH_TEST_LOG")

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		var msg struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		if json.Unmarshal(scanner.Bytes(), &msg) != nil || msg.Method == "" {
			continue
		}
		var params map[string]any
		_ = json.Unmarshal(msg.Params, &params)

		switch msg.Method {
		case "initialize":
			helperWriteLine(map[string]any{"jsonrpc": "2.0", "id": msg.ID,
				"result": map[string]any{"serverInfo": map[string]any{"name": "deepseek-harness-sdk-runtime", "version": "test"}}})
			if mode == "die-after-init" {
				os.Exit(0)
			}

		case "session/prompt":
			if mode == "prompt-error" {
				helperWriteLine(map[string]any{"jsonrpc": "2.0", "id": msg.ID,
					"error": map[string]any{"code": -32000, "message": "prompt rejected"}})
				continue
			}
			sessionID, _ := params["sessionId"].(string)
			promptText := ""
			if blocks, ok := params["contentBlocks"].([]any); ok && len(blocks) > 0 {
				if b, ok := blocks[0].(map[string]any); ok {
					promptText, _ = b["text"].(string)
				}
			}
			appendLog(logPath, fmt.Sprintf("prompt|%s|%s", sessionID, strings.ReplaceAll(promptText, "\n", "\\n")))

			helperWriteLine(map[string]any{"jsonrpc": "2.0", "id": msg.ID,
				"result": map[string]any{"messageId": "m-1"}})
			helperSessionEvent(sessionID, "agent/inbox/spliced", map[string]any{
				"inserted": []any{map[string]any{"id": "m-1"}},
			})

			switch mode {
			case "happy":
				helperSessionEvent(sessionID, "assistant/message", map[string]any{
					"message": map[string]any{"content": []any{map[string]any{"type": "text", "text": "Let me check."}}},
				})
				helperSessionEvent(sessionID, "tool/call", map[string]any{
					"tool": "bash", "command": "ls -la",
				})
				helperSessionEvent(sessionID, "tool/result", map[string]any{
					"output": "total 0",
				})
				helperSessionEvent(sessionID, "assistant/message", map[string]any{
					"message": map[string]any{"content": []any{map[string]any{"type": "text", "text": "All clear. The answer is 42."}}},
				})
				helperSessionEvent(sessionID, "turn/end", map[string]any{
					"reason": map[string]any{"kind": "completed"},
				})
			case "error-turn":
				helperSessionEvent(sessionID, "turn/end", map[string]any{
					"reason": map[string]any{"kind": "error"},
				})
			case "crash-mid-turn":
				helperSessionEvent(sessionID, "assistant/message", map[string]any{
					"message": map[string]any{"content": []any{map[string]any{"type": "text", "text": "working..."}}},
				})
				os.Exit(3)
			case "subagent-flow":
				helperNotify("subagent.started", map[string]any{
					"parentSessionId": sessionID, "childSessionId": sessionID + "-sub",
				})
				helperSessionEvent(sessionID+"-sub", "assistant/message", map[string]any{
					"message": map[string]any{"content": []any{map[string]any{"type": "text", "text": "child note"}}},
				})
				helperNotify("subagent.finished", map[string]any{
					"parentSessionId": sessionID, "childSessionId": sessionID + "-sub",
				})
				helperSessionEvent(sessionID, "assistant/message", map[string]any{
					"message": map[string]any{"content": []any{map[string]any{"type": "text", "text": "root done"}}},
				})
				helperSessionEvent(sessionID, "turn/end", map[string]any{
					"reason": map[string]any{"kind": "completed"},
				})
			}

			helperNotify("session.status", map[string]any{"sessionId": sessionID, "status": "idle"})
			if mode == "die-after-turn" {
				os.Exit(0)
			}

		case "shutdown":
			helperWriteLine(map[string]any{"jsonrpc": "2.0", "id": msg.ID, "result": map[string]any{}})
			os.Exit(0)
		}
	}
}

func appendLog(path, line string) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	fmt.Fprintln(f, line)
}

func readLog(t *testing.T, path string) []string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var lines []string
	for _, l := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		if l != "" {
			lines = append(lines, l)
		}
	}
	return lines
}

// ── test harness ─────────────────────────────────────────────────

func newTestSession(t *testing.T, mode string, sessionID string) (*dshSession, string) {
	t.Helper()
	dir := t.TempDir()
	logPath := filepath.Join(dir, "helper.log")
	ds, err := newDshSession(context.Background(), sessionParams{
		command:  os.Args[0],
		args:     []string{"-test.run=TestDSHRuntimeHelper", "--", mode},
		extraEnv: []string{"GO_WANT_HELPER_PROCESS=1", "DSH_TEST_LOG=" + logPath},
		workDir:  dir,
		provider: "deepseek-official",
		model:    "deepseek-v4-flash",
	}, sessionID)
	if err != nil {
		t.Fatalf("newDshSession: %v", err)
	}
	// Force the helper env for spawned processes regardless of outer env.
	ds.params.extraEnv = append(ds.params.extraEnv, "GO_WANT_HELPER_PROCESS=1", "DSH_TEST_LOG="+logPath)
	t.Cleanup(func() { _ = ds.Close() })
	return ds, logPath
}

// collectEvents reads events until a Done result (or timeout).
func collectEvents(t *testing.T, ds *dshSession, timeout time.Duration) []core.Event {
	t.Helper()
	var events []core.Event
	deadline := time.After(timeout)
	for {
		select {
		case evt, ok := <-ds.Events():
			if !ok {
				return events
			}
			events = append(events, evt)
			if evt.Type == core.EventResult && evt.Done {
				return events
			}
		case <-deadline:
			t.Fatalf("timed out waiting for Done event; got %d events: %+v", len(events), events)
			return events
		}
	}
}

func findEvent(events []core.Event, typ core.EventType) *core.Event {
	for i := range events {
		if events[i].Type == typ {
			return &events[i]
		}
	}
	return nil
}

// ── tests ────────────────────────────────────────────────────────

func TestSessionHappyTurn(t *testing.T) {
	ds, _ := newTestSession(t, "happy", "")
	if err := ds.Send("what is the answer?", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	events := collectEvents(t, ds, 10*time.Second)

	if e := findEvent(events, core.EventToolUse); e == nil || e.ToolName != "bash" || e.ToolInput != "ls -la" {
		t.Errorf("tool_use event missing or wrong: %+v", e)
	}
	if e := findEvent(events, core.EventToolResult); e == nil || e.Content != "total 0" {
		t.Errorf("tool_result event missing or wrong: %+v", e)
	}
	res := findEvent(events, core.EventResult)
	if res == nil || !res.Done {
		t.Fatalf("no Done result event")
	}
	if res.Error != nil {
		t.Errorf("unexpected error: %v", res.Error)
	}
	// Committed assistant texts: intermediate flushed as thinking (before the
	// tool call), final flushed as text.
	th := findEvent(events, core.EventThinking)
	if th == nil || th.Content != "Let me check." {
		t.Errorf("thinking event missing or wrong: %+v", th)
	}
	tx := findEvent(events, core.EventText)
	if tx == nil || tx.Content != "All clear. The answer is 42." {
		t.Errorf("text event missing or wrong: %+v", tx)
	}
	if res.SessionID == "" || !strings.HasPrefix(res.SessionID, "cc-") {
		t.Errorf("session id not reported/generated: %q", res.SessionID)
	}
	if !ds.Alive() {
		t.Error("runtime should stay alive between turns")
	}
}

func TestSessionErrorTurn(t *testing.T) {
	ds, _ := newTestSession(t, "error-turn", "")
	if err := ds.Send("boom", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	events := collectEvents(t, ds, 10*time.Second)
	res := findEvent(events, core.EventResult)
	if res == nil || !res.Done || res.Error == nil {
		t.Fatalf("expected Done result with error, got: %+v", events)
	}
}

func TestSessionPromptRejection(t *testing.T) {
	ds, _ := newTestSession(t, "prompt-error", "")
	if err := ds.Send("hi", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	events := collectEvents(t, ds, 10*time.Second)
	res := findEvent(events, core.EventResult)
	if res == nil || !res.Done || res.Error == nil {
		t.Fatalf("expected Done result with error for rejected prompt, got: %+v", events)
	}
	if !strings.Contains(res.Error.Error(), "prompt rejected") {
		t.Errorf("error should surface the runtime message: %v", res.Error)
	}
}

func TestSessionCrashMidTurnThenRespawn(t *testing.T) {
	ds, logPath := newTestSession(t, "crash-mid-turn", "")

	if err := ds.Send("first", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	events := collectEvents(t, ds, 10*time.Second)
	if res := findEvent(events, core.EventResult); res == nil || !res.Done || res.Error == nil {
		t.Fatalf("crash mid-turn should end the turn with an error: %+v", events)
	}
	if ds.Alive() {
		t.Error("runtime should be dead after crash")
	}

	// Second Send must transparently respawn. The mock exits before writing
	// the idle status for this mode, so wait for the Done event of turn 2
	// (which arrives via the process-exit path again).
	if err := ds.Send("second", nil, nil); err != nil {
		t.Fatalf("Send after crash: %v", err)
	}
	events2 := collectEvents(t, ds, 10*time.Second)
	if res := findEvent(events2, core.EventResult); res == nil || !res.Done {
		t.Fatalf("respawned turn did not complete: %+v", events2)
	}

	// Both prompts must have used the same session id (resume semantics).
	lines := readLog(t, logPath)
	if len(lines) != 2 {
		t.Fatalf("expected 2 prompts, got %d: %v", len(lines), lines)
	}
	id1 := strings.Split(lines[0], "|")[1]
	id2 := strings.Split(lines[1], "|")[1]
	if id1 == "" || id1 != id2 {
		t.Errorf("session id must be reused across respawn: %q vs %q", id1, id2)
	}
}

func TestSessionMultiTurnSameSessionID(t *testing.T) {
	ds, logPath := newTestSession(t, "happy", "")
	for _, msg := range []string{"one", "two"} {
		if err := ds.Send(msg, nil, nil); err != nil {
			t.Fatalf("Send(%q): %v", msg, err)
		}
		collectEvents(t, ds, 10*time.Second)
	}
	lines := readLog(t, logPath)
	if len(lines) != 2 {
		t.Fatalf("expected 2 prompts, got %d: %v", len(lines), lines)
	}
	id1 := strings.Split(lines[0], "|")[1]
	id2 := strings.Split(lines[1], "|")[1]
	if id1 == "" || id1 != id2 {
		t.Errorf("session id must be stable across turns: %q vs %q", id1, id2)
	}
	if msg1 := strings.Split(lines[0], "|")[2]; msg1 != "one" {
		t.Errorf("first prompt text = %q, want one", msg1)
	}
	if msg2 := strings.Split(lines[1], "|")[2]; msg2 != "two" {
		t.Errorf("second prompt text = %q, want two", msg2)
	}
}

func TestSessionResumeWithKnownID(t *testing.T) {
	ds, logPath := newTestSession(t, "happy", "cc-fixed-id")
	if err := ds.Send("hello", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	collectEvents(t, ds, 10*time.Second)
	if got := ds.CurrentSessionID(); got != "cc-fixed-id" {
		t.Errorf("CurrentSessionID = %q, want cc-fixed-id", got)
	}
	lines := readLog(t, logPath)
	if len(lines) != 1 || !strings.HasPrefix(lines[0], "prompt|cc-fixed-id|") {
		t.Errorf("known session id not forwarded to runtime: %v", lines)
	}
}

func TestSessionRuntimeDiesBetweenTurns(t *testing.T) {
	ds, logPath := newTestSession(t, "die-after-turn", "")
	if err := ds.Send("turn-one", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	collectEvents(t, ds, 10*time.Second)

	// The runtime exits right after the turn; give the reaper a moment.
	deadline := time.Now().Add(5 * time.Second)
	for ds.Alive() && time.Now().Before(deadline) {
		time.Sleep(50 * time.Millisecond)
	}
	if ds.Alive() {
		t.Fatal("runtime should have exited after the turn")
	}

	// Next Send silently respawns with the same session id.
	if err := ds.Send("turn-two", nil, nil); err != nil {
		t.Fatalf("Send after silent death: %v", err)
	}
	collectEvents(t, ds, 10*time.Second)

	lines := readLog(t, logPath)
	if len(lines) != 2 {
		t.Fatalf("expected 2 prompts, got %d: %v", len(lines), lines)
	}
	id1 := strings.Split(lines[0], "|")[1]
	id2 := strings.Split(lines[1], "|")[1]
	if id1 == "" || id1 != id2 {
		t.Errorf("session id must survive silent runtime death: %q vs %q", id1, id2)
	}
}

func TestSessionSubagentEvents(t *testing.T) {
	ds, _ := newTestSession(t, "subagent-flow", "")
	if err := ds.Send("delegate", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	events := collectEvents(t, ds, 10*time.Second)

	// Subagent assistant text becomes thinking, never final text.
	th := findEvent(events, core.EventThinking)
	if th == nil || th.Content != "child note" {
		t.Errorf("subagent message should surface as thinking: %+v", th)
	}
	tx := findEvent(events, core.EventText)
	if tx == nil || tx.Content != "root done" {
		t.Errorf("root final text expected: %+v", tx)
	}
}

func TestSessionAttachments(t *testing.T) {
	ds, logPath := newTestSession(t, "happy", "")
	files := []core.FileAttachment{{FileName: "notes.txt", Data: []byte("hello world")}}
	if err := ds.Send("see attached", nil, files); err != nil {
		t.Fatalf("Send: %v", err)
	}
	collectEvents(t, ds, 10*time.Second)

	lines := readLog(t, logPath)
	if len(lines) != 1 {
		t.Fatalf("expected 1 prompt, got %v", lines)
	}
	prompt := strings.SplitN(lines[0], "|", 3)[2]
	if !strings.Contains(prompt, "see attached") || !strings.Contains(prompt, "notes.txt") {
		t.Errorf("attachment path not referenced in prompt: %q", prompt)
	}
	if !strings.Contains(prompt, ".cc-connect/attachments") {
		t.Errorf("attachment not saved under the workspace: %q", prompt)
	}
}

func TestSessionCloseReleasesEverything(t *testing.T) {
	ds, _ := newTestSession(t, "happy", "")
	if err := ds.Send("hi", nil, nil); err != nil {
		t.Fatalf("Send: %v", err)
	}
	collectEvents(t, ds, 10*time.Second)

	done := make(chan error, 1)
	go func() { done <- ds.Close() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Close: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Close hung")
	}
	if ds.Alive() {
		t.Error("session must be dead after Close")
	}
	if err := ds.Send("post-close", nil, nil); err == nil {
		t.Error("Send after Close must fail")
	}
}
