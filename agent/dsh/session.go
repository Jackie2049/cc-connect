package dsh

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/chenhg5/cc-connect/core"
	"github.com/google/uuid"
)

// sessionParams is the immutable spawn-time snapshot of the agent config.
type sessionParams struct {
	command     string
	args        []string
	extraEnv    []string
	sessionRoot string
	workDir     string
	provider    string
	model       string
	maxTokens   int64
}

// dshSession drives one DeepSeek Harness SDK runtime process (the
// `dsh-jsonrpc-agent` executable or an equivalent launcher such as
// `ssh host dsh-jsonrpc-agent`) over newline-delimited JSON-RPC on stdio.
//
// The runtime process is kept alive across turns, matching the SDK design:
// it holds the agent, the persistent bash PTY, and streams session events.
// Conversation continuity across process restarts comes from the runtime's
// JSONL session persistence (same sessionId resumes its stored log), so a
// crashed or killed runtime is transparently respawned on the next Send.
type dshSession struct {
	params    sessionParams
	sessionID string

	events chan core.Event
	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	mu sync.Mutex
	// runtime state
	proc       *exec.Cmd
	conn       *jsonrpcConn
	stdin      io.WriteCloser
	procDone   chan struct{} // closed when the runtime process exits
	stderrTail string
	// per-turn state
	receiptSeen   bool
	finishReason  string
	pendingMsgs   []string
	childSessions map[string]string // child sessionId -> parent sessionId

	// spawnMu serializes runtime lifecycle operations. It must never be held
	// while waiting on ds.mu (the reader goroutine takes ds.mu for every
	// notification), so the initialize handshake runs under spawnMu only.
	spawnMu sync.Mutex

	alive atomic.Bool
}

func newDshSession(ctx context.Context, cfg sessionParams, sessionID string) (*dshSession, error) {
	sessionCtx, cancel := context.WithCancel(ctx)

	id := sessionID
	if id == "" || id == core.ContinueSession {
		id = "cc-" + uuid.NewString()
	}

	ds := &dshSession{
		params:        cfg,
		sessionID:     id,
		events:        make(chan core.Event, 64),
		ctx:           sessionCtx,
		cancel:        cancel,
		childSessions: make(map[string]string),
	}
	ds.alive.Store(true)
	return ds, nil
}

// ensureRuntime spawns the SDK runtime process (if needed) and performs the
// initialize handshake. Safe to call on every Send; respawn after a crash is
// transparent because the runtime resumes the session from its JSONL log.
func (ds *dshSession) ensureRuntime(ctx context.Context) error {
	ds.spawnMu.Lock()
	defer ds.spawnMu.Unlock()

	ds.mu.Lock()
	alive := ds.conn != nil && ds.procDone != nil
	if alive {
		select {
		case <-ds.procDone:
			alive = false // previous process died; respawn below
		default:
		}
	}
	ds.mu.Unlock()
	if alive {
		return nil
	}

	proc := exec.Command(ds.params.command, ds.params.args...)
	proc.Dir = ds.params.workDir
	proc.Env = ds.buildEnv()

	stdin, err := proc.StdinPipe()
	if err != nil {
		return fmt.Errorf("dsh: stdin pipe: %w", err)
	}
	stdout, err := proc.StdoutPipe()
	if err != nil {
		return fmt.Errorf("dsh: stdout pipe: %w", err)
	}
	stderr, err := proc.StderrPipe()
	if err != nil {
		return fmt.Errorf("dsh: stderr pipe: %w", err)
	}
	proc.WaitDelay = time.Second

	if err := proc.Start(); err != nil {
		return fmt.Errorf("dsh: start %q: %w", ds.params.command, err)
	}

	conn := newJSONRPCConn(stdin)
	procDone := make(chan struct{})
	ds.mu.Lock()
	ds.proc = proc
	ds.conn = conn
	ds.stdin = stdin
	ds.procDone = procDone
	ds.childSessions = make(map[string]string)
	ds.mu.Unlock()

	readerDone := make(chan struct{})
	ds.wg.Add(2)
	go func() {
		defer ds.wg.Done()
		conn.readLoop(stdout, ds.handleNotification, ds.handleServerRequest)
		close(readerDone)
	}()
	go func() {
		defer ds.wg.Done()
		buf := make([]byte, 4096)
		var tail []string
		for {
			n, err := stderr.Read(buf)
			if n > 0 {
				for _, line := range strings.Split(string(buf[:n]), "\n") {
					if strings.TrimSpace(line) != "" {
						tail = append(tail, line)
						if len(tail) > 20 {
							tail = tail[len(tail)-20:]
						}
					}
				}
				slog.Debug("dsh: runtime stderr", "line", truncateForLog(string(buf[:n]), 300))
			}
			if err != nil {
				ds.mu.Lock()
				ds.stderrTail = strings.Join(tail, "\n")
				ds.mu.Unlock()
				break
			}
		}
	}()

	// Reap the process when it exits; fail the transport so any in-flight
	// request unblocks, and end the active turn with an error if the process
	// died mid-turn.
	go func() {
		err := proc.Wait()
		close(procDone)
		conn.fail(fmt.Errorf("runtime exited: %v", err))
		<-readerDone // wait for the reader to finish draining notifications

		ds.mu.Lock()
		wasTurning := ds.receiptSeen
		ds.mu.Unlock()
		if wasTurning {
			ds.emitErrorAndDone(fmt.Errorf("dsh: runtime exited mid-turn: %v", err))
		}
	}()

	initParams := map[string]any{
		"cwd":      ds.params.workDir,
		"provider": ds.params.provider,
		"model":    ds.params.model,
	}
	if ds.params.maxTokens > 0 {
		initParams["maxTokens"] = ds.params.maxTokens
	}
	initCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	if _, err := conn.request(initCtx, "initialize", initParams); err != nil {
		// Give the reaper a moment to collect stderr for the error message.
		select {
		case <-procDone:
		case <-time.After(500 * time.Millisecond):
		}
		ds.mu.Lock()
		stderrTail := ds.stderrTail
		ds.killRuntimeLocked()
		ds.mu.Unlock()
		if stderrTail != "" {
			err = fmt.Errorf("%w\nruntime stderr:\n%s", err, stderrTail)
		}
		return fmt.Errorf("dsh: initialize handshake failed: %w", err)
	}
	slog.Info("dsh: runtime ready", "command", ds.params.command, "session", ds.sessionID, "model", ds.params.model)
	return nil
}

func (ds *dshSession) killRuntimeLocked() {
	if ds.stdin != nil {
		ds.stdin.Close()
	}
	if ds.proc != nil && ds.proc.Process != nil {
		_ = ds.proc.Process.Kill()
	}
	ds.conn = nil
	ds.proc = nil
	ds.stdin = nil
}

func (ds *dshSession) buildEnv() []string {
	env := os.Environ()
	if len(ds.params.extraEnv) > 0 {
		env = core.MergeEnv(env, ds.params.extraEnv)
	}
	if ds.params.sessionRoot != "" {
		env = core.MergeEnv(env, []string{"DSH_SESSION_ROOT=" + ds.params.sessionRoot})
	}
	env = core.MergeEnv(env, []string{"DSH_CWD=" + ds.params.workDir})
	return env
}

// Send queues one user turn: session/prompt with the session's stable id.
// The turn completes asynchronously — the reader goroutine emits events until
// the runtime reports the whole agent idle, then emits the Done result.
func (ds *dshSession) Send(prompt string, images []core.ImageAttachment, files []core.FileAttachment) error {
	if !ds.alive.Load() {
		return fmt.Errorf("session is closed")
	}

	// Save attachments into the workspace so the agent's bash/editor tools
	// can reach them, and reference the saved paths in the prompt.
	attachDir := filepath.Join(ds.params.workDir, ".cc-connect", "attachments")
	var refs []string
	if len(images) > 0 || len(files) > 0 {
		_ = os.MkdirAll(attachDir, 0o755)
	}
	for i, img := range images {
		ext := ".png"
		if img.MimeType != "" && strings.Contains(img.MimeType, "jpeg") {
			ext = ".jpg"
		}
		name := filepath.Join(attachDir, fmt.Sprintf("img-%d-%d%s", time.Now().UnixMilli(), i, ext))
		if err := os.WriteFile(name, img.Data, 0o644); err == nil {
			refs = append(refs, name)
		}
	}
	refs = append(refs, core.SaveFilesToDisk(ds.params.workDir, files)...)
	fullPrompt := prompt
	if len(refs) > 0 {
		if fullPrompt == "" {
			fullPrompt = "Please analyze the attached file(s)."
		}
		fullPrompt += "\n\n[Attached files saved at: " + strings.Join(refs, ", ") + "]"
	}

	ds.mu.Lock()
	ds.receiptSeen = false
	ds.finishReason = ""
	ds.pendingMsgs = nil
	ds.mu.Unlock()

	if err := ds.ensureRuntime(ds.ctx); err != nil {
		return err
	}

	ds.mu.Lock()
	conn := ds.conn
	ds.mu.Unlock()
	if conn == nil {
		return fmt.Errorf("dsh: runtime unavailable")
	}

	promptCtx, cancel := context.WithTimeout(ds.ctx, 60*time.Second)
	defer cancel()
	params := map[string]any{
		"sessionId":     ds.sessionID,
		"contentBlocks": []map[string]any{{"type": "text", "text": fullPrompt}},
	}
	if _, err := conn.request(promptCtx, "session/prompt", params); err != nil {
		// Surface protocol-level rejections as a failed turn instead of a
		// silent hang (the engine is already waiting on the events channel).
		ds.emitErrorAndDone(fmt.Errorf("dsh: session/prompt failed: %w", err))
	}
	return nil
}

func (ds *dshSession) emitErrorAndDone(err error) {
	slog.Error("dsh: turn failed", "error", err)
	for _, evt := range []core.Event{
		{Type: core.EventError, Error: err, SessionID: ds.sessionID},
		{Type: core.EventResult, SessionID: ds.sessionID, Done: true, Error: err},
	} {
		select {
		case ds.events <- evt:
		case <-ds.ctx.Done():
			return
		}
	}
}

// handleNotification routes one runtime notification.
func (ds *dshSession) handleNotification(n jsonrpcNotification) {
	switch n.Method {
	case "session.event":
		ds.handleSessionEvent(n.Payload)
	case "session.status":
		ds.handleSessionStatus(n.Payload)
	case "subagent.started":
		parent, _ := n.Payload["parentSessionId"].(string)
		child, _ := n.Payload["childSessionId"].(string)
		if parent != "" && child != "" {
			ds.mu.Lock()
			ds.childSessions[child] = parent
			ds.mu.Unlock()
		}
	case "subagent.finished":
		// Informational only; the parent's own events drive the turn.
	default:
		slog.Debug("dsh: unhandled notification", "method", n.Method)
	}
}

// handleServerRequest answers runtime-initiated requests. The default SDK
// composition sends none; unknown methods are acknowledged with null so the
// runtime never blocks waiting on us.
func (ds *dshSession) handleServerRequest(id json.RawMessage, method string, params map[string]any) {
	slog.Warn("dsh: unhandled server request", "method", method, "params", truncateForLog(fmt.Sprint(params), 200))
	ds.mu.Lock()
	conn := ds.conn
	ds.mu.Unlock()
	if conn != nil {
		_ = conn.respond(id, nil)
	}
}

// inSessionTree reports whether sessionId belongs to this conversation,
// including subagents discovered from subagent.started lineage edges.
func (ds *dshSession) inSessionTree(sessionID string) bool {
	if sessionID == ds.sessionID {
		return true
	}
	ds.mu.Lock()
	defer ds.mu.Unlock()
	seen := map[string]bool{}
	for cur := sessionID; cur != "" && !seen[cur]; {
		if cur == ds.sessionID {
			return true
		}
		seen[cur] = true
		cur = ds.childSessions[cur]
	}
	return false
}

// handleSessionEvent maps one durable session-log event onto cc-connect
// events. Only root-session assistant messages and tool activity are shown;
// assistant/chunk deltas are skipped because the committed assistant/message
// carries the same text without double-rendering.
func (ds *dshSession) handleSessionEvent(payload map[string]any) {
	sid, _ := payload["sessionId"].(string)
	if !ds.inSessionTree(sid) {
		return
	}
	event, _ := payload["event"].(map[string]any)
	if event == nil {
		return
	}
	eventType, _ := event["type"].(string)
	data, _ := event["data"].(map[string]any)
	if data == nil {
		data = map[string]any{}
	}

	switch eventType {
	case "agent/inbox/spliced":
		// Receipt of our own queued message: the owned interval starts here.
		inserted, _ := data["inserted"].([]any)
		if len(inserted) > 0 {
			ds.mu.Lock()
			ds.receiptSeen = true
			ds.mu.Unlock()
		}

	case "assistant/message":
		text := extractAssistantText(data)
		if text == "" {
			return
		}
		if sid != ds.sessionID {
			// Subagent chatter: show as thinking so it does not read as the
			// assistant's own reply.
			ds.emit(core.Event{Type: core.EventThinking, Content: truncateForLog(text, 300)})
			return
		}
		ds.mu.Lock()
		ds.pendingMsgs = append(ds.pendingMsgs, text)
		ds.mu.Unlock()

	case "tool/call":
		ds.flushPendingAsThinking()
		name, _ := data["tool"].(string)
		if name == "" {
			name, _ = data["name"].(string)
		}
		ds.emit(core.Event{Type: core.EventToolUse, ToolName: name, ToolInput: summarizeToolInput(data)})

	case "tool/result":
		output := extractToolOutput(data)
		if output == "" {
			return
		}
		ds.emit(core.Event{Type: core.EventToolResult, Content: truncateForLog(output, 500)})

	case "turn/end":
		if sid != ds.sessionID {
			return
		}
		reason, _ := data["reason"].(map[string]any)
		kind, _ := reason["kind"].(string)
		ds.mu.Lock()
		ds.finishReason = kind
		ds.mu.Unlock()

	case "user/message", "assistant/chunk", "turn/start", "step/start", "step/end":
		// Echo of our input, token deltas, and bookkeeping — not user-facing.

	default:
		slog.Debug("dsh: session event", "type", eventType)
	}
}

// handleSessionStatus closes the owned run interval once the whole agent
// (root plus any subagents) reports idle after our prompt was accepted.
func (ds *dshSession) handleSessionStatus(payload map[string]any) {
	sid, _ := payload["sessionId"].(string)
	if sid != ds.sessionID {
		return
	}
	status, _ := payload["status"].(string)
	if status != "idle" {
		return
	}

	ds.mu.Lock()
	receipt := ds.receiptSeen
	ds.mu.Unlock()
	if !receipt {
		return // idle belonging to a previous interval
	}

	ds.mu.Lock()
	ds.receiptSeen = false
	reason := ds.finishReason
	ds.finishReason = ""
	ds.mu.Unlock()

	ds.flushPendingAsText()

	var err error
	if reason == "error" {
		err = fmt.Errorf("agent turn ended with error")
	}
	ds.emit(core.Event{Type: core.EventResult, SessionID: ds.sessionID, Done: true, Error: err})
}

func (ds *dshSession) flushPendingAsThinking() {
	ds.mu.Lock()
	text := strings.Join(ds.pendingMsgs, "")
	ds.pendingMsgs = nil
	ds.mu.Unlock()
	if text != "" {
		ds.emit(core.Event{Type: core.EventThinking, Content: text})
	}
}

func (ds *dshSession) flushPendingAsText() {
	ds.mu.Lock()
	text := strings.Join(ds.pendingMsgs, "")
	ds.pendingMsgs = nil
	ds.mu.Unlock()
	if text != "" {
		ds.emit(core.Event{Type: core.EventText, Content: text})
	}
}

func (ds *dshSession) emit(evt core.Event) {
	evt.SessionID = ds.sessionID
	select {
	case ds.events <- evt:
	case <-ds.ctx.Done():
	}
}

// extractAssistantText pulls the text blocks out of an assistant/message
// event payload. The text lives either in data.message.content or
// data.content depending on the event shape; both are accepted.
func extractAssistantText(data map[string]any) string {
	candidates := []map[string]any{data}
	if message, ok := data["message"].(map[string]any); ok {
		candidates = append(candidates, message)
	}
	for _, owner := range candidates {
		blocks, _ := owner["content"].([]any)
		var parts []string
		for _, b := range blocks {
			block, ok := b.(map[string]any)
			if !ok {
				continue
			}
			if t, _ := block["type"].(string); t == "text" {
				text, _ := block["text"].(string)
				parts = append(parts, text)
			}
		}
		if len(parts) > 0 {
			return strings.Join(parts, "")
		}
	}
	return ""
}

// summarizeToolInput renders a short human-readable summary of a tool call.
func summarizeToolInput(data map[string]any) string {
	for _, key := range []string{"command", "path", "file_path", "filePath", "pattern", "url", "query"} {
		if v, ok := data[key].(string); ok && v != "" {
			return truncateForLog(v, 300)
		}
	}
	if raw, err := json.Marshal(data); err == nil {
		return truncateForLog(string(raw), 300)
	}
	return ""
}

// extractToolOutput flattens a tool/result payload into displayable text.
func extractToolOutput(data map[string]any) string {
	for _, key := range []string{"output", "content", "result", "error", "message"} {
		if v, ok := data[key].(string); ok && v != "" {
			return v
		}
	}
	if raw, err := json.Marshal(data); err == nil {
		return string(raw)
	}
	return ""
}

// ── AgentSession interface ───────────────────────────────────────

func (ds *dshSession) RespondPermission(_ string, _ core.PermissionResult) error {
	return nil // approval policy is baked into the runtime composition
}

func (ds *dshSession) Events() <-chan core.Event { return ds.events }

func (ds *dshSession) CurrentSessionID() string { return ds.sessionID }

func (ds *dshSession) Alive() bool {
	if !ds.alive.Load() {
		return false
	}
	ds.mu.Lock()
	defer ds.mu.Unlock()
	if ds.procDone == nil {
		return true // not started yet, still startable
	}
	select {
	case <-ds.procDone:
		return false
	default:
		return true
	}
}

func (ds *dshSession) Close() error {
	if !ds.alive.CompareAndSwap(true, false) {
		return nil // already closed; Close is idempotent
	}

	ds.mu.Lock()
	conn := ds.conn
	ds.mu.Unlock()
	if conn != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		_, _ = conn.request(ctx, "shutdown", nil)
		cancel()
	}

	ds.cancel()
	done := make(chan struct{})
	go func() {
		ds.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		close(ds.events)
	case <-time.After(8 * time.Second):
		slog.Warn("dsh: close timed out, abandoning wg.Wait")
	}
	ds.mu.Lock()
	ds.killRuntimeLocked()
	ds.mu.Unlock()
	return nil
}
