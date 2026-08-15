package dsh

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/chenhg5/cc-connect/core"
)

func init() {
	core.RegisterAgent("dsh", New)
}

// Agent drives a DeepSeek Harness (DSH) SDK runtime — the dsh-jsonrpc-agent
// executable shipped with the Python SDK (`pip install deepseek-harness-sdk`)
// or any equivalent launcher — over its documented newline-delimited JSON-RPC
// stdio protocol (packages/sdk/protocol in deepseek-ai/deepseek-harness).
//
// Because the protocol is stdio-based, the runtime may run anywhere the
// command can reach: set command = "ssh" and args = ["gpu1",
// "/opt/dsh/dsh-jsonrpc-agent"] to drive an agent on a remote host.
//
// Conversation state lives in the runtime's JSONL session persistence under
// session_root; a cc-connect session maps 1:1 to a DSH sessionId and survives
// runtime restarts.
type Agent struct {
	workDir     string
	command     string
	args        []string
	provider    string
	model       string
	maxTokens   int64
	sessionRoot string
	configEnv   []string // from [projects.agent.options.env]; immune to SetSessionEnv
	providers   []core.ProviderConfig
	activeIdx   int
	sessionEnv  []string

	mu sync.RWMutex
}

func New(opts map[string]any) (core.Agent, error) {
	workDir, _ := opts["work_dir"].(string)
	if workDir == "" {
		workDir = "."
	}
	command, _ := opts["command"].(string)
	if command == "" {
		command = "dsh-jsonrpc-agent"
	}
	provider, _ := opts["provider"].(string)
	if provider == "" {
		provider = "deepseek-official"
	}
	model, _ := opts["model"].(string)
	if model == "" {
		model = "deepseek-v4-flash"
	}
	sessionRoot, _ := opts["session_root"].(string)

	var args []string
	if raw, ok := opts["args"].([]any); ok {
		for _, v := range raw {
			if s, ok := v.(string); ok {
				args = append(args, s)
			}
		}
	}

	var maxTokens int64
	switch v := opts["max_tokens"].(type) {
	case int64:
		maxTokens = v
	case int:
		maxTokens = int64(v)
	case float64:
		maxTokens = int64(v)
	}

	// ssh-style launchers are not on PATH; only check plain commands.
	if !strings.Contains(command, string(os.PathSeparator)) && command != "ssh" {
		if _, err := exec.LookPath(command); err != nil {
			return nil, fmt.Errorf("dsh: %q not found in PATH; install the SDK runtime with `pip install deepseek-harness-sdk` (binary: dsh-jsonrpc-agent) or set `command` to an explicit path/launcher", command)
		}
	}

	// Project-level env from [projects.agent.options.env], stored separately
	// from runtime sessionEnv so the engine's SetSessionEnv cannot clobber it
	// (same pattern as the claudecode agent).
	var configEnv []string
	if envMap, ok := opts["env"].(map[string]any); ok {
		for k, v := range envMap {
			if s, ok := v.(string); ok {
				configEnv = append(configEnv, k+"="+s)
			}
		}
	} else if envMap, ok := opts["env"].(map[string]string); ok {
		for k, v := range envMap {
			configEnv = append(configEnv, k+"="+v)
		}
	}

	// The bundled runtime requires DSH_CORDIS_CONFIG with no built-in
	// fallback; when the user did not provide one and the launcher ships a
	// cordis.yml next to the binary, wire it automatically.
	if !envHas(configEnv, "DSH_CORDIS_CONFIG") {
		if candidate := cordisNextTo(command); candidate != "" {
			configEnv = append(configEnv, "DSH_CORDIS_CONFIG="+candidate)
			slog.Info("dsh: auto-detected runtime config", "path", candidate)
		}
	}

	return &Agent{
		workDir:     workDir,
		command:     command,
		args:        args,
		provider:    provider,
		model:       model,
		maxTokens:   maxTokens,
		sessionRoot: sessionRoot,
		configEnv:   configEnv,
		activeIdx:   -1,
	}, nil
}

func envHas(env []string, key string) bool {
	for _, kv := range env {
		if strings.HasPrefix(kv, key+"=") {
			return true
		}
	}
	return false
}

// cordisNextTo returns <dir of command>/cordis.yml when that file exists,
// for launchers like the bundled dsh-jsonrpc-agent-* binary.
func cordisNextTo(command string) string {
	if !filepath.IsAbs(command) {
		if resolved, err := exec.LookPath(command); err == nil {
			command = resolved
		} else {
			return ""
		}
	}
	candidate := filepath.Join(filepath.Dir(command), "cordis.yml")
	if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
		return candidate
	}
	return ""
}

func (a *Agent) Name() string { return "dsh" }

func (a *Agent) SetWorkDir(dir string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.workDir = dir
	slog.Info("dsh: work_dir changed", "work_dir", dir)
}

func (a *Agent) GetWorkDir() string {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.workDir
}

func (a *Agent) SetModel(model string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.model = model
}

func (a *Agent) GetModel() string {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.model
}

func (a *Agent) GetModels() []core.ModelOption {
	return []core.ModelOption{
		{Name: "deepseek-v4-flash", Desc: "DeepSeek V4 Flash (fast)"},
		{Name: "deepseek-v4-pro", Desc: "DeepSeek V4 Pro"},
	}
}

func (a *Agent) SetSessionEnv(env []string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.sessionEnv = env
}

// providerEnvLocked maps the active cc-connect provider onto the env vars the
// DSH runtime's DeepSeek adapter reads (same names the Python SDK inherits).
func (a *Agent) providerEnvLocked() []string {
	if a.activeIdx < 0 || a.activeIdx >= len(a.providers) {
		return nil
	}
	p := a.providers[a.activeIdx]
	var env []string
	if p.APIKey != "" {
		env = append(env, "DEEPSEEK_API_KEY="+p.APIKey)
	}
	if p.BaseURL != "" {
		env = append(env, "DEEPSEEK_BASE_URL="+p.BaseURL)
	}
	return env
}

// envForSession snapshots everything the runtime process needs: config env
// first (lowest precedence among the three), then provider credentials, then
// the engine's session env last.
func (a *Agent) envForSession() []string {
	a.mu.RLock()
	defer a.mu.RUnlock()
	env := append([]string{}, a.configEnv...)
	env = append(env, a.providerEnvLocked()...)
	env = append(env, a.sessionEnv...)
	return env
}

// StartSession opens one conversation. sessionID may be empty (or the
// ContinueSession sentinel) for a fresh chat, or a previously reported DSH
// sessionId to resume its persisted JSONL log.
func (a *Agent) StartSession(ctx context.Context, sessionID string) (core.AgentSession, error) {
	a.mu.RLock()
	cfg := sessionParams{
		command:     a.command,
		args:        append([]string{}, a.args...),
		extraEnv:    a.envForSession(),
		sessionRoot: a.sessionRoot,
		workDir:     a.workDir,
		provider:    a.provider,
		model:       a.model,
		maxTokens:   a.maxTokens,
	}
	if a.activeIdx >= 0 && a.activeIdx < len(a.providers) {
		if m := a.providers[a.activeIdx].Model; m != "" {
			cfg.model = m
		}
	}
	a.mu.RUnlock()

	return newDshSession(ctx, cfg, sessionID)
}

// ListSessions enumerates persisted DSH sessions under session_root. Layout:
//
//	<root>/<project-dir>/<session-id>/session.jsonl[.zstd]
//
// Session ids generated by this agent are path-safe and round-trip through
// the persistence layer's escaping unchanged, so the directory name is the id.
func (a *Agent) ListSessions(_ context.Context) ([]core.AgentSessionInfo, error) {
	root := a.GetSessionRoot()
	if root == "" {
		return nil, fmt.Errorf("dsh: session_root not configured")
	}

	var infos []core.AgentSessionInfo
	projects, err := os.ReadDir(root)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	for _, project := range projects {
		if !project.IsDir() {
			continue
		}
		sessions, err := os.ReadDir(filepath.Join(root, project.Name()))
		if err != nil {
			continue
		}
		for _, session := range sessions {
			if !session.IsDir() {
				continue
			}
			info, err := os.Stat(filepath.Join(root, project.Name(), session.Name(), "session.jsonl"))
			if err != nil {
				// compressed variant, or not yet materialized
				info, err = os.Stat(filepath.Join(root, project.Name(), session.Name(), "session.jsonl.zstd"))
				if err != nil {
					continue
				}
			}
			infos = append(infos, core.AgentSessionInfo{
				ID:         session.Name(),
				ModifiedAt: info.ModTime(),
			})
		}
	}
	sort.Slice(infos, func(i, j int) bool { return infos[i].ModifiedAt.After(infos[j].ModifiedAt) })
	return infos, nil
}

// DeleteSession removes one persisted session directory by id.
func (a *Agent) DeleteSession(_ context.Context, sessionID string) error {
	root := a.GetSessionRoot()
	if root == "" {
		return fmt.Errorf("dsh: session_root not configured")
	}
	if sessionID == "" || strings.ContainsAny(sessionID, `/\`) || sessionID == "." || sessionID == ".." {
		return fmt.Errorf("dsh: invalid session id")
	}
	projects, err := os.ReadDir(root)
	if err != nil {
		return fmt.Errorf("dsh: session not found: %s", sessionID)
	}
	for _, project := range projects {
		if !project.IsDir() {
			continue
		}
		dir := filepath.Join(root, project.Name(), sessionID)
		if info, err := os.Stat(dir); err == nil && info.IsDir() {
			return os.RemoveAll(dir)
		}
	}
	return fmt.Errorf("dsh: session not found: %s", sessionID)
}

func (a *Agent) GetSessionRoot() string {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.sessionRoot
}

func (a *Agent) Stop() error { return nil }

// ── ProviderSwitcher ────────────────────────────────────────────

func (a *Agent) SetProviders(providers []core.ProviderConfig) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.providers = providers
}

func (a *Agent) Providers() []core.ProviderConfig {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return append([]core.ProviderConfig{}, a.providers...)
}

func (a *Agent) SetProvider(name string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	for i, p := range a.providers {
		if p.Name == name {
			a.activeIdx = i
			return nil
		}
	}
	return fmt.Errorf("dsh: unknown provider %q", name)
}

func (a *Agent) ActiveProvider() string {
	a.mu.RLock()
	defer a.mu.RUnlock()
	if a.activeIdx >= 0 && a.activeIdx < len(a.providers) {
		return a.providers[a.activeIdx].Name
	}
	return ""
}

// ── MemoryFileProvider ──────────────────────────────────────────

func (a *Agent) ProjectMemoryFile() string {
	absDir, err := filepath.Abs(a.GetWorkDir())
	if err != nil {
		absDir = a.GetWorkDir()
	}
	return filepath.Join(absDir, "DSH.md")
}

// ── ContextCompressor ───────────────────────────────────────────
// The SDK runtime mounts its own context-compaction plugin; no manual
// compress command exists.

func (a *Agent) CompressCommand() string { return "" }
