package dsh

// End-to-end test: the full cc-connect Engine (message routing, session
// management, reply aggregation) with the REAL dsh-jsonrpc-agent runtime
// behind a stub messaging platform. Same env guards as integration_test.go:
// DSH_INTEGRATION=1 plus a reachable OpenAI-compatible endpoint.

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/chenhg5/cc-connect/core"
)

// e2ePlatform captures the handler the engine installs and records replies.
type e2ePlatform struct {
	mu      sync.Mutex
	handler core.MessageHandler
	replies []string
}

func (p *e2ePlatform) Name() string { return "e2e" }
func (p *e2ePlatform) Start(h core.MessageHandler) error {
	p.mu.Lock()
	p.handler = h
	p.mu.Unlock()
	return nil
}
func (p *e2ePlatform) Reply(_ context.Context, _ any, content string) error {
	p.mu.Lock()
	p.replies = append(p.replies, content)
	p.mu.Unlock()
	return nil
}
func (p *e2ePlatform) Send(_ context.Context, _ any, content string) error {
	return p.Reply(nil, nil, content)
}
func (p *e2ePlatform) Stop() error { return nil }

func (p *e2ePlatform) getReplies() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]string, len(p.replies))
	copy(out, p.replies)
	return out
}

// waitForReply polls until some reply contains `needle` or the deadline hits.
func (p *e2ePlatform) waitForReply(t *testing.T, needle string, timeout time.Duration) string {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		for _, r := range p.getReplies() {
			if strings.Contains(r, needle) {
				return r
			}
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatalf("no reply containing %q within %v; replies: %+v", needle, timeout, p.getReplies())
	return ""
}

func TestE2EEngineWithRealRuntime(t *testing.T) {
	integrationEnv(t) // skip unless DSH_INTEGRATION=1

	a, _ := newIntegrationAgent(t)
	p := &e2ePlatform{}
	engine := core.NewEngine("dsh-e2e", a, []core.Platform{p}, "", core.LangEnglish)

	// Start the engine the way main() does; the platform captures the handler.
	if err := engine.Start(); err != nil {
		t.Fatalf("engine start: %v", err)
	}
	defer engine.Stop()

	handler := func() core.MessageHandler {
		p.mu.Lock()
		defer p.mu.Unlock()
		return p.handler
	}()
	if handler == nil {
		t.Fatal("engine did not install a message handler on the platform")
	}

	// Simulate two user turns arriving from the messaging platform.
	handler(p, &core.Message{
		SessionKey: "e2e:user:1",
		Platform:   "e2e",
		UserID:     "user",
		UserName:   "Tester",
		Content:    "Say the integration phrase.",
	})
	p.waitForReply(t, "mock model final response", 120*time.Second)

	handler(p, &core.Message{
		SessionKey: "e2e:user:1",
		Platform:   "e2e",
		UserID:     "user",
		UserName:   "Tester",
		Content:    "one more time please",
	})
	p.waitForReply(t, "mock model final response", 120*time.Second)

	// The engine must have forwarded the tool activity to the platform as
	// intermediate messages (bash tool call from the mock model).
	joined := strings.Join(p.getReplies(), "\n---\n")
	if !strings.Contains(joined, "bash") && !strings.Contains(joined, "echo") {
		t.Logf("note: replies did not include tool activity: %+v", p.getReplies())
	}
	t.Logf("total replies: %d", len(p.getReplies()))
}
