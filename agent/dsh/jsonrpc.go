package dsh

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"sync"
)

// jsonrpcMessage is one frame of the newline-delimited JSON-RPC 2.0 wire
// protocol spoken by the DeepSeek Harness SDK runtime (dsh-sdk-protocol).
// Frames with id+method are requests, id alone is a response, and method
// alone is a notification.
type jsonrpcMessage struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *jsonrpcError   `json:"error,omitempty"`
}

type jsonrpcError struct {
	Code    int             `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
}

func (e *jsonrpcError) Error() string {
	if e.Data != nil {
		return fmt.Sprintf("dsh runtime error %d: %s (%s)", e.Code, e.Message, string(e.Data))
	}
	return fmt.Sprintf("dsh runtime error %d: %s", e.Code, e.Message)
}

// jsonrpcNotification is a server-initiated notification (method, no id).
type jsonrpcNotification struct {
	Method  string         `json:"method"`
	Payload map[string]any `json:"params"`
}

// jsonrpcConn multiplexes JSON-RPC requests over the runtime's stdio. A single
// reader goroutine dispatches responses to waiting callers and forwards
// notifications/requests to the handler.
type jsonrpcConn struct {
	writeMu sync.Mutex
	stdin   io.WriteCloser

	mu       sync.Mutex
	nextID   int
	pending  map[string]chan *jsonrpcMessage
	closed   bool
	closeErr error
}

func newJSONRPCConn(stdin io.WriteCloser) *jsonrpcConn {
	return &jsonrpcConn{stdin: stdin, pending: make(map[string]chan *jsonrpcMessage)}
}

// write marshals and sends one frame. Line-delimited, compact JSON.
func (c *jsonrpcConn) write(msg any) error {
	c.mu.Lock()
	closed := c.closed
	err := c.closeErr
	c.mu.Unlock()
	if closed {
		if err != nil {
			return fmt.Errorf("dsh runtime transport closed: %w", err)
		}
		return fmt.Errorf("dsh runtime transport closed")
	}
	data, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	data = append(data, '\n')
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	if _, err := c.stdin.Write(data); err != nil {
		c.fail(err)
		return fmt.Errorf("dsh runtime write: %w", err)
	}
	return nil
}

// request sends a JSON-RPC request and waits for its response.
func (c *jsonrpcConn) request(ctx context.Context, method string, params any) (json.RawMessage, error) {
	c.mu.Lock()
	if c.closed {
		err := c.closeErr
		c.mu.Unlock()
		if err != nil {
			return nil, fmt.Errorf("dsh runtime transport closed: %w", err)
		}
		return nil, fmt.Errorf("dsh runtime transport closed")
	}
	c.nextID++
	// The pending-map key must be the raw wire form of the id (e.g. `"cc-1"`
	// including quotes) so it matches msg.ID in readLoop.
	idWire, err := json.Marshal(fmt.Sprintf("cc-%d", c.nextID))
	if err != nil {
		c.mu.Unlock()
		return nil, err
	}
	key := string(idWire)
	ch := make(chan *jsonrpcMessage, 1)
	c.pending[key] = ch
	c.mu.Unlock()

	defer func() {
		c.mu.Lock()
		delete(c.pending, key)
		c.mu.Unlock()
	}()

	payload := map[string]any{"jsonrpc": "2.0", "id": json.RawMessage(idWire), "method": method}
	if params != nil {
		payload["params"] = params
	}
	if err := c.write(payload); err != nil {
		return nil, err
	}

	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case msg, ok := <-ch:
		if !ok || msg == nil {
			// fail() releases pending waiters with nil: transport is gone.
			return nil, fmt.Errorf("dsh runtime transport closed")
		}
		if msg.Error != nil {
			return nil, msg.Error
		}
		return msg.Result, nil
	}
}

// notify sends a notification (no response expected).
func (c *jsonrpcConn) notify(method string, params any) error {
	payload := map[string]any{"jsonrpc": "2.0", "method": method}
	if params != nil {
		payload["params"] = params
	}
	return c.write(payload)
}

// respond replies to a server-initiated request.
func (c *jsonrpcConn) respond(id json.RawMessage, result any) error {
	return c.write(map[string]any{"jsonrpc": "2.0", "id": id, "result": result})
}

// fail unblocks all pending requesters with the given transport error.
func (c *jsonrpcConn) fail(err error) {
	c.mu.Lock()
	if !c.closed {
		c.closed = true
		c.closeErr = err
	}
	pending := c.pending
	c.pending = make(map[string]chan *jsonrpcMessage)
	c.mu.Unlock()
	for _, ch := range pending {
		select {
		case ch <- nil:
		default:
		}
	}
}

// readLoop consumes stdout lines until EOF. Every decoded frame is routed:
// responses to pending requests, everything else to onNotification/onRequest.
func (c *jsonrpcConn) readLoop(stdout io.Reader, onNotification func(jsonrpcNotification), onRequest func(id json.RawMessage, method string, params map[string]any)) {
	scanner := bufio.NewScanner(stdout)
	scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var msg jsonrpcMessage
		if err := json.Unmarshal(line, &msg); err != nil {
			slog.Debug("dsh: non-JSON line on stdout", "line", truncateForLog(string(line), 300))
			continue
		}

		// Server-initiated request (id + method): answer immediately so the
		// runtime never blocks, then let the handler decide what to log.
		if len(msg.ID) > 0 && msg.Method != "" {
			if onRequest != nil {
				onRequest(msg.ID, msg.Method, decodeParams(msg.Params))
			}
			continue
		}
		// Response to one of our requests.
		if len(msg.ID) > 0 {
			c.mu.Lock()
			ch := c.pending[string(msg.ID)]
			delete(c.pending, string(msg.ID))
			c.mu.Unlock()
			if ch != nil {
				ch <- &msg
			}
			continue
		}
		// Notification.
		if msg.Method != "" && onNotification != nil {
			onNotification(jsonrpcNotification{Method: msg.Method, Payload: decodeParams(msg.Params)})
		}
	}
	if err := scanner.Err(); err != nil {
		slog.Debug("dsh: stdout scanner stopped", "error", err)
	}
	c.fail(fmt.Errorf("stdout closed"))
}

func decodeParams(raw json.RawMessage) map[string]any {
	if len(raw) == 0 {
		return map[string]any{}
	}
	var params map[string]any
	if err := json.Unmarshal(raw, &params); err != nil {
		return map[string]any{}
	}
	return params
}

func truncateForLog(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
