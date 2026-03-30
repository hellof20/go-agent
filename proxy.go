package agent

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	llm "github.com/hellof20/go-llm"
)

// ProxyStreamOptions configures the proxy stream function.
type ProxyStreamOptions struct {
	// AuthToken is the Bearer token for the proxy server.
	AuthToken string

	// ProxyURL is the proxy server URL (e.g., "https://genai.example.com").
	ProxyURL string
}

// ProxyEvent represents events sent by the proxy server.
// The server strips the partial field from delta events to reduce bandwidth.
type ProxyEvent struct {
	Type             string          `json:"type"`
	ContentIndex     int             `json:"contentIndex,omitempty"`
	Delta            string          `json:"delta,omitempty"`
	ContentSignature string          `json:"contentSignature,omitempty"`
	ID               string          `json:"id,omitempty"`
	ToolName         string          `json:"toolName,omitempty"`
	Reason           string          `json:"reason,omitempty"`
	ErrorMessage     string          `json:"errorMessage,omitempty"`
	Usage            json.RawMessage `json:"usage,omitempty"`
}

// NewProxyStreamFn creates a StreamFn that proxies LLM calls through a server.
//
// Example:
//
//	agent := NewAgent(AgentOptions{
//	    StreamFn: NewProxyStreamFn(ProxyStreamOptions{
//	        AuthToken: "your-token",
//	        ProxyURL:  "https://genai.example.com",
//	    }),
//	})
func NewProxyStreamFn(opts ProxyStreamOptions) StreamFn {
	return func(ctx context.Context, req llm.ConversationRequest) (<-chan llm.StreamEvent, error) {
		ch := make(chan llm.StreamEvent, 32)

		go func() {
			defer close(ch)
			streamProxy(ctx, req, opts, ch)
		}()

		return ch, nil
	}
}

func streamProxy(ctx context.Context, req llm.ConversationRequest, opts ProxyStreamOptions, ch chan<- llm.StreamEvent) {
	body, err := json.Marshal(map[string]any{
		"model": map[string]any{
			"id":       req.Model,
			"provider": req.Provider,
		},
		"context": map[string]any{
			"systemPrompt": req.SystemPrompt,
			"messages":     req.Messages,
			"tools":        req.Tools,
		},
		"options": req.Params,
	})
	if err != nil {
		ch <- llm.StreamEvent{Type: llm.EventError, Error: fmt.Errorf("failed to marshal request: %w", err)}
		return
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, opts.ProxyURL+"/api/stream", bytes.NewReader(body))
	if err != nil {
		ch <- llm.StreamEvent{Type: llm.EventError, Error: fmt.Errorf("failed to create request: %w", err)}
		return
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if opts.AuthToken != "" {
		httpReq.Header.Set("Authorization", "Bearer "+opts.AuthToken)
	}

	resp, err := http.DefaultClient.Do(httpReq)
	if err != nil {
		if ctx.Err() != nil {
			ch <- llm.StreamEvent{Type: llm.EventError, Error: fmt.Errorf("request aborted")}
			return
		}
		ch <- llm.StreamEvent{Type: llm.EventError, Error: fmt.Errorf("proxy request failed: %w", err)}
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		bodyBytes, _ := io.ReadAll(resp.Body)
		var errData struct {
			Error string `json:"error"`
		}
		errMsg := fmt.Sprintf("proxy error: %d %s", resp.StatusCode, resp.Status)
		if json.Unmarshal(bodyBytes, &errData) == nil && errData.Error != "" {
			errMsg = fmt.Sprintf("proxy error: %s", errData.Error)
		}
		ch <- llm.StreamEvent{Type: llm.EventError, Error: fmt.Errorf("%s", errMsg)}
		return
	}

	// State for reconstructing partial messages
	var currentToolCallID string
	var currentToolCallName string
	var toolCallArgsBuffer string

	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		if ctx.Err() != nil {
			ch <- llm.StreamEvent{Type: llm.EventError, Error: fmt.Errorf("request aborted")}
			return
		}

		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimSpace(line[6:])
		if data == "" {
			continue
		}

		var proxyEvent ProxyEvent
		if err := json.Unmarshal([]byte(data), &proxyEvent); err != nil {
			continue
		}

		switch proxyEvent.Type {
		case "start":
			// No-op, proxy start

		case "text_start":
			ch <- llm.StreamEvent{Type: llm.EventTextStart}

		case "text_delta":
			ch <- llm.StreamEvent{Type: llm.EventTextDelta, Content: proxyEvent.Delta}

		case "text_end":
			ch <- llm.StreamEvent{Type: llm.EventTextEnd}

		case "thinking_start":
			ch <- llm.StreamEvent{Type: llm.EventThinkingStart}

		case "thinking_delta":
			ch <- llm.StreamEvent{Type: llm.EventThinkingDelta, Content: proxyEvent.Delta}

		case "thinking_end":
			ch <- llm.StreamEvent{Type: llm.EventThinkingEnd}

		case "toolcall_start":
			currentToolCallID = proxyEvent.ID
			currentToolCallName = proxyEvent.ToolName
			toolCallArgsBuffer = ""
			ch <- llm.StreamEvent{
				Type: llm.EventToolCallStart,
				ToolCall: &llm.ToolCall{
					ID:   proxyEvent.ID,
					Name: proxyEvent.ToolName,
				},
			}

		case "toolcall_delta":
			toolCallArgsBuffer += proxyEvent.Delta
			ch <- llm.StreamEvent{
				Type:         llm.EventToolCallDelta,
				ToolCallArgs: proxyEvent.Delta,
			}

		case "toolcall_end":
			var args map[string]any
			if toolCallArgsBuffer != "" {
				json.Unmarshal([]byte(toolCallArgsBuffer), &args)
			}
			ch <- llm.StreamEvent{
				Type: llm.EventToolCallEnd,
				ToolCall: &llm.ToolCall{
					ID:   currentToolCallID,
					Name: currentToolCallName,
					Args: args,
				},
			}
			currentToolCallID = ""
			currentToolCallName = ""
			toolCallArgsBuffer = ""

		case "done":
			finishReason := llm.FinishStop
			if proxyEvent.Reason == "toolUse" || proxyEvent.Reason == "tool_calls" {
				finishReason = llm.FinishToolCalls
			} else if proxyEvent.Reason == "length" {
				finishReason = llm.FinishLength
			}
			var usage *llm.TokenUsage
			if len(proxyEvent.Usage) > 0 {
				usage = &llm.TokenUsage{}
				json.Unmarshal(proxyEvent.Usage, usage)
			}
			ch <- llm.StreamEvent{
				Type:         llm.EventDone,
				FinishReason: finishReason,
				Usage:        usage,
			}

		case "error":
			errMsg := "proxy stream error"
			if proxyEvent.ErrorMessage != "" {
				errMsg = proxyEvent.ErrorMessage
			}
			ch <- llm.StreamEvent{
				Type:  llm.EventError,
				Error: fmt.Errorf("%s", errMsg),
			}
		}
	}

	if err := scanner.Err(); err != nil && ctx.Err() == nil {
		ch <- llm.StreamEvent{Type: llm.EventError, Error: fmt.Errorf("stream read error: %w", err)}
	}
}
