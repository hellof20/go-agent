package agent

import (
	"context"
	"time"

	llm "github.com/hellof20/go-llm"
)

// StreamFn is a function that streams LLM responses.
// It can replace the default Provider.ChatStream for proxy backends, etc.
type StreamFn func(ctx context.Context, req llm.ConversationRequest) (<-chan llm.StreamEvent, error)

// ConvertToLlmFn converts AgentMessages to LLM-compatible Messages before each LLM call.
// Custom message types should be filtered out or converted.
// Contract: must not panic. Return a safe fallback value instead.
type ConvertToLlmFn func(messages []AgentMessage) []llm.Message

// GetApiKeyFn resolves an API key dynamically for each LLM call.
// Useful for short-lived OAuth tokens that may expire during long-running tool execution.
type GetApiKeyFn func(provider string) (string, error)

// OnPayloadFn inspects or replaces provider payloads before they are sent.
type OnPayloadFn func(payload map[string]any) map[string]any

// Transport represents the preferred transport for providers.
type Transport string

const (
	TransportSSE       Transport = "sse"
	TransportWebSocket Transport = "websocket"
)

// ToolExecutionMode controls how tool calls from a single assistant message are executed.
type ToolExecutionMode string

const (
	ToolExecutionSequential ToolExecutionMode = "sequential"
	ToolExecutionParallel   ToolExecutionMode = "parallel"
)

// QueueMode controls how steering/follow-up messages are dequeued.
type QueueMode string

const (
	QueueModeAll       QueueMode = "all"
	QueueModeOneAtTime QueueMode = "one-at-a-time"
)

// ThinkingLevel controls the reasoning level for models that support it.
type ThinkingLevel string

const (
	ThinkingAuto     ThinkingLevel = "auto"
	ThinkingMinimal ThinkingLevel = "minimal"
	ThinkingLow     ThinkingLevel = "low"
	ThinkingMedium  ThinkingLevel = "medium"
	ThinkingHigh    ThinkingLevel = "high"
	ThinkingXHigh   ThinkingLevel = "xhigh"
)

// AgentMessage represents a message in the agent conversation.
// It wraps llm.Message with additional metadata.
type AgentMessage struct {
	llm.Message
	Timestamp    time.Time       `json:"timestamp"`
	StopReason   string          `json:"stopReason,omitempty"`
	ErrorMessage string          `json:"errorMessage,omitempty"`
	Thinking     string          `json:"thinking,omitempty"`
	ModelUsed    string          `json:"modelUsed,omitempty"`
	Usage        *llm.TokenUsage `json:"usage,omitempty"`
}

// AgentToolResult holds the result of a tool execution.
type AgentToolResult struct {
	Content string `json:"content"`
	IsError bool   `json:"isError,omitempty"`
	Details any    `json:"details,omitempty"`
}

// AgentToolUpdateFn is a callback for streaming tool execution progress.
type AgentToolUpdateFn func(partial AgentToolResult)

// AgentTool defines a tool available to the agent with execution logic.
type AgentTool struct {
	llm.ToolDefinition
	Label   string
	Execute func(ctx context.Context, toolCallID string, args map[string]any, onUpdate AgentToolUpdateFn) (AgentToolResult, error)
}

// AgentContext holds the current conversation context.
type AgentContext struct {
	SystemPrompt string
	Messages     []AgentMessage
	Tools        []AgentTool
}

// BeforeToolCallContext is passed to the BeforeToolCall hook.
type BeforeToolCallContext struct {
	AssistantMessage AgentMessage
	ToolCall         llm.ToolCall
	Args             map[string]any
	Context          AgentContext
}

// BeforeToolCallResult controls whether tool execution should proceed.
type BeforeToolCallResult struct {
	Block  bool
	Reason string
}

// AfterToolCallContext is passed to the AfterToolCall hook.
type AfterToolCallContext struct {
	AssistantMessage AgentMessage
	ToolCall         llm.ToolCall
	Args             map[string]any
	Result           AgentToolResult
	IsError          bool
	Context          AgentContext
}

// AfterToolCallResult allows overriding parts of the tool result.
// Merge semantics are field-by-field (no deep merge).
type AfterToolCallResult struct {
	Content *string
	Details any
	IsError *bool
}

// AgentEvent represents lifecycle events emitted by the agent.
type AgentEvent struct {
	Type string

	// agent_end
	Messages []AgentMessage

	// message_start, message_update, message_end, turn_end
	Message *AgentMessage

	// turn_end
	ToolResults []AgentMessage

	// message_update
	StreamEvent *llm.StreamEvent

	// tool_execution_start, tool_execution_update, tool_execution_end
	ToolCallID string
	ToolName   string
	Args       map[string]any

	// tool_execution_update
	PartialResult *AgentToolResult

	// tool_execution_end
	Result  *AgentToolResult
	IsError bool
}

// Event type constants
const (
	EventAgentStart          = "agent_start"
	EventAgentEnd            = "agent_end"
	EventTurnStart           = "turn_start"
	EventTurnEnd             = "turn_end"
	EventMessageStart        = "message_start"
	EventMessageUpdate       = "message_update"
	EventMessageEnd          = "message_end"
	EventToolExecutionStart  = "tool_execution_start"
	EventToolExecutionUpdate = "tool_execution_update"
	EventToolExecutionEnd    = "tool_execution_end"
)

// AgentState holds the complete state of the agent.
type AgentState struct {
	SystemPrompt    string
	Model           llm.Model
	ThinkingLevel   ThinkingLevel
	Tools           []AgentTool
	Messages        []AgentMessage
	IsStreaming      bool
	StreamMessage   *AgentMessage
	PendingToolCalls map[string]struct{}
	Error           string
	Params          map[string]any
}

// EventSink is a function that receives agent events.
type EventSink func(event AgentEvent)

// TransformContextFn transforms context before sending to LLM.
type TransformContextFn func(ctx context.Context, messages []AgentMessage) ([]AgentMessage, error)

// GetSteeringMessagesFn returns steering messages to inject mid-run.
type GetSteeringMessagesFn func() []AgentMessage

// GetFollowUpMessagesFn returns follow-up messages after the agent would stop.
type GetFollowUpMessagesFn func() []AgentMessage

// BeforeToolCallFn is called before tool execution.
type BeforeToolCallFn func(ctx context.Context, btc BeforeToolCallContext) (*BeforeToolCallResult, error)

// AfterToolCallFn is called after tool execution.
type AfterToolCallFn func(ctx context.Context, atc AfterToolCallContext) (*AfterToolCallResult, error)

// AgentLoopConfig configures the agent loop behavior.
type AgentLoopConfig struct {
	Provider             llm.Provider
	Model                string
	ProviderName         string
	Params               map[string]any
	ToolExecution        ToolExecutionMode
	TransformContext     TransformContextFn
	GetSteeringMessages  GetSteeringMessagesFn
	GetFollowUpMessages  GetFollowUpMessagesFn
	BeforeToolCall       BeforeToolCallFn
	AfterToolCall        AfterToolCallFn

	// ConvertToLlm converts AgentMessages to LLM-compatible Messages.
	// If nil, the default converter (filter user/assistant/tool) is used.
	ConvertToLlm ConvertToLlmFn

	// StreamFn replaces the default Provider.ChatStream for custom streaming.
	// If nil, Provider.ChatStream is used.
	StreamFn StreamFn

	// GetApiKey resolves an API key dynamically for each LLM call.
	GetApiKey GetApiKeyFn

	// SessionID for provider-side caching.
	SessionID string

	// OnPayload inspects or replaces provider payloads before sending.
	OnPayload OnPayloadFn

	// Transport is the preferred transport (e.g., "sse").
	Transport Transport

	// MaxRetryDelayMs is the maximum delay for server-requested retries.
	// Default: 60000. Set to 0 to disable.
	MaxRetryDelayMs int
}
