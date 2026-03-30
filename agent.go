package agent

import (
	"context"
	"fmt"
	"sync"
	"time"

	llm "github.com/hellof20/go-llm"
)

// AgentOptions configures the Agent.
type AgentOptions struct {
	Provider         llm.Provider
	Model            llm.Model
	SystemPrompt     string
	ThinkingLevel    ThinkingLevel
	Tools            []AgentTool
	Params           map[string]any
	SteeringMode     QueueMode
	FollowUpMode     QueueMode
	ToolExecution    ToolExecutionMode
	TransformContext TransformContextFn
	BeforeToolCall   BeforeToolCallFn
	AfterToolCall    AfterToolCallFn

	// ConvertToLlm converts AgentMessages to LLM-compatible Messages.
	// If nil, the default converter is used.
	ConvertToLlm ConvertToLlmFn

	// StreamFn replaces Provider.ChatStream for custom streaming (e.g., proxy).
	StreamFn StreamFn

	// SessionID for provider-side caching.
	SessionID string

	// GetApiKey resolves an API key dynamically for each LLM call.
	GetApiKey GetApiKeyFn

	// OnPayload inspects or replaces provider payloads before sending.
	OnPayload OnPayloadFn

	// Transport is the preferred transport.
	Transport Transport

	// MaxRetryDelayMs is the maximum delay for server-requested retries.
	MaxRetryDelayMs int
}

// Agent manages conversation state and drives the agent loop.
type Agent struct {
	mu sync.Mutex

	state AgentState

	provider         llm.Provider
	listeners        []func(AgentEvent)
	cancelFn         context.CancelFunc
	steeringQueue    []AgentMessage
	followUpQueue    []AgentMessage
	steeringMode     QueueMode
	followUpMode     QueueMode
	toolExecution    ToolExecutionMode
	transformContext TransformContextFn
	beforeToolCall   BeforeToolCallFn
	afterToolCall    AfterToolCallFn
	convertToLlm     ConvertToLlmFn
	streamFn         StreamFn
	sessionID        string
	getApiKey        GetApiKeyFn
	onPayload        OnPayloadFn

	transport        Transport
	maxRetryDelayMs  int

	runningDone chan struct{}
}

// NewAgent creates a new Agent with the given options.
func NewAgent(opts AgentOptions) *Agent {
	steeringMode := opts.SteeringMode
	if steeringMode == "" {
		steeringMode = QueueModeOneAtTime
	}
	followUpMode := opts.FollowUpMode
	if followUpMode == "" {
		followUpMode = QueueModeOneAtTime
	}
	toolExec := opts.ToolExecution
	if toolExec == "" {
		toolExec = ToolExecutionParallel
	}
	thinkingLevel := opts.ThinkingLevel
	if thinkingLevel == "" {
		thinkingLevel = ThinkingAuto
	}

	return &Agent{
		state: AgentState{
			SystemPrompt:    opts.SystemPrompt,
			Model:           opts.Model,
			ThinkingLevel:   thinkingLevel,
			Tools:           opts.Tools,
			Messages:        nil,
			IsStreaming:      false,
			PendingToolCalls: make(map[string]struct{}),
			Params:          opts.Params,
		},
		provider:         opts.Provider,
		steeringMode:     steeringMode,
		followUpMode:     followUpMode,
		toolExecution:    toolExec,
		transformContext: opts.TransformContext,
		beforeToolCall:   opts.BeforeToolCall,
		afterToolCall:    opts.AfterToolCall,
		convertToLlm:    opts.ConvertToLlm,
		streamFn:         opts.StreamFn,
		sessionID:        opts.SessionID,
		getApiKey:        opts.GetApiKey,
		onPayload:        opts.OnPayload,

		transport:        opts.Transport,
		maxRetryDelayMs:  opts.MaxRetryDelayMs,
	}
}

// State returns a copy of the current agent state.
func (a *Agent) State() AgentState {
	a.mu.Lock()
	defer a.mu.Unlock()
	s := a.state
	s.Messages = make([]AgentMessage, len(a.state.Messages))
	copy(s.Messages, a.state.Messages)
	pending := make(map[string]struct{}, len(a.state.PendingToolCalls))
	for k, v := range a.state.PendingToolCalls {
		pending[k] = v
	}
	s.PendingToolCalls = pending
	return s
}

// Subscribe registers an event listener and returns an unsubscribe function.
func (a *Agent) Subscribe(fn func(AgentEvent)) func() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.listeners = append(a.listeners, fn)
	idx := len(a.listeners) - 1
	return func() {
		a.mu.Lock()
		defer a.mu.Unlock()
		a.listeners = append(a.listeners[:idx], a.listeners[idx+1:]...)
	}
}

// SetSystemPrompt updates the system prompt.
func (a *Agent) SetSystemPrompt(v string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.SystemPrompt = v
}

// SetModel updates the model (including provider routing).
func (a *Agent) SetModel(model llm.Model) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Model = model
}

// SetThinkingLevel updates the thinking level.
func (a *Agent) SetThinkingLevel(l ThinkingLevel) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.ThinkingLevel = l
}

// SetTools updates the available tools.
func (a *Agent) SetTools(tools []AgentTool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Tools = tools
}

// SetParams updates model parameters.
func (a *Agent) SetParams(params map[string]any) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Params = params
}

// SetToolExecution updates the tool execution mode.
func (a *Agent) SetToolExecution(mode ToolExecutionMode) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.toolExecution = mode
}

// SetBeforeToolCall sets the before-tool-call hook.
func (a *Agent) SetBeforeToolCall(fn BeforeToolCallFn) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.beforeToolCall = fn
}

// SetAfterToolCall sets the after-tool-call hook.
func (a *Agent) SetAfterToolCall(fn AfterToolCallFn) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.afterToolCall = fn
}

// SetConvertToLlm sets the custom message converter.
func (a *Agent) SetConvertToLlm(fn ConvertToLlmFn) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.convertToLlm = fn
}

// SetStreamFn sets a custom stream function.
func (a *Agent) SetStreamFn(fn StreamFn) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.streamFn = fn
}

// SessionID returns the current session ID.
func (a *Agent) SessionID() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.sessionID
}

// SetSessionID sets the session ID for provider caching.
func (a *Agent) SetSessionID(id string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.sessionID = id
}

// SetGetApiKey sets the dynamic API key resolver.
func (a *Agent) SetGetApiKey(fn GetApiKeyFn) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.getApiKey = fn
}

// SetOnPayload sets the payload inspection hook.
func (a *Agent) SetOnPayload(fn OnPayloadFn) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.onPayload = fn
}


// SetTransport sets the preferred transport.
func (a *Agent) SetTransport(t Transport) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.transport = t
}

// GetTransport returns the current transport.
func (a *Agent) GetTransport() Transport {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.transport
}

// SetMaxRetryDelayMs sets the maximum retry delay.
func (a *Agent) SetMaxRetryDelayMs(ms int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.maxRetryDelayMs = ms
}

// GetMaxRetryDelayMs returns the current max retry delay.
func (a *Agent) GetMaxRetryDelayMs() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.maxRetryDelayMs
}

// SetSteeringMode sets the steering message dequeue mode.
func (a *Agent) SetSteeringMode(mode QueueMode) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.steeringMode = mode
}

// SetFollowUpMode sets the follow-up message dequeue mode.
func (a *Agent) SetFollowUpMode(mode QueueMode) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.followUpMode = mode
}

// ReplaceMessages replaces all messages.
func (a *Agent) ReplaceMessages(msgs []AgentMessage) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Messages = make([]AgentMessage, len(msgs))
	copy(a.state.Messages, msgs)
}

// AppendMessage appends a message.
func (a *Agent) AppendMessage(m AgentMessage) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Messages = append(a.state.Messages, m)
}

// ClearMessages clears all messages.
func (a *Agent) ClearMessages() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Messages = nil
}

// Steer queues a steering message for delivery during the current run.
func (a *Agent) Steer(m AgentMessage) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.steeringQueue = append(a.steeringQueue, m)
}

// FollowUp queues a follow-up message for after the agent finishes.
func (a *Agent) FollowUp(m AgentMessage) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.followUpQueue = append(a.followUpQueue, m)
}

// ClearSteeringQueue clears steering queue.
func (a *Agent) ClearSteeringQueue() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.steeringQueue = nil
}

// ClearFollowUpQueue clears follow-up queue.
func (a *Agent) ClearFollowUpQueue() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.followUpQueue = nil
}

// ClearAllQueues clears both queues.
func (a *Agent) ClearAllQueues() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.steeringQueue = nil
	a.followUpQueue = nil
}

// HasQueuedMessages returns true if there are pending messages.
func (a *Agent) HasQueuedMessages() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.steeringQueue) > 0 || len(a.followUpQueue) > 0
}

// Abort cancels the current running prompt.
func (a *Agent) Abort() {
	a.mu.Lock()
	cancel := a.cancelFn
	a.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// WaitForIdle blocks until the agent is no longer streaming.
func (a *Agent) WaitForIdle() {
	a.mu.Lock()
	done := a.runningDone
	a.mu.Unlock()
	if done != nil {
		<-done
	}
}

// Reset clears all state.
func (a *Agent) Reset() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Messages = nil
	a.state.IsStreaming = false
	a.state.StreamMessage = nil
	a.state.PendingToolCalls = make(map[string]struct{})
	a.state.Error = ""
	a.steeringQueue = nil
	a.followUpQueue = nil
}

// Prompt sends a text prompt to the agent.
func (a *Agent) Prompt(ctx context.Context, text string) error {
	msg := AgentMessage{
		Message: llm.Message{
			Role:    "user",
			Content: text,
		},
		Timestamp: time.Now(),
	}
	return a.PromptMessages(ctx, []AgentMessage{msg})
}

// PromptWithImages sends a text prompt with images.
func (a *Agent) PromptWithImages(ctx context.Context, text string, images []llm.Image) error {
	msg := AgentMessage{
		Message: llm.Message{
			Role:    "user",
			Content: text,
			Images:  images,
		},
		Timestamp: time.Now(),
	}
	return a.PromptMessages(ctx, []AgentMessage{msg})
}

// PromptMessages sends one or more messages as a prompt.
func (a *Agent) PromptMessages(ctx context.Context, messages []AgentMessage) error {
	a.mu.Lock()
	if a.state.IsStreaming {
		a.mu.Unlock()
		return fmt.Errorf("agent is already processing a prompt, use Steer() or FollowUp() to queue messages")
	}
	if a.provider == nil {
		a.mu.Unlock()
		return fmt.Errorf("no provider configured")
	}
	a.mu.Unlock()

	a.runLoop(ctx, messages, false)
	return nil
}

// Continue resumes from the current context.
func (a *Agent) Continue(ctx context.Context) error {
	a.mu.Lock()
	if a.state.IsStreaming {
		a.mu.Unlock()
		return fmt.Errorf("agent is already processing, wait for completion before continuing")
	}
	if len(a.state.Messages) == 0 {
		a.mu.Unlock()
		return fmt.Errorf("no messages to continue from")
	}
	lastRole := a.state.Messages[len(a.state.Messages)-1].Role
	if lastRole == "assistant" {
		// Try steering queue first
		steering := a.dequeueSteeringMessages()
		if len(steering) > 0 {
			a.mu.Unlock()
			a.runLoop(ctx, steering, true)
			return nil
		}
		followUp := a.dequeueFollowUpMessages()
		if len(followUp) > 0 {
			a.mu.Unlock()
			a.runLoop(ctx, followUp, false)
			return nil
		}
		a.mu.Unlock()
		return fmt.Errorf("cannot continue from message role: assistant")
	}
	a.mu.Unlock()

	a.runLoop(ctx, nil, false)
	return nil
}

func (a *Agent) dequeueSteeringMessages() []AgentMessage {
	if a.steeringMode == QueueModeOneAtTime {
		if len(a.steeringQueue) > 0 {
			first := a.steeringQueue[0]
			a.steeringQueue = a.steeringQueue[1:]
			return []AgentMessage{first}
		}
		return nil
	}
	msgs := a.steeringQueue
	a.steeringQueue = nil
	return msgs
}

func (a *Agent) dequeueFollowUpMessages() []AgentMessage {
	if a.followUpMode == QueueModeOneAtTime {
		if len(a.followUpQueue) > 0 {
			first := a.followUpQueue[0]
			a.followUpQueue = a.followUpQueue[1:]
			return []AgentMessage{first}
		}
		return nil
	}
	msgs := a.followUpQueue
	a.followUpQueue = nil
	return msgs
}

func (a *Agent) runLoop(ctx context.Context, messages []AgentMessage, skipInitialSteeringPoll bool) {
	done := make(chan struct{})
	loopCtx, cancel := context.WithCancel(ctx)

	a.mu.Lock()
	a.runningDone = done
	a.cancelFn = cancel
	a.state.IsStreaming = true
	a.state.StreamMessage = nil
	a.state.Error = ""

	agentCtx := AgentContext{
		SystemPrompt: a.state.SystemPrompt,
		Messages:     make([]AgentMessage, len(a.state.Messages)),
		Tools:        a.state.Tools,
	}
	copy(agentCtx.Messages, a.state.Messages)

	skipSteering := skipInitialSteeringPoll

	// Inject thinking level into params as a single unified key.
	// Each provider reads this key and maps it to its own format internally.
	params := a.state.Params
	if a.state.ThinkingLevel != "" && a.state.ThinkingLevel != ThinkingAuto {
		if params == nil {
			params = make(map[string]any)
		}
		params["thinking_level"] = string(a.state.ThinkingLevel)
	}

	config := AgentLoopConfig{
		Provider:         a.provider,
		Model:            a.state.Model.ID,
		ProviderName:     a.state.Model.Provider,
		Params:           params,
		ToolExecution:    a.toolExecution,
		TransformContext: a.transformContext,
		BeforeToolCall:   a.beforeToolCall,
		AfterToolCall:    a.afterToolCall,
		ConvertToLlm:    a.convertToLlm,
		StreamFn:         a.streamFn,
		SessionID:        a.sessionID,
		GetApiKey:        a.getApiKey,
		OnPayload:        a.onPayload,

		Transport:        a.transport,
		MaxRetryDelayMs:  a.maxRetryDelayMs,
		GetSteeringMessages: func() []AgentMessage {
			a.mu.Lock()
			defer a.mu.Unlock()
			if skipSteering {
				skipSteering = false
				return nil
			}
			return a.dequeueSteeringMessages()
		},
		GetFollowUpMessages: func() []AgentMessage {
			a.mu.Lock()
			defer a.mu.Unlock()
			return a.dequeueFollowUpMessages()
		},
	}
	a.mu.Unlock()

	defer func() {
		a.mu.Lock()
		a.state.IsStreaming = false
		a.state.StreamMessage = nil
		a.state.PendingToolCalls = make(map[string]struct{})
		a.cancelFn = nil
		a.runningDone = nil
		a.mu.Unlock()
		cancel()
		close(done)
	}()

	emit := func(event AgentEvent) {
		a.processLoopEvent(event)
	}

	if messages != nil {
		RunAgentLoop(loopCtx, messages, agentCtx, config, emit)
	} else {
		RunAgentLoopContinue(loopCtx, agentCtx, config, emit)
	}
}

func (a *Agent) processLoopEvent(event AgentEvent) {
	a.mu.Lock()
	switch event.Type {
	case EventMessageStart:
		if event.Message != nil {
			msg := *event.Message
			a.state.StreamMessage = &msg
		}
	case EventMessageUpdate:
		if event.Message != nil {
			msg := *event.Message
			a.state.StreamMessage = &msg
		}
	case EventMessageEnd:
		a.state.StreamMessage = nil
		if event.Message != nil {
			a.state.Messages = append(a.state.Messages, *event.Message)
		}
	case EventToolExecutionStart:
		a.state.PendingToolCalls[event.ToolCallID] = struct{}{}
	case EventToolExecutionEnd:
		delete(a.state.PendingToolCalls, event.ToolCallID)
	case EventTurnEnd:
		if event.Message != nil && event.Message.ErrorMessage != "" {
			a.state.Error = event.Message.ErrorMessage
		}
	case EventAgentEnd:
		a.state.IsStreaming = false
		a.state.StreamMessage = nil
	}
	a.mu.Unlock()

	a.emit(event)
}

func (a *Agent) emit(event AgentEvent) {
	a.mu.Lock()
	listeners := make([]func(AgentEvent), len(a.listeners))
	copy(listeners, a.listeners)
	a.mu.Unlock()

	for _, fn := range listeners {
		fn(event)
	}
}
