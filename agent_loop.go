package agent

import (
	"context"
	"fmt"
	"sync"
	"time"

	llm "github.com/hellof20/go-llm"
)

// RunAgentLoop starts an agent loop with new prompt messages.
func RunAgentLoop(
	ctx context.Context,
	prompts []AgentMessage,
	agentCtx AgentContext,
	config AgentLoopConfig,
	emit EventSink,
) []AgentMessage {
	newMessages := make([]AgentMessage, len(prompts))
	copy(newMessages, prompts)

	currentCtx := AgentContext{
		SystemPrompt: agentCtx.SystemPrompt,
		Messages:     make([]AgentMessage, 0, len(agentCtx.Messages)+len(prompts)),
		Tools:        agentCtx.Tools,
	}
	currentCtx.Messages = append(currentCtx.Messages, agentCtx.Messages...)
	currentCtx.Messages = append(currentCtx.Messages, prompts...)

	emit(AgentEvent{Type: EventAgentStart})
	emit(AgentEvent{Type: EventTurnStart})
	for i := range prompts {
		emit(AgentEvent{Type: EventMessageStart, Message: &prompts[i]})
		emit(AgentEvent{Type: EventMessageEnd, Message: &prompts[i]})
	}

	runLoop(ctx, &currentCtx, &newMessages, config, emit)
	return newMessages
}

// RunAgentLoopContinue continues an agent loop from existing context.
func RunAgentLoopContinue(
	ctx context.Context,
	agentCtx AgentContext,
	config AgentLoopConfig,
	emit EventSink,
) []AgentMessage {
	var newMessages []AgentMessage
	currentCtx := AgentContext{
		SystemPrompt: agentCtx.SystemPrompt,
		Messages:     make([]AgentMessage, len(agentCtx.Messages)),
		Tools:        agentCtx.Tools,
	}
	copy(currentCtx.Messages, agentCtx.Messages)

	emit(AgentEvent{Type: EventAgentStart})
	emit(AgentEvent{Type: EventTurnStart})

	runLoop(ctx, &currentCtx, &newMessages, config, emit)
	return newMessages
}

func runLoop(
	ctx context.Context,
	currentCtx *AgentContext,
	newMessages *[]AgentMessage,
	config AgentLoopConfig,
	emit EventSink,
) {
	firstTurn := true

	// Check for steering messages at start
	var pendingMessages []AgentMessage
	if config.GetSteeringMessages != nil {
		pendingMessages = config.GetSteeringMessages()
	}

	for {
		hasMoreToolCalls := true

		for hasMoreToolCalls || len(pendingMessages) > 0 {
			if !firstTurn {
				emit(AgentEvent{Type: EventTurnStart})
			} else {
				firstTurn = false
			}

			// Inject pending messages
			if len(pendingMessages) > 0 {
				for i := range pendingMessages {
					emit(AgentEvent{Type: EventMessageStart, Message: &pendingMessages[i]})
					emit(AgentEvent{Type: EventMessageEnd, Message: &pendingMessages[i]})
					currentCtx.Messages = append(currentCtx.Messages, pendingMessages[i])
					*newMessages = append(*newMessages, pendingMessages[i])
				}
				pendingMessages = nil
			}

			// Stream assistant response
			msg := streamAssistantResponse(ctx, currentCtx, config, emit)
			*newMessages = append(*newMessages, msg)

			if msg.StopReason == "error" || msg.StopReason == "aborted" {
				emit(AgentEvent{Type: EventTurnEnd, Message: &msg, ToolResults: nil})
				emit(AgentEvent{Type: EventAgentEnd, Messages: *newMessages})
				return
			}

			// Check for tool calls
			hasMoreToolCalls = len(msg.ToolCalls) > 0

			var toolResults []AgentMessage
			if hasMoreToolCalls {
				toolResults = executeToolCalls(ctx, currentCtx, msg, config, emit)
				for _, tr := range toolResults {
					currentCtx.Messages = append(currentCtx.Messages, tr)
					*newMessages = append(*newMessages, tr)
				}
			}

			emit(AgentEvent{Type: EventTurnEnd, Message: &msg, ToolResults: toolResults})

			if config.GetSteeringMessages != nil {
				pendingMessages = config.GetSteeringMessages()
			}
		}

		// Check for follow-up messages
		if config.GetFollowUpMessages != nil {
			followUp := config.GetFollowUpMessages()
			if len(followUp) > 0 {
				pendingMessages = followUp
				continue
			}
		}

		break
	}

	emit(AgentEvent{Type: EventAgentEnd, Messages: *newMessages})
}

func streamAssistantResponse(
	ctx context.Context,
	agentCtx *AgentContext,
	config AgentLoopConfig,
	emit EventSink,
) AgentMessage {
	// Apply context transform
	messages := agentCtx.Messages
	if config.TransformContext != nil {
		transformed, err := config.TransformContext(ctx, messages)
		if err == nil {
			messages = transformed
		}
	}

	// Convert AgentMessages to llm.Messages using custom or default converter
	var llmMessages []llm.Message
	if config.ConvertToLlm != nil {
		llmMessages = config.ConvertToLlm(messages)
	} else {
		llmMessages = defaultConvertToLLM(messages)
	}

	// Copy params to avoid mutating the original
	params := make(map[string]any)
	for k, v := range config.Params {
		params[k] = v
	}

	// Inject session ID (provider-level, e.g. OpenAI Codex caching)
	if config.SessionID != "" {
		params["session_id"] = config.SessionID
	}

	// Resolve dynamic API key
	if config.GetApiKey != nil {
		apiKey, err := config.GetApiKey(config.ProviderName)
		if err == nil && apiKey != "" {
			params["api_key"] = apiKey
		}
	}

	req := llm.ConversationRequest{
		Messages:     llmMessages,
		SystemPrompt: agentCtx.SystemPrompt,
		Model:        config.Model,
		Provider:     config.ProviderName,
		Tools:        extractToolDefs(agentCtx.Tools),
		Params:       params,
	}

	// Apply payload hook
	if config.OnPayload != nil {
		payload := map[string]any{
			"messages":      req.Messages,
			"system_prompt": req.SystemPrompt,
			"model":         req.Model,
			"provider":      req.Provider,
			"tools":         req.Tools,
			"params":        req.Params,
		}
		payload = config.OnPayload(payload)
		if p, ok := payload["params"].(map[string]any); ok {
			req.Params = p
		}
	}

	// Use custom StreamFn or default Provider.ChatStream
	var ch <-chan llm.StreamEvent
	var err error
	if config.StreamFn != nil {
		ch, err = config.StreamFn(ctx, req)
	} else {
		ch, err = config.Provider.ChatStream(ctx, req)
	}
	if err != nil {
		errMsg := AgentMessage{
			Message: llm.Message{
				Role:    "assistant",
				Content: "",
			},
			Timestamp:    time.Now(),
			StopReason:   "error",
			ErrorMessage: err.Error(),
		}
		emit(AgentEvent{Type: EventMessageStart, Message: &errMsg})
		emit(AgentEvent{Type: EventMessageEnd, Message: &errMsg})
		agentCtx.Messages = append(agentCtx.Messages, errMsg)
		return errMsg
	}

	partial := AgentMessage{
		Message: llm.Message{
			Role: "assistant",
		},
		Timestamp: time.Now(),
		ModelUsed: config.Model,
	}

	started := false
	var toolCalls []llm.ToolCall
	var currentToolCall *llm.ToolCall
	var textContent string
	var thinkingContent string
	var toolCallArgsBuffer string

	for event := range ch {
		switch event.Type {
		case llm.EventTextStart:
			if !started {
				started = true
				emit(AgentEvent{Type: EventMessageStart, Message: &partial})
			}

		case llm.EventTextDelta:
			textContent += event.Content
			partial.Content = textContent
			if !started {
				started = true
				emit(AgentEvent{Type: EventMessageStart, Message: &partial})
			}
			emit(AgentEvent{Type: EventMessageUpdate, Message: &partial, StreamEvent: &event})

		case llm.EventThinkingDelta:
			thinkingContent += event.Content
			partial.Thinking = thinkingContent
			if !started {
				started = true
				emit(AgentEvent{Type: EventMessageStart, Message: &partial})
			}
			emit(AgentEvent{Type: EventMessageUpdate, Message: &partial, StreamEvent: &event})

		case llm.EventToolCallStart:
			if !started {
				started = true
				emit(AgentEvent{Type: EventMessageStart, Message: &partial})
			}
			if event.ToolCall != nil {
				currentToolCall = &llm.ToolCall{
					ID:   event.ToolCall.ID,
					Name: event.ToolCall.Name,
				}
				toolCallArgsBuffer = ""
			}
			emit(AgentEvent{Type: EventMessageUpdate, Message: &partial, StreamEvent: &event})

		case llm.EventToolCallDelta:
			toolCallArgsBuffer += event.ToolCallArgs
			emit(AgentEvent{Type: EventMessageUpdate, Message: &partial, StreamEvent: &event})

		case llm.EventToolCallEnd:
			if event.ToolCall != nil {
				toolCalls = append(toolCalls, *event.ToolCall)
			} else if currentToolCall != nil {
				toolCalls = append(toolCalls, *currentToolCall)
			}
			currentToolCall = nil
			toolCallArgsBuffer = ""
			partial.ToolCalls = toolCalls
			emit(AgentEvent{Type: EventMessageUpdate, Message: &partial, StreamEvent: &event})

		case llm.EventDone:
			partial.Content = textContent
			partial.Thinking = thinkingContent
			partial.ToolCalls = toolCalls
			partial.Usage = event.Usage
			if event.FinishReason == llm.FinishToolCalls {
				partial.StopReason = "tool_calls"
			} else if event.FinishReason == llm.FinishStop {
				partial.StopReason = "stop"
			} else {
				partial.StopReason = event.FinishReason
			}

		case llm.EventError:
			partial.StopReason = "error"
			if event.Error != nil {
				partial.ErrorMessage = event.Error.Error()
			}
		}
	}

	// Ensure message_start was emitted
	if !started {
		emit(AgentEvent{Type: EventMessageStart, Message: &partial})
	}

	// Update context with final message
	agentCtx.Messages = append(agentCtx.Messages, partial)

	emit(AgentEvent{Type: EventMessageEnd, Message: &partial})
	return partial
}

func executeToolCalls(
	ctx context.Context,
	agentCtx *AgentContext,
	assistantMsg AgentMessage,
	config AgentLoopConfig,
	emit EventSink,
) []AgentMessage {
	if config.ToolExecution == ToolExecutionSequential {
		return executeToolCallsSequential(ctx, agentCtx, assistantMsg, config, emit)
	}
	return executeToolCallsParallel(ctx, agentCtx, assistantMsg, config, emit)
}

func executeToolCallsSequential(
	ctx context.Context,
	agentCtx *AgentContext,
	assistantMsg AgentMessage,
	config AgentLoopConfig,
	emit EventSink,
) []AgentMessage {
	var results []AgentMessage

	for _, tc := range assistantMsg.ToolCalls {
		emit(AgentEvent{
			Type:       EventToolExecutionStart,
			ToolCallID: tc.ID,
			ToolName:   tc.Name,
			Args:       tc.Args,
		})

		result, isError := prepareAndExecute(ctx, agentCtx, tc, assistantMsg, config, emit)
		resultMsg := buildToolResultMessage(tc, result, isError)

		emit(AgentEvent{
			Type:       EventToolExecutionEnd,
			ToolCallID: tc.ID,
			ToolName:   tc.Name,
			Result:     &result,
			IsError:    isError,
		})

		emit(AgentEvent{Type: EventMessageStart, Message: &resultMsg})
		emit(AgentEvent{Type: EventMessageEnd, Message: &resultMsg})

		results = append(results, resultMsg)
	}

	return results
}

func executeToolCallsParallel(
	ctx context.Context,
	agentCtx *AgentContext,
	assistantMsg AgentMessage,
	config AgentLoopConfig,
	emit EventSink,
) []AgentMessage {
	type preparedCall struct {
		tc   llm.ToolCall
		tool *AgentTool
		args map[string]any
	}

	var results []AgentMessage
	var runnableCalls []preparedCall

	// Prepare sequentially (beforeToolCall hooks run here)
	for _, tc := range assistantMsg.ToolCalls {
		emit(AgentEvent{
			Type:       EventToolExecutionStart,
			ToolCallID: tc.ID,
			ToolName:   tc.Name,
			Args:       tc.Args,
		})

		tool := findTool(agentCtx.Tools, tc.Name)
		if tool == nil {
			result := AgentToolResult{
				Content: fmt.Sprintf("tool %s not found", tc.Name),
				IsError: true,
			}
			emitToolEnd(emit, tc, result, true)
			results = append(results, buildToolResultMessage(tc, result, true))
			continue
		}

		if config.BeforeToolCall != nil {
			btcResult, err := config.BeforeToolCall(ctx, BeforeToolCallContext{
				AssistantMessage: assistantMsg,
				ToolCall:         tc,
				Args:             tc.Args,
				Context:          *agentCtx,
			})
			if err != nil || (btcResult != nil && btcResult.Block) {
				reason := "tool execution was blocked"
				if btcResult != nil && btcResult.Reason != "" {
					reason = btcResult.Reason
				} else if err != nil {
					reason = err.Error()
				}
				result := AgentToolResult{Content: reason, IsError: true}
				emitToolEnd(emit, tc, result, true)
				results = append(results, buildToolResultMessage(tc, result, true))
				continue
			}
		}

		runnableCalls = append(runnableCalls, preparedCall{tc: tc, tool: tool, args: tc.Args})
	}

	// Execute concurrently
	type executionResult struct {
		index  int
		result AgentToolResult
		isErr  bool
	}

	execResults := make([]executionResult, len(runnableCalls))
	var wg sync.WaitGroup
	for i, pc := range runnableCalls {
		wg.Add(1)
		go func(idx int, pc preparedCall) {
			defer wg.Done()
			result, isErr := executeTool(ctx, pc.tool, pc.tc, emit)
			execResults[idx] = executionResult{index: idx, result: result, isErr: isErr}
		}(i, pc)
	}
	wg.Wait()

	// Emit results in order and apply afterToolCall hooks
	for i, pc := range runnableCalls {
		er := execResults[i]
		result := er.result
		isErr := er.isErr

		if config.AfterToolCall != nil {
			atcResult, err := config.AfterToolCall(ctx, AfterToolCallContext{
				AssistantMessage: assistantMsg,
				ToolCall:         pc.tc,
				Args:             pc.args,
				Result:           result,
				IsError:          isErr,
				Context:          *agentCtx,
			})
			if err == nil && atcResult != nil {
				if atcResult.Content != nil {
					result.Content = *atcResult.Content
				}
				if atcResult.Details != nil {
					result.Details = atcResult.Details
				}
				if atcResult.IsError != nil {
					isErr = *atcResult.IsError
				}
			}
		}

		emitToolEnd(emit, pc.tc, result, isErr)
		resultMsg := buildToolResultMessage(pc.tc, result, isErr)
		emit(AgentEvent{Type: EventMessageStart, Message: &resultMsg})
		emit(AgentEvent{Type: EventMessageEnd, Message: &resultMsg})
		results = append(results, resultMsg)
	}

	return results
}

func prepareAndExecute(
	ctx context.Context,
	agentCtx *AgentContext,
	tc llm.ToolCall,
	assistantMsg AgentMessage,
	config AgentLoopConfig,
	emit EventSink,
) (AgentToolResult, bool) {
	tool := findTool(agentCtx.Tools, tc.Name)
	if tool == nil {
		return AgentToolResult{
			Content: fmt.Sprintf("tool %s not found", tc.Name),
			IsError: true,
		}, true
	}

	// beforeToolCall hook
	if config.BeforeToolCall != nil {
		btcResult, err := config.BeforeToolCall(ctx, BeforeToolCallContext{
			AssistantMessage: assistantMsg,
			ToolCall:         tc,
			Args:             tc.Args,
			Context:          *agentCtx,
		})
		if err != nil {
			return AgentToolResult{Content: err.Error(), IsError: true}, true
		}
		if btcResult != nil && btcResult.Block {
			reason := "tool execution was blocked"
			if btcResult.Reason != "" {
				reason = btcResult.Reason
			}
			return AgentToolResult{Content: reason, IsError: true}, true
		}
	}

	result, isErr := executeTool(ctx, tool, tc, emit)

	// afterToolCall hook
	if config.AfterToolCall != nil {
		atcResult, err := config.AfterToolCall(ctx, AfterToolCallContext{
			AssistantMessage: assistantMsg,
			ToolCall:         tc,
			Args:             tc.Args,
			Result:           result,
			IsError:          isErr,
			Context:          *agentCtx,
		})
		if err == nil && atcResult != nil {
			if atcResult.Content != nil {
				result.Content = *atcResult.Content
			}
			if atcResult.Details != nil {
				result.Details = atcResult.Details
			}
			if atcResult.IsError != nil {
				isErr = *atcResult.IsError
			}
		}
	}

	return result, isErr
}

func executeTool(
	ctx context.Context,
	tool *AgentTool,
	tc llm.ToolCall,
	emit EventSink,
) (AgentToolResult, bool) {
	onUpdate := func(partial AgentToolResult) {
		emit(AgentEvent{
			Type:          EventToolExecutionUpdate,
			ToolCallID:    tc.ID,
			ToolName:      tc.Name,
			Args:          tc.Args,
			PartialResult: &partial,
		})
	}

	result, err := tool.Execute(ctx, tc.ID, tc.Args, onUpdate)
	if err != nil {
		return AgentToolResult{
			Content: err.Error(),
			IsError: true,
		}, true
	}
	return result, false
}

func emitToolEnd(emit EventSink, tc llm.ToolCall, result AgentToolResult, isError bool) {
	emit(AgentEvent{
		Type:       EventToolExecutionEnd,
		ToolCallID: tc.ID,
		ToolName:   tc.Name,
		Result:     &result,
		IsError:    isError,
	})
}

func buildToolResultMessage(tc llm.ToolCall, result AgentToolResult, isError bool) AgentMessage {
	return AgentMessage{
		Message: llm.Message{
			Role: "tool",
			ToolResults: []llm.ToolResult{
				{
					ToolCallID: tc.ID,
					Name:       tc.Name,
					Content:    result.Content,
					IsError:    isError,
				},
			},
		},
		Timestamp: time.Now(),
	}
}

func findTool(tools []AgentTool, name string) *AgentTool {
	for i := range tools {
		if tools[i].Name == name {
			return &tools[i]
		}
	}
	return nil
}

func defaultConvertToLLM(messages []AgentMessage) []llm.Message {
	var result []llm.Message
	for _, m := range messages {
		if m.Role == "user" || m.Role == "assistant" || m.Role == "tool" {
			result = append(result, m.Message)
		}
	}
	return result
}

func extractToolDefs(tools []AgentTool) []llm.ToolDefinition {
	if len(tools) == 0 {
		return nil
	}
	defs := make([]llm.ToolDefinition, len(tools))
	for i, t := range tools {
		defs[i] = t.ToolDefinition
	}
	return defs
}
