package main

import (
	"bufio"
	"context"
	"fmt"
	"log"
	"os"
	"strings"

	agent "github.com/hellof20/go-agent"
	llm "github.com/hellof20/go-llm"
)

func main() {
	project := os.Getenv("GCP_PROJECT")
	location := os.Getenv("GCP_LOCATION")
	if project == "" || location == "" {
		log.Fatal("set GCP_PROJECT and GCP_LOCATION")
	}

	modelID := os.Getenv("MODEL")
	if modelID == "" {
		modelID = "claude-sonnet-4-6"
	}
	providerName := os.Getenv("PROVIDER")
	if providerName == "" {
		providerName = "claude-vertex"
	}

	// Register provider configs — providers are created lazily on first use
	cfg := llm.Config{Project: project, Location: location, RetryTimes: 3}
	registry := llm.NewProviderRegistry(providerName)
	registry.RegisterConfig("claude-vertex", cfg)
	registry.RegisterConfig("gemini-vertex", cfg)

	tools := []agent.AgentTool{
		{
			ToolDefinition: llm.ToolDefinition{
				Name:        "get_weather",
				Description: "Get current weather for a city",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"city": map[string]any{
							"type":        "string",
							"description": "city name",
						},
					},
					"required": []string{"city"},
				},
			},
			Label: "Weather Lookup",
			Execute: func(ctx context.Context, toolCallID string, args map[string]any, onUpdate agent.AgentToolUpdateFn) (agent.AgentToolResult, error) {
				city, _ := args["city"].(string)
				return agent.AgentToolResult{
					Content: fmt.Sprintf("The weather in %s is sunny, 25°C", city),
				}, nil
			},
		},
	}

	a := agent.NewAgent(agent.AgentOptions{
		Provider:      registry,
		Model:         llm.Model{ID: modelID, Provider: providerName},
		ThinkingLevel: agent.ThinkingMedium,
		SystemPrompt:  "You are a helpful assistant. Use tools when needed.",
		Tools:         tools,
		Params: map[string]any{
			"max_tokens":  4096,
			"temperature": 1.0,
		},
	})

	// Subscribe to events
	assistantStarted := false
	a.Subscribe(func(e agent.AgentEvent) {
		switch e.Type {
		case agent.EventTurnStart:
			assistantStarted = false

		case agent.EventMessageStart:
			if e.Message != nil && e.Message.Role == "user" {
				fmt.Printf("\033[1muser:\033[0m %s\n", e.Message.Content)
			}

		case agent.EventMessageUpdate:
			if e.Message != nil && e.StreamEvent != nil {
				if !assistantStarted {
					fmt.Print("\033[1massistant:\033[0m ")
					assistantStarted = true
				}
				switch e.StreamEvent.Type {
				case llm.EventTextDelta:
					fmt.Print(e.StreamEvent.Content)
				case llm.EventThinkingDelta:
					fmt.Printf("\033[2m%s\033[0m", e.StreamEvent.Content)
				}
			}

		case agent.EventMessageEnd:
			if e.Message != nil && e.Message.Role == "assistant" {
				fmt.Println()
				info := fmt.Sprintf("\033[90m  model=%s, stop=%s", e.Message.ModelUsed, e.Message.StopReason)
				if e.Message.Usage != nil {
					u := e.Message.Usage
					info += fmt.Sprintf(", tokens(in=%d, out=%d, cache_read=%d, cache_write=%d, thinking=%d)",
						u.InputTokens, u.OutputTokens, u.CacheReadTokens, u.CacheWriteTokens, u.ThinkingTokens)
				}
				if e.Message.Thinking != "" {
					info += fmt.Sprintf(", thinking_content=%d chars", len(e.Message.Thinking))
				}
				info += "\033[0m"
				fmt.Println(info)
				if e.Message.ErrorMessage != "" {
					fmt.Fprintf(os.Stderr, "\033[31m  error: %s\033[0m\n", e.Message.ErrorMessage)
				}
				assistantStarted = false
			}

		case agent.EventToolExecutionStart:
			fmt.Printf("\033[33m  > %s\033[0m(%v)\n", e.ToolName, e.Args)

		case agent.EventToolExecutionUpdate:
			if e.PartialResult != nil {
				fmt.Printf("\033[33m    ... %s\033[0m\n", e.PartialResult.Content)
			}

		case agent.EventToolExecutionEnd:
			if e.IsError {
				fmt.Printf("\033[31m  < %s ERROR: %s\033[0m\n", e.ToolName, e.Result.Content)
			} else if e.Result != nil {
				content := e.Result.Content
				if len(content) > 200 {
					content = content[:200] + "..."
				}
				fmt.Printf("\033[32m  < %s: %s\033[0m\n", e.ToolName, content)
			}

		case agent.EventAgentEnd:
			fmt.Println()
		}
	})

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
	fmt.Println("\033[36mAgent ready. Type your message ('exit' to quit, '\"\"\"' for multi-line mode):\033[0m")
	fmt.Println("\033[36m  /model <provider> <model_id>  — switch model at runtime")
	fmt.Println("  /thinking <level>              — set thinking level (off/minimal/low/medium/high/xhigh)\033[0m")
	fmt.Printf("\033[90m  current: %s / %s\033[0m\n", providerName, modelID)
	for {
		fmt.Print("\n\033[1m> \033[0m")
		if !scanner.Scan() {
			break
		}
		firstLine := scanner.Text()
		if strings.TrimSpace(firstLine) == "" {
			continue
		}

		var input string
		if strings.TrimSpace(firstLine) == `"""` {
			// Multi-line mode: read until closing """
			fmt.Println("\033[90m  (multi-line mode, type '\"\"\"' on a new line to send)\033[0m")
			var lines []string
			for scanner.Scan() {
				line := scanner.Text()
				if strings.TrimSpace(line) == `"""` {
					break
				}
				lines = append(lines, line)
			}
			input = strings.Join(lines, "\n")
		} else {
			input = strings.TrimSpace(firstLine)
		}

		if input == "" {
			continue
		}
		if input == "exit" || input == "quit" {
			fmt.Println("Bye!")
			break
		}

		// /thinking <level> — runtime thinking level switching
		if strings.HasPrefix(input, "/thinking ") {
			parts := strings.Fields(input)
			if len(parts) != 2 {
				fmt.Println("\033[31musage: /thinking <off|minimal|low|medium|high|xhigh>\033[0m")
				continue
			}
			level := agent.ThinkingLevel(parts[1])
			a.SetThinkingLevel(level)
			fmt.Printf("\033[32mthinking level set to %s\033[0m\n", level)
			continue
		}

		// /model <provider> <model_id> — runtime model switching
		if strings.HasPrefix(input, "/model ") {
			parts := strings.Fields(input)
			if len(parts) != 3 {
				fmt.Println("\033[31musage: /model <provider> <model_id>\033[0m")
				continue
			}
			newModel := llm.Model{Provider: parts[1], ID: parts[2]}
			a.SetModel(newModel)
			fmt.Printf("\033[32mswitched to %s / %s\033[0m\n", newModel.Provider, newModel.ID)
			continue
		}

		if err := a.Prompt(context.Background(), input); err != nil {
			fmt.Fprintf(os.Stderr, "\033[31merror: %s\033[0m\n", err)
		}
	}
}
