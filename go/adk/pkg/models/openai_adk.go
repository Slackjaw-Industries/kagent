// Package models: OpenAI model implementing Google ADK model.LLM using genai types only.
package models

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"iter"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/packages/respjson"
	"github.com/openai/openai-go/v3/shared"
	"github.com/openai/openai-go/v3/shared/constant"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// OpenAI API role and finish-reason values (for clarity and to avoid typos).
const (
	openAIRoleSystem          = "system"
	openAIRoleAssistant       = "assistant"
	openAIRoleModel           = "model"
	openAIFinishLength        = "length"
	openAIFinishContentFilter = "content_filter"
	openAIToolTypeFunction    = "function"
	openAIExtraContentKey     = "extra_content"
)

// openAIFinishReasonToGenai maps OpenAI finish_reason to genai.FinishReason.
func openAIFinishReasonToGenai(reason string) genai.FinishReason {
	switch reason {
	case openAIFinishLength:
		return genai.FinishReasonMaxTokens
	case openAIFinishContentFilter:
		return genai.FinishReasonSafety
	default:
		return genai.FinishReasonStop // includes "stop", "tool_calls", and empty
	}
}

type openAIThoughtSignatureExtra struct {
	Google struct {
		ThoughtSignature string `json:"thought_signature"`
	} `json:"google"`
}

func extractThoughtSignatureFromRaw(raw string) []byte {
	if raw == "" {
		return nil
	}

	var extra openAIThoughtSignatureExtra
	if err := json.Unmarshal([]byte(raw), &extra); err != nil {
		return nil
	}
	if extra.Google.ThoughtSignature == "" {
		return nil
	}

	decoded, err := base64.StdEncoding.DecodeString(extra.Google.ThoughtSignature)
	if err != nil {
		return nil
	}
	return decoded
}

func extractThoughtSignatureFromExtraFields(extraFields map[string]respjson.Field) []byte {
	if len(extraFields) == 0 {
		return nil
	}
	field, ok := extraFields[openAIExtraContentKey]
	if !ok {
		return nil
	}
	return extractThoughtSignatureFromRaw(field.Raw())
}

func openAIExtraContentForThoughtSignature(thoughtSignature []byte) map[string]any {
	if len(thoughtSignature) == 0 {
		return nil
	}

	return map[string]any{
		"google": map[string]any{
			"thought_signature": base64.StdEncoding.EncodeToString(thoughtSignature),
		},
	}
}

func thoughtSignaturesByToolCallID(contents []*genai.Content) map[string][]byte {
	thoughtSignatures := make(map[string][]byte)
	for _, content := range contents {
		if content == nil || content.Parts == nil {
			continue
		}
		for _, part := range content.Parts {
			if part == nil || part.FunctionCall == nil || len(part.ThoughtSignature) == 0 {
				continue
			}
			thoughtSignatures[part.FunctionCall.ID] = part.ThoughtSignature
		}
	}
	return thoughtSignatures
}

// functionCallArgs decodes tool call arguments. Blank arguments mean none,
// unless the response was cut off at the token limit.
func functionCallArgs(name, id, arguments, finishReason string) (map[string]any, error) {
	var args map[string]any
	if strings.TrimSpace(arguments) == "" {
		if finishReason == openAIFinishLength {
			return nil, fmt.Errorf("tool call %q (id %q) was cut off before its arguments", name, id)
		}
		return args, nil
	}
	if err := json.Unmarshal([]byte(arguments), &args); err != nil {
		return nil, fmt.Errorf("failed to decode arguments of tool call %q (id %q): %w", name, id, err)
	}
	return args, nil
}

// rejectMalformedFunctionCalls fails the turn and drops all of its tool calls,
// not only the malformed ones.
func rejectMalformedFunctionCalls(resp *model.LLMResponse, errs []error, finishReason string) {
	resp.Content.Parts = slices.DeleteFunc(resp.Content.Parts, func(p *genai.Part) bool { return p.FunctionCall != nil })
	msgs := make([]string, len(errs))
	for i, err := range errs {
		msgs[i] = err.Error()
	}
	resp.ErrorCode = string(genai.FinishReasonMalformedFunctionCall)
	resp.ErrorMessage = strings.Join(msgs, "; ")
	if finishReason != "" {
		resp.ErrorMessage += fmt.Sprintf(" (finish reason %q)", finishReason)
	}
}

func newFunctionCallPart(name string, args map[string]any, id string, thoughtSignature []byte) *genai.Part {
	part := genai.NewPartFromFunctionCall(name, args)
	if part.FunctionCall != nil {
		part.FunctionCall.ID = id
	}
	if len(thoughtSignature) > 0 {
		part.ThoughtSignature = thoughtSignature
	}
	return part
}

// Name implements model.LLM.
func (m *OpenAIModel) Name() string {
	return m.Config.Model
}

func (m *OpenAIModel) Capabilities() model.Capabilities {
	return capabilitiesFor(m.Name())
}

func (m *OpenAIModel) apiFormat() string {
	if m.Config != nil && m.Config.APIFormat != "" {
		return m.Config.APIFormat
	}
	return OpenAIAPIFormatChatCompletions
}

// GenerateContent implements model.LLM. Uses only ADK/genai types.
func (m *OpenAIModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		modelName := req.Model
		if modelName == "" {
			modelName = m.Config.Model
		}
		if m.IsAzure && m.Config.Model != "" {
			modelName = m.Config.Model
		}

		switch m.apiFormat() {
		case OpenAIAPIFormatResponses:
			generateContentResponses(ctx, m, req, modelName, stream, yield)
		default:
			generateContentChatCompletions(ctx, m, req, modelName, stream, yield)
		}
	}
}

func generateContentChatCompletions(
	ctx context.Context,
	m *OpenAIModel,
	req *model.LLMRequest,
	modelName string,
	stream bool,
	yield func(*model.LLMResponse, error) bool,
) {
	messages, systemInstruction := genaiContentsToOpenAIMessages(req.Contents, req.Config)
	params := openai.ChatCompletionNewParams{
		Model:    shared.ChatModel(modelName),
		Messages: messages,
	}
	if systemInstruction != "" {
		params.Messages = append([]openai.ChatCompletionMessageParamUnion{
			openai.SystemMessage(systemInstruction),
		}, params.Messages...)
	}
	applyOpenAIConfig(&params, m.Config)
	if schema, err := structuredOutputSchema(req.Config); err != nil {
		yield(nil, err)
		return
	} else if schema != nil {
		jsonSchema := shared.ResponseFormatJSONSchemaJSONSchemaParam{Name: structuredOutputName, Schema: schema}
		if m.Config.StrictOutputSchema != nil {
			jsonSchema.Strict = param.NewOpt(*m.Config.StrictOutputSchema)
		}
		params.ResponseFormat = openai.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONSchema: &shared.ResponseFormatJSONSchemaParam{JSONSchema: jsonSchema},
		}
	}

	if req.Config != nil && len(req.Config.Tools) > 0 {
		params.Tools = genaiToolsToOpenAITools(req.Config.Tools)
		params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{
			OfAuto: openai.String("auto"),
		}
	}

	if stream {
		runStreaming(ctx, m, params, yield)
	} else {
		runNonStreaming(ctx, m, params, yield)
	}
}

func applyOpenAIConfig(params *openai.ChatCompletionNewParams, cfg *OpenAIConfig) {
	if cfg == nil {
		return
	}
	if cfg.Temperature != nil {
		params.Temperature = openai.Float(*cfg.Temperature)
	}
	// max_tokens and max_completion_tokens are mutually exclusive on the OpenAI
	// API: reasoning models (GPT-5 / o-series) reject max_tokens, while some
	// OpenAI-compatible endpoints only accept max_tokens. Never send both;
	// max_completion_tokens (the modern, superset parameter) takes precedence
	// when both are configured.
	if cfg.MaxCompletionTokens != nil {
		params.MaxCompletionTokens = openai.Int(*cfg.MaxCompletionTokens)
	} else if cfg.MaxTokens != nil {
		params.MaxTokens = openai.Int(*cfg.MaxTokens)
	}
	if cfg.TopP != nil {
		params.TopP = openai.Float(*cfg.TopP)
	}
	if cfg.FrequencyPenalty != nil {
		params.FrequencyPenalty = openai.Float(*cfg.FrequencyPenalty)
	}
	if cfg.PresencePenalty != nil {
		params.PresencePenalty = openai.Float(*cfg.PresencePenalty)
	}
	if cfg.Seed != nil {
		params.Seed = openai.Int(*cfg.Seed)
	}
	if cfg.N != nil {
		params.N = openai.Int(*cfg.N)
	}
	if cfg.ReasoningEffort != nil {
		params.ReasoningEffort = shared.ReasoningEffort(*cfg.ReasoningEffort)
	}
}

func genaiContentsToOpenAIMessages(contents []*genai.Content, config *genai.GenerateContentConfig) ([]openai.ChatCompletionMessageParamUnion, string) {
	systemInstruction := mergeSystemInstructionFromConfig("", config)

	functionResponses := make(map[string]*genai.FunctionResponse)
	thoughtSignatures := thoughtSignaturesByToolCallID(contents)
	for _, c := range contents {
		if c == nil || c.Parts == nil {
			continue
		}
		for _, p := range c.Parts {
			if p != nil && p.FunctionResponse != nil {
				functionResponses[p.FunctionResponse.ID] = p.FunctionResponse
			}
		}
	}

	var messages []openai.ChatCompletionMessageParamUnion
	for _, content := range contents {
		if content == nil || strings.TrimSpace(content.Role) == openAIRoleSystem {
			continue
		}
		role := strings.TrimSpace(content.Role)
		var textParts []string
		var functionCalls []*genai.FunctionCall
		var imageParts []openai.ChatCompletionContentPartImageImageURLParam

		for _, part := range content.Parts {
			if part == nil {
				continue
			}
			if part.Text != "" {
				textParts = append(textParts, part.Text)
			} else if part.FunctionCall != nil {
				functionCalls = append(functionCalls, part.FunctionCall)
			} else if part.InlineData != nil && strings.HasPrefix(part.InlineData.MIMEType, "image/") {
				imageParts = append(imageParts, openai.ChatCompletionContentPartImageImageURLParam{
					URL: dataURL(part.InlineData.MIMEType, part.InlineData.Data),
				})
			}
		}

		if len(functionCalls) > 0 && (role == openAIRoleModel || role == openAIRoleAssistant) {
			toolCalls := make([]openai.ChatCompletionMessageToolCallUnionParam, 0, len(functionCalls))
			var toolResponseMessages []openai.ChatCompletionMessageParamUnion
			for _, fc := range functionCalls {
				argsJSON, _ := json.Marshal(nonNilFunctionCallArgs(fc.Args))
				toolCall := openai.ChatCompletionMessageFunctionToolCallParam{
					ID:   fc.ID,
					Type: constant.Function(openAIToolTypeFunction),
					Function: openai.ChatCompletionMessageFunctionToolCallFunctionParam{
						Name:      fc.Name,
						Arguments: string(argsJSON),
					},
				}
				if extraContent := openAIExtraContentForThoughtSignature(thoughtSignatures[fc.ID]); extraContent != nil {
					toolCall.SetExtraFields(map[string]any{openAIExtraContentKey: extraContent})
				}
				toolCalls = append(toolCalls, openai.ChatCompletionMessageToolCallUnionParam{
					OfFunction: &toolCall,
				})
				contentStr := "No response available for this function call."
				if fr := functionResponses[fc.ID]; fr != nil {
					contentStr = extractFunctionResponseContent(fr.Response)
				}
				toolMessage := openai.ChatCompletionToolMessageParam{
					Content: openai.ChatCompletionToolMessageParamContentUnion{
						OfString: param.NewOpt(contentStr),
					},
					ToolCallID: fc.ID,
					Role:       constant.Tool("tool"),
				}
				if extraContent := openAIExtraContentForThoughtSignature(thoughtSignatures[fc.ID]); extraContent != nil {
					toolMessage.SetExtraFields(map[string]any{openAIExtraContentKey: extraContent})
				}
				toolResponseMessages = append(toolResponseMessages, openai.ChatCompletionMessageParamUnion{OfTool: &toolMessage})
			}
			textContent := strings.Join(textParts, "\n")
			asst := openai.ChatCompletionAssistantMessageParam{
				Role:      constant.Assistant("assistant"),
				ToolCalls: toolCalls,
			}
			if len(textParts) > 0 {
				asst.Content.OfString = param.NewOpt(textContent)
			}
			messages = append(messages, openai.ChatCompletionMessageParamUnion{OfAssistant: &asst})
			messages = append(messages, toolResponseMessages...)
		} else {
			if len(imageParts) > 0 {
				parts := make([]openai.ChatCompletionContentPartUnionParam, 0, len(textParts)+len(imageParts))
				for _, t := range textParts {
					parts = append(parts, openai.TextContentPart(t))
				}
				for _, img := range imageParts {
					parts = append(parts, openai.ImageContentPart(img))
				}
				messages = append(messages, openai.UserMessage(parts))
			} else if len(textParts) > 0 {
				messages = append(messages, openai.UserMessage(strings.Join(textParts, "\n")))
			}
		}
	}
	return messages, systemInstruction
}

func genaiToolsToOpenAITools(tools []*genai.Tool) []openai.ChatCompletionToolUnionParam {
	var out []openai.ChatCompletionToolUnionParam
	for _, t := range tools {
		if t == nil || t.FunctionDeclarations == nil {
			continue
		}
		for _, fd := range t.FunctionDeclarations {
			if fd == nil {
				continue
			}
			paramsMap := make(shared.FunctionParameters)
			if fd.ParametersJsonSchema != nil {
				if m := parametersJsonSchemaToMap(fd.ParametersJsonSchema); m != nil {
					maps.Copy(paramsMap, m)
				}
			} else if fd.Parameters != nil {
				if m := genaiSchemaToMap(fd.Parameters); m != nil {
					maps.Copy(paramsMap, m)
				}
			}
			// OpenAI requires object schemas to have a "properties" field.
			if _, ok := paramsMap["type"]; !ok {
				paramsMap["type"] = "object"
			}
			if paramsMap["type"] == "object" {
				if _, ok := paramsMap["properties"]; !ok {
					paramsMap["properties"] = map[string]any{}
				}
			}
			def := shared.FunctionDefinitionParam{
				Name:        fd.Name,
				Parameters:  paramsMap,
				Description: openai.String(fd.Description),
			}
			out = append(out, openai.ChatCompletionFunctionTool(def))
		}
	}
	return out
}

// emptyReplyDelays is the backoff before each re-ask of a model that answered
// with no parts. A provider can answer 200 with nothing to read, which ADK would
// otherwise take as the final turn and settle the task with no result.
var emptyReplyDelays = []time.Duration{time.Second, 2 * time.Second, 4 * time.Second}

// emptyReplyRetryBudget is the most the re-asks may take once the model has
// answered empty. The first attempt keeps the caller's own deadline, because a
// real request may take many minutes; only the re-asks are held to a budget.
const emptyReplyRetryBudget = 60 * time.Second

const emptyReplyErrorCode = "EMPTY_RESPONSE"

func runStreaming(ctx context.Context, m *OpenAIModel, params openai.ChatCompletionNewParams, yield func(*model.LLMResponse, error) bool) {
	runWithEmptyReplyRetry(ctx, m, yield, func(ctx context.Context) (*model.LLMResponse, bool) {
		return runStreamingOnce(ctx, m, params, yield)
	})
}

func runStreamingOnce(ctx context.Context, m *OpenAIModel, params openai.ChatCompletionNewParams, yield func(*model.LLMResponse, error) bool) (*model.LLMResponse, bool) {
	params.StreamOptions = openai.ChatCompletionStreamOptionsParam{
		IncludeUsage: param.NewOpt(true),
	}
	stream := m.Client.Chat.Completions.NewStreaming(ctx, params, openAIPassthroughOpts(ctx, m)...)
	defer stream.Close()

	var aggregatedText strings.Builder
	toolCallsAcc := make(map[int64]map[string]any)
	var finishReason string
	var streamUsage openai.CompletionUsage

	for stream.Next() {
		chunk := stream.Current()
		if chunk.Usage.PromptTokens > 0 || chunk.Usage.CompletionTokens > 0 {
			streamUsage = chunk.Usage
		}
		if len(chunk.Choices) == 0 {
			continue
		}
		choice := chunk.Choices[0]
		delta := choice.Delta
		if delta.Content != "" {
			aggregatedText.WriteString(delta.Content)
			if !yield(&model.LLMResponse{
				Partial:      true,
				TurnComplete: choice.FinishReason != "",
				Content:      &genai.Content{Role: string(genai.RoleModel), Parts: []*genai.Part{{Text: delta.Content}}},
			}, nil) {
				return nil, false
			}
		}
		for _, tc := range delta.ToolCalls {
			idx := tc.Index
			if toolCallsAcc[idx] == nil {
				toolCallsAcc[idx] = map[string]any{"id": "", "name": "", "arguments": "", "thought_signature": []byte(nil)}
			}
			if tc.ID != "" {
				toolCallsAcc[idx]["id"] = tc.ID
			}
			if tc.Function.Name != "" {
				toolCallsAcc[idx]["name"] = tc.Function.Name
			}
			if tc.Function.Arguments != "" {
				prev, _ := toolCallsAcc[idx]["arguments"].(string)
				toolCallsAcc[idx]["arguments"] = prev + tc.Function.Arguments
			}
			if thoughtSignature := extractThoughtSignatureFromExtraFields(tc.JSON.ExtraFields); len(thoughtSignature) > 0 {
				toolCallsAcc[idx]["thought_signature"] = thoughtSignature
			}
		}
		if choice.FinishReason != "" {
			finishReason = choice.FinishReason
		}
	}

	if err := stream.Err(); err != nil {
		if ctx.Err() == context.Canceled {
			return nil, false
		}
		_ = yield(&model.LLMResponse{ErrorCode: "STREAM_ERROR", ErrorMessage: err.Error()}, nil)
		return nil, false
	}

	// Final response: build parts in index order
	nToolCalls := len(toolCallsAcc)
	indices := make([]int64, 0, nToolCalls)
	for k := range toolCallsAcc {
		indices = append(indices, k)
	}
	slices.Sort(indices)
	finalParts := make([]*genai.Part, 0, 1+nToolCalls)
	text := aggregatedText.String()
	if text != "" {
		finalParts = append(finalParts, &genai.Part{Text: text})
	}
	var callErrs []error
	for _, idx := range indices {
		tc := toolCallsAcc[idx]
		argsStr, _ := tc["arguments"].(string)
		name, _ := tc["name"].(string)
		id, _ := tc["id"].(string)
		if name != "" || id != "" {
			args, err := functionCallArgs(name, id, argsStr, finishReason)
			if err != nil {
				callErrs = append(callErrs, err)
				continue
			}
			thoughtSignature, _ := tc["thought_signature"].([]byte)
			p := newFunctionCallPart(name, args, id, thoughtSignature)
			finalParts = append(finalParts, p)
		}
	}

	usage := chatUsageToGenai(streamUsage)
	resp := &model.LLMResponse{
		Partial:       false,
		TurnComplete:  true,
		FinishReason:  openAIFinishReasonToGenai(finishReason),
		UsageMetadata: usage,
		Content:       &genai.Content{Role: string(genai.RoleModel), Parts: finalParts},
	}
	if len(callErrs) > 0 {
		rejectMalformedFunctionCalls(resp, callErrs, finishReason)
	}
	return resp, true
}

func runNonStreaming(ctx context.Context, m *OpenAIModel, params openai.ChatCompletionNewParams, yield func(*model.LLMResponse, error) bool) {
	runWithEmptyReplyRetry(ctx, m, yield, func(ctx context.Context) (*model.LLMResponse, bool) {
		return runNonStreamingOnce(ctx, m, params, yield)
	})
}

func runNonStreamingOnce(ctx context.Context, m *OpenAIModel, params openai.ChatCompletionNewParams, yield func(*model.LLMResponse, error) bool) (*model.LLMResponse, bool) {
	completion, err := m.Client.Chat.Completions.New(ctx, params, openAIPassthroughOpts(ctx, m)...)
	if err != nil {
		yield(nil, fmt.Errorf("OpenAI chat completion request failed: %w", err))
		return nil, false
	}
	if len(completion.Choices) == 0 {
		yield(&model.LLMResponse{ErrorCode: "API_ERROR", ErrorMessage: "No choices in response"}, nil)
		return nil, false
	}
	return chatCompletionToLLMResponse(completion), true
}

// emptyReplyBackoff is the backoff before each re-ask, read per model so a
// test sets it on its own instance instead of mutating package state.
func (m *OpenAIModel) emptyReplyBackoff() []time.Duration {
	if m.retryDelays != nil {
		return m.retryDelays
	}
	return emptyReplyDelays
}

// retryTimeout is the per-request timeout the HTTP client applies, and the
// most the re-asks may draw. A zero or negative configured timeout means no
// timeout to the HTTP client, so it falls back here instead of expiring the
// retry budget at once.
func (m *OpenAIModel) retryTimeout() time.Duration {
	if m.Config.Timeout != nil && *m.Config.Timeout > 0 {
		return *m.Config.Timeout
	}
	return defaultTimeout
}

// retryBudget bounds the re-asks that follow the first empty reply.
func (m *OpenAIModel) retryBudget() time.Duration {
	return min(m.retryTimeout(), emptyReplyRetryBudget)
}

// runWithEmptyReplyRetry re-asks the model until it answers with something a
// caller can act on, then hands that turn over. ask reports whether the
// invocation continues; a model that keeps answering empty is reported as
// emptyReplyFailure, so the task fails instead of completing with no result.
func runWithEmptyReplyRetry(
	ctx context.Context,
	m *OpenAIModel,
	yield func(*model.LLMResponse, error) bool,
	ask func(context.Context) (*model.LLMResponse, bool),
) {
	delays := m.emptyReplyBackoff()
	// The first attempt runs under the caller's own deadline, because a real
	// request may take many minutes.
	resp, complete := ask(ctx)
	if !complete {
		return
	}
	if !isEmptyReply(resp) || hasReportedError(resp) {
		_ = yield(resp, nil)
		return
	}
	usage := addUsage(nil, resp.UsageMetadata)
	// The re-asks are cheap to bound once the first attempt has come back
	// empty, so their budget cannot cut a real request short.
	retryCtx, cancel := context.WithTimeout(ctx, m.retryBudget())
	defer cancel()
	for attempt := 0; ; attempt++ {
		if attempt >= len(delays) || emptyReplyIsDeterministic(resp) {
			_ = yield(emptyReplyFailure(resp, len(delays), usage), nil)
			return
		}
		if !sleepForRetry(retryCtx, delays[attempt]) {
			reportContextError(retryCtx, yield)
			return
		}
		resp, complete = ask(retryCtx)
		if !complete {
			return
		}
		if !isEmptyReply(resp) || hasReportedError(resp) {
			resp.UsageMetadata = addUsage(usage, resp.UsageMetadata)
			_ = yield(resp, nil)
			return
		}
		usage = addUsage(usage, resp.UsageMetadata)
	}
}

// addUsage returns the running total of every attempt's usage, so a failed turn
// reports what was billed rather than only the last attempt.
func addUsage(total, attempt *genai.GenerateContentResponseUsageMetadata) *genai.GenerateContentResponseUsageMetadata {
	if attempt == nil {
		return total
	}
	if total == nil {
		total = &genai.GenerateContentResponseUsageMetadata{}
	}
	total.PromptTokenCount += attempt.PromptTokenCount
	total.CandidatesTokenCount += attempt.CandidatesTokenCount
	total.ThoughtsTokenCount += attempt.ThoughtsTokenCount
	total.CachedContentTokenCount += attempt.CachedContentTokenCount
	total.TotalTokenCount += attempt.TotalTokenCount
	return total
}

// hasReportedError reports whether the model layer already failed the turn with
// a named error (for example MALFORMED_FUNCTION_CALL). Such a reply is handed
// to the caller as it is and never re-asked as if it were empty.
func hasReportedError(resp *model.LLMResponse) bool {
	return resp != nil && resp.ErrorCode != ""
}

// isEmptyReply reports whether resp carries nothing a caller can act on: no
// text and no function call. A thought part would count through its Text, and
// this client never marks one, so text and function calls are the whole reply.
func isEmptyReply(resp *model.LLMResponse) bool {
	if resp == nil || resp.Content == nil {
		return true
	}
	for _, p := range resp.Content.Parts {
		if p == nil {
			continue
		}
		if p.Text != "" || p.FunctionCall != nil {
			return false
		}
	}
	return true
}

// emptyReplyIsDeterministic reports whether re-asking cannot change the
// answer: a completion cut short by the token limit or a content filter
// repeats as-is, and one that spent its output on tokens the client cannot read
// has nothing more to say either, so it is reported rather than spending
// another billed call.
func emptyReplyIsDeterministic(resp *model.LLMResponse) bool {
	return emptyReplyDeterministicReason(resp) != ""
}

// emptyReplyDeterministicReason names why re-asking an empty reply cannot
// change it, or is empty when a re-ask may.
func emptyReplyDeterministicReason(resp *model.LLMResponse) string {
	if resp == nil {
		return ""
	}
	switch resp.FinishReason {
	case genai.FinishReasonMaxTokens, genai.FinishReasonSafety:
		return "finish reason " + string(resp.FinishReason)
	}
	if u := resp.UsageMetadata; u != nil && isEmptyReply(resp) &&
		u.ThoughtsTokenCount > 0 {
		return fmt.Sprintf("%d reasoning tokens with no content", u.ThoughtsTokenCount)
	}
	return ""
}

// emptyReplyFailure is the turn handed to ADK when a model keeps answering with
// nothing. Its ErrorCode makes adka2a settle the task failed, so a caller's
// retry applies instead of the task completing with no result. The last empty
// reply's finish reason and the summed usage of every attempt come along, so a
// truncation or a content filter stays visible and no billed call is dropped.
func emptyReplyFailure(last *model.LLMResponse, retries int, usage *genai.GenerateContentResponseUsageMetadata) *model.LLMResponse {
	finishReason := genai.FinishReasonOther
	message := fmt.Sprintf("model returned an empty completion after %d retries", retries)
	if last != nil {
		if last.FinishReason != "" {
			finishReason = last.FinishReason
		}
		if reason := emptyReplyDeterministicReason(last); reason != "" {
			message = "model returned an empty completion (" + reason + ")"
		}
	}
	return &model.LLMResponse{
		Partial:       false,
		TurnComplete:  true,
		FinishReason:  finishReason,
		UsageMetadata: usage,
		ErrorCode:     emptyReplyErrorCode,
		ErrorMessage:  message,
		Content:       &genai.Content{Role: string(genai.RoleModel)},
	}
}

// reportContextError ends a loop cut short by a context error. A cancelled
// invocation ends silently; anything else, a deadline included, is handed to
// the caller, because ending with no event settles the task completed with no
// result.
func reportContextError(ctx context.Context, yield func(*model.LLMResponse, error) bool) {
	if err := ctx.Err(); err != nil && err != context.Canceled {
		_ = yield(nil, err)
	}
}

// sleepForRetry waits d, or stops early when the invocation is cancelled.
func sleepForRetry(ctx context.Context, d time.Duration) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func chatCompletionToLLMResponse(completion *openai.ChatCompletion) *model.LLMResponse {
	choice := completion.Choices[0]
	msg := choice.Message
	nParts := 0
	if msg.Content != "" {
		nParts++
	}
	nParts += len(msg.ToolCalls)
	parts := make([]*genai.Part, 0, nParts)
	if msg.Content != "" {
		parts = append(parts, &genai.Part{Text: msg.Content})
	}
	var callErrs []error
	for _, tc := range msg.ToolCalls {
		if tc.Type == openAIToolTypeFunction && tc.Function.Name != "" {
			args, err := functionCallArgs(tc.Function.Name, tc.ID, tc.Function.Arguments, choice.FinishReason)
			if err != nil {
				callErrs = append(callErrs, err)
				continue
			}
			functionToolCall := tc.AsFunction()
			p := newFunctionCallPart(
				tc.Function.Name,
				args,
				tc.ID,
				extractThoughtSignatureFromExtraFields(functionToolCall.JSON.ExtraFields),
			)
			parts = append(parts, p)
		}
	}
	usage := chatUsageToGenai(completion.Usage)
	resp := &model.LLMResponse{
		Partial:       false,
		TurnComplete:  true,
		FinishReason:  openAIFinishReasonToGenai(choice.FinishReason),
		UsageMetadata: usage,
		Content:       &genai.Content{Role: string(genai.RoleModel), Parts: parts},
	}
	if len(callErrs) > 0 {
		rejectMalformedFunctionCalls(resp, callErrs, choice.FinishReason)
	}
	return resp
}

// dataURL is data as a base64 data: URL of the given media type.
func dataURL(mimeType string, data []byte) string {
	return fmt.Sprintf("data:%s;base64,%s", mimeType, base64.StdEncoding.EncodeToString(data))
}

// chatUsageToGenai follows the genai convention, where candidates exclude
// thoughts. OpenAI counts reasoning inside completion_tokens. Some endpoints,
// such as xAI, count it apart, and then total_tokens adds all three counts.
func chatUsageToGenai(u openai.CompletionUsage) *genai.GenerateContentResponseUsageMetadata {
	if u.PromptTokens == 0 && u.CompletionTokens == 0 {
		return nil
	}
	reasoning := u.CompletionTokensDetails.ReasoningTokens
	candidates := u.CompletionTokens
	if reasoning <= 0 || u.TotalTokens != u.PromptTokens+u.CompletionTokens+reasoning {
		reasoning = min(reasoning, u.CompletionTokens)
		candidates -= reasoning
	}
	return &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount:        int32(u.PromptTokens),
		CandidatesTokenCount:    int32(candidates),
		CachedContentTokenCount: int32(u.PromptTokensDetails.CachedTokens),
		ThoughtsTokenCount:      int32(reasoning),
		TotalTokenCount:         int32(u.TotalTokens),
	}
}
