package eval

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"google.golang.org/genai"
)

// geminiJudge implements Judge with a Gemini model constrained to structured JSON output. It
// talks to the genai SDK directly rather than going through service.AgentBrain because a judge
// wants forced JSON + zero temperature, not the tool-calling conversational contract the agent uses.
type geminiJudge struct {
	client    *genai.Client
	modelName string
}

// NewGeminiJudge builds an LLM judge. An API key is required.
func NewGeminiJudge(ctx context.Context, apiKey, modelName string) (Judge, error) {
	if apiKey == "" {
		return nil, errors.New("eval: GEMINI_API_KEY is required for the LLM judge")
	}
	client, err := genai.NewClient(ctx, &genai.ClientConfig{
		APIKey:  apiKey,
		Backend: genai.BackendGeminiAPI,
	})
	if err != nil {
		return nil, fmt.Errorf("eval: judge client init: %w", err)
	}
	return &geminiJudge{client: client, modelName: modelName}, nil
}

// verdictSchema is the JSON contract every judge call is forced to produce. supported/total claim
// counts make the faithfulness score auditable (and let us recompute it instead of trusting the
// model's arithmetic); they are ignored for relevance.
var verdictSchema = &genai.Schema{
	Type: genai.TypeObject,
	Properties: map[string]*genai.Schema{
		"supported_claims": {Type: genai.TypeInteger, Description: "claims in the answer supported by the context"},
		"total_claims":     {Type: genai.TypeInteger, Description: "total distinct factual claims in the answer"},
		"score":            {Type: genai.TypeNumber, Description: "final score between 0 and 1"},
		"reasoning":        {Type: genai.TypeString, Description: "one or two sentences justifying the score"},
	},
	Required: []string{"score", "reasoning"},
}

type judgeResponse struct {
	SupportedClaims int     `json:"supported_claims"`
	TotalClaims     int     `json:"total_claims"`
	Score           float64 `json:"score"`
	Reasoning       string  `json:"reasoning"`
}

func (j *geminiJudge) Faithfulness(ctx context.Context, question, context, answer string) (Verdict, error) {
	prompt := fmt.Sprintf(`You are a strict RAG evaluator measuring FAITHFULNESS (groundedness).
Decompose the ANSWER into its distinct factual claims. A claim is "supported" only if it can be
directly inferred from the CONTEXT — general world knowledge does NOT count as support.

Return:
- total_claims: number of distinct factual claims in the answer
- supported_claims: how many are supported by the context
- score: supported_claims / total_claims (use 1.0 if the answer makes no factual claims)
- reasoning: which claims, if any, were unsupported

QUESTION:
%s

CONTEXT:
%s

ANSWER:
%s`, question, context, answer)

	res, err := j.generate(ctx, prompt)
	if err != nil {
		return Verdict{}, err
	}
	// Prefer the auditable ratio when the model reported claim counts; fall back to its score.
	score := res.Score
	if res.TotalClaims > 0 {
		score = float64(res.SupportedClaims) / float64(res.TotalClaims)
	}
	return Verdict{Score: clamp01(score), Reasoning: res.Reasoning}, nil
}

func (j *geminiJudge) AnswerRelevance(ctx context.Context, question, answer string) (Verdict, error) {
	prompt := fmt.Sprintf(`You are a strict RAG evaluator measuring ANSWER RELEVANCE.
Score how directly and completely the ANSWER addresses the QUESTION, ignoring whether it is factually
correct. Penalize evasive, padded, or off-topic answers.

Return:
- score: a number between 0 (irrelevant / non-answer) and 1 (fully on-point)
- reasoning: one sentence justifying the score

QUESTION:
%s

ANSWER:
%s`, question, answer)

	res, err := j.generate(ctx, prompt)
	if err != nil {
		return Verdict{}, err
	}
	return Verdict{Score: clamp01(res.Score), Reasoning: res.Reasoning}, nil
}

func (j *geminiJudge) generate(ctx context.Context, prompt string) (judgeResponse, error) {
	var zeroTemp float32 // deterministic judging
	cfg := &genai.GenerateContentConfig{
		Temperature:      &zeroTemp,
		ResponseMIMEType: "application/json",
		ResponseSchema:   verdictSchema,
	}
	contents := []*genai.Content{genai.NewContentFromText(prompt, genai.RoleUser)}

	resp, err := j.client.Models.GenerateContent(ctx, j.modelName, contents, cfg)
	if err != nil {
		return judgeResponse{}, fmt.Errorf("eval: judge inference: %w", err)
	}
	if len(resp.Candidates) == 0 || resp.Candidates[0].Content == nil {
		return judgeResponse{}, errors.New("eval: judge returned no candidates")
	}

	var sb strings.Builder
	for _, part := range resp.Candidates[0].Content.Parts {
		if part != nil && part.Text != "" && !part.Thought {
			sb.WriteString(part.Text)
		}
	}
	return parseJudgeJSON(sb.String())
}

// parseJudgeJSON decodes a judge response. With ResponseMIMEType=application/json the model
// returns bare JSON, but we defensively strip ```json fences in case a model ignores the hint.
func parseJudgeJSON(s string) (judgeResponse, error) {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "```json")
	s = strings.TrimPrefix(s, "```")
	s = strings.TrimSuffix(s, "```")
	s = strings.TrimSpace(s)
	if s == "" {
		return judgeResponse{}, errors.New("eval: empty judge response")
	}
	var res judgeResponse
	if err := json.Unmarshal([]byte(s), &res); err != nil {
		return judgeResponse{}, fmt.Errorf("eval: decoding judge JSON %q: %w", s, err)
	}
	return res, nil
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}
