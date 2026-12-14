# Turning thinking off on Kaggle Benchmarks: Haiku 5.5, Gemma 4 31B, GPT-OSS 120B

Tested 2026-12-14 in a Kaggle Benchmark Task notebook (`mostafab/new-benchmark-task-edd0e`, kaggle-benchmarks 0.6.3).

## How the setting reaches the model

- Layer 1 calls `llm.prompt(prompt, reasoning=...)`; batched calls use the same options. The value comes from
  `KAGGLE_REASONING_EFFORT_BY_MODEL` in the task file.
- The library accepts only `"none"`, `"low"`, `"medium"` and `"high"`. All three models run through the same
  OpenAI-compatible proxy client. The library sends the value as `reasoning_effort`; leaving it out (`"default"`
  in our config) sends nothing.
- For Gemma, any value other than `"none"` also makes the library ask for the thinking text (`include_thoughts`). That is
  why Gemma is the only model with thinking text below.
- `temperature` is always sent as `null`: the library drops it for proxy models.

## Method

- **Main test:** one AIME-style question, asked once per model and setting. The question: ordered pairs (a, b) with
  a + b = 1000 and no zero digit; the answer is 738.
- **Repeat check:** the "off" settings, run again on a GSM8K question (answer 72) and a short number-theory question
  (2^100 mod 7 = 2).
- **What was recorded:**
  - the API's `usage` (output tokens and `reasoning_tokens`);
  - the thinking text, when the proxy returns it;
  - the time and the boxed answer.

## Results on the AIME-style question

| Model | Setting | Time (s) | Output tokens | Thinking tokens | Answer |
|---|---|---:|---:|---:|---|
| claude-haiku-5-5 | default (nothing sent) | 16.2 | 3,371 | 2,521 | 738 |
| claude-haiku-5-5 | **none** | 6.7 | 1,350 | **0** | no box |
| claude-haiku-5-5 | low | 3.2 | 643 | 0 | 576 |
| claude-haiku-5-5 | medium | 16.5 | 3,650 | 2,752 | 738 |
| claude-haiku-5-5 | high | 14.2 | 3,169 | 2,437 | 738 |
| gemma-4-31b | default (nothing sent) | 217.3 | 7,823 | 6,857 | 738 |
| gemma-4-31b | **none** | 26.2 | 925 | **0** | 576 |
| gemma-4-31b | low | 200.4 | 7,322 | 6,177 | 738 |
| gemma-4-31b | medium | 207.7 | 7,553 | 6,615 | 738 |
| gemma-4-31b | high | 286.7 | 10,402 | 9,169 | 738 |
| gpt-oss-120b | default (nothing sent) | 29.1 | 7,207 | not reported | 738 |
| gpt-oss-120b | none | 18.6 | 4,398 | not reported | 738 |
| gpt-oss-120b | **low** | 7.2 | 1,878 | not reported | 657 |
| gpt-oss-120b | medium | 22.7 | 5,864 | not reported | 738 |
| gpt-oss-120b | high | 63.4 | 16,442 | not reported | 738 |

### Repeat check with the off settings

| Model, setting | GSM8K: time, output tokens, answer | 2^100 mod 7: time, output tokens, answer |
|---|---|---|
| Haiku, none | 0.8 s, 69, 72 | 1.0 s, 105, 2 |
| Gemma, none | 6.0 s, 194, 72 | 12.2 s, 418, 2 |
| GPT-OSS, none | 0.8 s, 143, 72 | 1.7 s, 364, 2 |
| GPT-OSS, low | 0.7 s, 128, 72 | 1.1 s, 217, 2 |
| GPT-6 Luna, none | 1.2 s, 53, 72 | 1.0 s, 75, 2 |

All showed 0 thinking tokens and gave correct answers.

## Verdict per model

- **Claude Haiku 5.5: thinking turns OFF with `reasoning="none"`.**
  - The proxy reports `reasoning_tokens` for Haiku. It is 0 with `none` and about 2,500 with the default.
  - The proxy never returns Haiku's thinking text.
  - Passing Anthropic's own `thinking: {"type": "disabled"}` through `extra_api_params` fails in the library (TypeError). `reasoning="none"` is the working way.
- **Gemma 4 31B: thinking turns OFF with `reasoning="none"`.**
  - Every other setting thinks heavily, and `low` saves almost nothing (about 6,200 tokens, 200 s per call).
  - The old notebooks' `"default"` entry for Gemma meant about 6,900 thinking tokens and 3.5 minutes per hard question.
- **GPT-OSS 120B: thinking CANNOT be turned off. Use `reasoning="low"`, its lowest level.**
  - GPT-OSS is served by SGLang, which accepts only none/low/medium/high (`minimal` gives HTTP 400).
  - `none` is accepted without an error, but it does not turn reasoning off. On every question it produced more tokens than `low`: 4,398 vs 1,878, 364 vs 217 and 143 vs 128.
  - The proxy does not report GPT-OSS's thinking separately (`reasoning_tokens` is 0) and returns no thinking text. You can still see the thinking in the counts: with `low`, the AIME answer was 17 characters long but used 1,878 output tokens.
  - This matches the providers' documentation: gpt-oss has no "off" level.
- **GPT-6 Luna (evaluator):** `none` gives 0 thinking tokens. It is already set that way.

## Settings now in the notebooks

```python
"KAGGLE_REASONING_EFFORT": "none",
"KAGGLE_REASONING_EFFORT_BY_MODEL": {
    "openai/gpt-6-luna": "none",
    "anthropic/claude-haiku-5-5": "none",
    "google/gemma-4-31b": "none",
    "openai/gpt-oss-120b": "low",   # cannot be turned off; "low" is its lowest level
},
```

## Sources

- Anthropic, What's new in Claude Haiku 5.5:
  https://platform.claude.com/docs/en/models/haiku-5-5/whats-new-haiku-5-5. Adaptive thinking is the default; thinking can be disabled; effort levels are low to max.
- Google, Thinking mode in Gemma: https://ai.google.dev/gemma/docs/capabilities/thinking. Thinking is a chat-template switch.
- OpenAI, gpt-oss-120b: https://developers.openai.com/api/docs/models/gpt-oss-120b. Reasoning effort is low/medium/high.
- Together AI: https://docs.together.ai/docs/gpt-oss. gpt-oss reasoning cannot be fully disabled.
