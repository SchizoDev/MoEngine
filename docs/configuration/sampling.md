# Sampling, thinking, and native API capabilities

The native C++ server implements a smaller API surface than the removed Python server. Request fields are parsed by
`src/program/server/routes_openai.cpp`; unsupported fields are not silently treated as supported features.

## Completions sampling

`/v1/chat/completions` and `/v1/completions` accept:

| Field | Type, values | What it does |
| --- | --- | --- |
| `max_tokens` / `max_completion_tokens` | integer > 0 | Output token limit; the native default is 256. |
| `temperature` | number >= 0 | Sampling temperature; `0` selects greedy decoding. |
| `top_p` | (0, 1] | Nucleus sampling threshold. |
| `top_k` | integer >= 0 | Top-k sampling; `0` disables it. |
| `min_p` | [0, 1] | Minimum probability relative to the top token. |
| `seed` | integer | Seed for reproducible sampling. |
| `frequency_penalty`, `presence_penalty` | number in [-2, 2] | Frequency and presence penalties. |
| `repetition_penalty` | number > 0 | Repetition penalty; `1` disables it. |
| `penalty_last_n` | integer 0..4096 | Penalty window. |
| `stop` | string or list of strings | Stop strings. |
| `logit_bias` | object mapping token ids to [-100, 100] | Per-token logit bias. |
| `logprobs` | boolean or integer 0..20 | Request token logprobs and the number of alternatives. |
| `top_logprobs` | integer 0..20 | Alternatives; requires `logprobs` to be enabled. |
| `stream` | boolean | Stream SSE chunks. |
| `stream_options.include_usage` | boolean | Include usage in a streaming response. |
| `n` | integer | Only `1` is supported. |

Omitted sampling fields are left to the engine and checkpoint defaults. The native `ServeConfig` does not provide the old
server-side sampling-default options.

The Responses API is stateless and supports `input`/`instructions`, `max_output_tokens`, `temperature`, `top_p`, `stream`,
`tools`, `tool_choice`, and `reasoning.effort`. It rejects `previous_response_id`, `conversation`, `background`, and
`prompt`. It does not implement the old Responses logprobs or document schemas.

## Thinking and reasoning

Completions requests accept `reasoning_effort`, `enable_thinking`, and `reasoning_budget_tokens`. The native parser also
reads `chat_template_kwargs.enable_thinking`; other `chat_template_kwargs` are not a general template-variable interface.
Reasoning effort values depend on the model dialect. `reasoning_budget_tokens` is applied by the native server's
character-based reasoning cutoff (four characters per requested token), not by the old Python token-budget implementation.

`/v1/answer_now` exists, but its native response is only `{"status":"ok","signalled":N}`. The old request-id/session
answer-now API and its detailed response schema are not implemented.

## Guided decoding and tools

The completions API accepts one guided field per request:

- `response_format`: `text`, `json_object`, or `json_schema`;
- `guided_json`, `guided_grammar`, `guided_choice`, or `guided_regex`;
- `structured_outputs` with `json`, `regex`, `choice`, or `grammar` as aliases for the guided fields.

`tools` and `tool_choice` are supported, including `tool_choice: "none"`. Grammar enforcement depends on the engine's
grammar support; the native server enables `--grammar on` unless the engine arguments explicitly override it. The regex
converter supports literals, character classes, groups, alternation, and bounded repetition. Lookaround, backreferences,
inline flags, and POSIX classes are refused.

The old request fields `grammar`, `grammar_schema`, and the server option `--gbnf-grammar` are not native HTTP options.
The optional samplers `tfs`, `typical`, `top_a`, `xtc_*`, `dynatemp_*`, and `smoothing_*` are not implemented by the native
HTTP request parser. `mirostat`, `samplers_order`, `min_tokens`, `ignore_eos`, `parallel_tool_calls`, `return_progress`,
and request-level `priority` are also not supported. Use model config `priority` for router arbitration instead.

## Logprobs

On completions, `logprobs` and `top_logprobs` produce `choices[0].logprobs.content` entries with token, logprob, bytes,
and alternatives. The native server does not implement the old Responses logprobs schema or the additional reasoning and
tool-call logprob fields described by the removed Python server.

## `/props` capabilities

`GET /props` returns the native schema:

```json
{
  "model_alias": "model-id",
  "total_slots": 4,
  "default_generation_settings": {"n_ctx": 8192},
  "moengine": {
    "frontend": "cpp",
    "dialect": "chatml",
    "grammar": true,
    "responses_api": true,
    "control_routes": true,
    "multi_model_router": true
  }
}
```

There is no `capabilities` array, `chat_template_caps`, `documents` capability, or `video` capability in this schema.
Clients should inspect the fields above and the model's actual dialect rather than the removed Python capability list.

## Tokenizer and template routes

- `POST /tokenize` accepts `content` and optional `parse_special` (or `add_special`).
- `POST /detokenize` accepts an integer `tokens` array.
- `POST /apply-template` accepts `messages`, optional `tools`, `tool_choice`, `reasoning_effort`, and
  `enable_thinking`.

Runtime modifier fields `steering_profile`, `steering_alpha`, `lora_adapter`, and `lora_scale` are accepted on completions
when the corresponding model aliases or engine flags are configured.
