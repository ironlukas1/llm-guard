# llm-guard

A single-file Python proxy that stops runaway reasoning and retries empty chat completions once before your client sees a `200 OK`.

## Three problems it handles

1. **Long prompts leave too little room for an answer.** The watchdog lowers its thinking cap as the prompt grows. Requests with tools get extra room on longer prompts. Explicit reasoning budgets or effort settings disable the adaptive cap.
2. **The model keeps reconsidering the same answer.** Repeated passages or a burst of restarts like “Wait” and “Actually” can abort generation even with an explicit budget. The proxy closes the upstream connection and makes one recovery attempt with up to 1,024 characters of the draft.
3. **The server returns success with only reasoning or whitespace.** For `POST /v1/chat/completions`, a `200` requires visible text or a named tool call in at least one choice. Two empty or aborted attempts yield `502` with error type `empty_response_recovery_failed`. Upstream HTTP errors pass through.

**Streaming trade-off**

The client waits for the first visible answer or named tool call. At that point the proxy releases the buffered SSE frames, including reasoning, then relays the rest unchecked. This keeps retries invisible and leaves repetitive code or tables alone. Non-streaming JSON is checked after generation, so it cannot save work mid-generation.

## Quickstart

Python 3.12+ with no runtime dependencies. Start llama.cpp's `llama-server` or another OpenAI-compatible HTTP server. The examples assume it listens on port 8080.

```sh
git clone https://github.com/ironlukas1/llm-guard.git
cd llm-guard
python3 -B guard.py --routes '{"*":"http://localhost:8080"}'
```

For a persistent command, run `uv tool install .` or `pipx install .` from the checkout. Then use `llm-guard` in place of `python3 -B guard.py`.

Set your client's base URL to **`http://localhost:8390/v1`**. Replace `example` with the model ID your server accepts.

```sh
curl -N http://localhost:8390/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"example","messages":[{"role":"user","content":"Say hello."}],"stream":true}'
```

**With llama-swap**, put the guard between llama-swap and the engine. Keep the engine on a stable port and point the model's `proxy` at `http://localhost:8390/guard/example`. Leave clients pointed at llama-swap. Route the guard to the engine directly to avoid a proxy loop. Try `curl http://localhost:8390/guard/example/health` if the engine serves `/health`.

## Configuration

| Flag | Default | Purpose |
| --- | --- | --- |
| `--routes` | Required | JSON map of names to plain HTTP origins, without `/v1`. A single origin handles all names. Otherwise use `*` for fallback. |
| `--profiles` | `auto` | JSON map of names to reasoning profiles. Use `*` to override the default. |
| `--host` | `localhost` | Listen address. Keep this unauthenticated proxy on a trusted local interface. |
| `--port` | `8390` | Listen port. |

A `/guard/<name>/` prefix selects the route, profile and stats key. The proxy strips the prefix and preserves the request's model ID. Without a prefix it uses the chat model or `default`. Other endpoints pass through to the selected backend, except for `/guard/stats`.

```sh
llm-guard --routes '{"example":"http://localhost:8080","*":"http://localhost:8081"}' \
          --profiles '{"example":"bracket","*":"think"}'
```

All profiles recognize `reasoning_content`, `reasoning` and leading `<think>` blocks. Choose by chat template.

| Profile | Additional inline markers | Recovery |
| --- | --- | --- |
| `auto` | Both formats below | Request a direct answer with effort `none` |
| `think` | None | Same as `auto` |
| `bracket` | `[THINK]…[/THINK]` | Low effort, continue into assistant content when possible |
| `channel` | `to=self` through `<\|eom\|>` | As above, skip continuation when tools are offered |

The first request body passes through unchanged. Recovery asks the backend to disable thinking via template options. Support for these options and assistant continuation varies by server.

## How the cap works

Prompt size is the UTF-8 byte length of the compact JSON pair `[messages, tools]` divided by four, rounded down. The watchdog counts reasoning deltas or characters divided by four (rounded up), whichever is larger. These are estimates. No tokenizer or extra model call is needed to choose a cap.

| Estimated prompt tokens | Cap | Cap with tools |
| --- | ---: | ---: |
| Under 4,000 | 6,144 | 6,144 |
| 4,000–15,999 | 3,072 | 4,096 |
| 16,000–48,999 | 1,536 | 2,560 |
| 49,000+ | 1,024 | 2,048 |

Within a rolling 3,500-character reasoning window, three non-overlapping copies of a 60-character passage trigger recovery. After 4,000 reasoning characters, ten restart phrases in that window can also trigger it. Both checks are heuristics.

## Stats and tests

```sh
curl -s http://localhost:8390/guard/stats
```

One mock request that returned only reasoning and succeeded on retry produced this response.

```json
{"example":{"requests":1,"loops_caught":0,"budget_aborts":0,"empty_recoveries":1,"recovery_failures":0}}
```

Counters reset on restart. `empty_recoveries` counts all retries, including loop and budget aborts. Stats contain route or model names and counts only.

Run `python3 -B test_guard.py` for loopback integration tests. No model or GPU required.

## License

[MIT](LICENSE) © 2026 Lukáš Szabó
