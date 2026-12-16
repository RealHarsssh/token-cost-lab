# token_cost_lab

Two skills in one small project:

1. **Token & cost management** - count tokens (tiktoken), respect `max_tokens` and the context window, split long text by tokens, estimate dollars before you spend them.
2. **Strict structured output** - make an LLM return JSON that must pass a Pydantic model, with automatic retry-with-feedback.

## Setup (VS Code terminal)
    python -m venv .venv
    .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python -m pytest                # 15 tests, no API key needed

## Try it
    python main.py models
    python main.py count    --text "Tokens are word pieces, not words."
    python main.py estimate --file myfile.txt --calls 10000 --output-tokens 400 --max-tokens 800
    python main.py chunk    --file myfile.txt --tokens 200 --overlap 20
    python main.py extract                 # offline demo: fake LLM fails once, then succeeds
    set OPENAI_API_KEY=sk-...              # (macOS/Linux: export ...)
    python main.py extract --live          # real model

## Reading order (suggested walkthrough)
| File | What to learn |
|---|---|
| `tokens.py` | what a token is, `tiktoken`, chat-message overhead, truncating and chunking by tokens |
| `pricing.py` | input vs output price, context window, per-model limits |
| `estimator.py` | expected vs worst-case cost, `max_tokens` warnings |
| `schemas.py` | Pydantic: types, constraints, `Literal`, `Enum`, validators, `extra="forbid"` |
| `llm_clients.py` | one `complete()` interface; real client and mock client |
| `structured.py` | schema in prompt -> JSON mode -> validate -> feed errors back -> retry -> fail loudly |
| `test_project.py` | how each behaviour is verified |

## Things to know
* **Prices in `pricing.py` are illustrative.** Check your provider's pricing page and edit the table.
* If `tiktoken` can't download its vocabulary (offline), counts fall back to "4 chars = 1 token" and the output says so.
* tiktoken is exact only for OpenAI models; for other providers treat it as an estimate.
* Each retry re-sends the conversation, so retries raise cost. `ExtractionResult` reports the total.
* `max_tokens` too small => reply is cut mid-JSON (`finish_reason == "length"`) => invalid JSON. Leave headroom.
* OpenAI also offers native Structured Outputs (`client.chat.completions.parse(..., response_format=YourModel)`). Keep the Pydantic validation layer anyway: it works with any provider.

## Ideas to extend
* Feed chunks from your ingestion utility into `extract_structured`.
* Add a second schema (e.g. `Invoice`) and a `--schema` flag.
* Add cached-input pricing and a running-budget guard that stops after $X.
