"""
main.py - command line for the whole project.

  python main.py models
  python main.py count   --text "Hello world"
  python main.py estimate --file article.txt --calls 10000 --output-tokens 400
  python main.py chunk   --file article.txt --tokens 200 --overlap 20
  python main.py extract            # offline demo with a scripted fake LLM (shows a retry)
  python main.py extract --live     # real OpenAI call (needs OPENAI_API_KEY)
"""
from __future__ import annotations

import argparse
import json
import sys

from estimator import estimate_request
from llm_clients import MockClient, OpenAIClient
from pricing import MODELS
from schemas import SupportTicket
from structured import StructuredOutputError, TokenBudgetError, extract_structured
from tokens import count_tokens, is_exact, split_by_tokens

SAMPLE_TICKET = """\
Hi team, I was charged twice for my Pro plan this month and the second charge
has not been refunded after 5 days. This is really frustrating - I've been a
customer for three years. Please fix this ASAP. You can reach me at
dana.ortiz@example.com. Thanks, Dana
"""

# Scripted "LLM": the first answer is deliberately wrong, the second is right.
BAD_REPLY = json.dumps({
    "title": "Double charge",
    "category": "billing",
    "priority": "URGENT",            # not an allowed value
    "sentiment": "negative",
    "summary": "Customer was charged twice for the Pro plan.",
    "estimated_hours": 2,
    "mood": "angry",                 # extra key -> forbidden
    # action_items missing
})
GOOD_REPLY = json.dumps({
    "title": "Duplicate charge on Pro plan",
    "category": "billing",
    "priority": "high",
    "sentiment": "negative",
    "summary": "Customer was charged twice this month and has waited 5 days for a refund.",
    "action_items": ["Verify duplicate charge", "Issue refund", "Reply to customer"],
    "estimated_hours": 1.5,
    "customer_email": "dana.ortiz@example.com",
})


def read_text(args) -> str:
    if getattr(args, "file", None):
        with open(args.file, encoding="utf-8") as f:
            return f.read()
    if getattr(args, "text", None):
        return args.text
    sys.exit("Provide --text or --file")


def cmd_models(_args):
    print(f"{'model':<14}{'$/1M in':>9}{'$/1M out':>10}{'context':>12}{'max out':>10}")
    for m in MODELS.values():
        print(f"{m.name:<14}{m.input_per_million:>9.2f}{m.output_per_million:>10.2f}"
              f"{m.context_window:>12,}{m.max_output_tokens:>10,}")
    print("\nPrices are illustrative - edit pricing.py with current numbers.")


def cmd_count(args):
    text = read_text(args)
    n = count_tokens(text, args.model)
    print(f"{n:,} tokens | {len(text):,} characters | {len(text.split()):,} words"
          + ("" if is_exact(args.model) else "  (rough estimate)"))


def cmd_estimate(args):
    est = estimate_request(read_text(args), args.model, args.output_tokens,
                           args.max_tokens, args.calls)
    print(est.pretty())


def cmd_chunk(args):
    chunks = split_by_tokens(read_text(args), args.tokens, args.overlap, args.model)
    for i, c in enumerate(chunks, 1):
        print(f"--- chunk {i}: {count_tokens(c, args.model)} tokens ---")
        print(c[:120].replace("\n", " ") + ("..." if len(c) > 120 else ""))


def cmd_extract(args):
    client = OpenAIClient() if args.live else MockClient([BAD_REPLY, GOOD_REPLY])
    text = read_text(args) if (args.file or args.text) else SAMPLE_TICKET
    try:
        result = extract_structured(client, text, SupportTicket, model=args.model)
    except (StructuredOutputError, TokenBudgetError) as exc:
        print(f"FAILED: {exc}")
        for e in getattr(exc, "errors", []):
            print(e, "\n")
        sys.exit(1)

    print(result.data.model_dump_json(indent=2))
    print(f"\nattempts: {result.attempts} | tokens in/out: "
          f"{result.prompt_tokens}/{result.completion_tokens} | cost: ${result.cost:.6f}")
    for i, err in enumerate(result.error_history, 1):
        print(f"\nValidation feedback sent to the model after attempt {i}:\n{err}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gpt-4o-mini")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_input(sp):
        sp.add_argument("--text")
        sp.add_argument("--file")

    sub.add_parser("models").set_defaults(fn=cmd_models)
    sp = sub.add_parser("count"); add_input(sp); sp.set_defaults(fn=cmd_count)
    sp = sub.add_parser("estimate"); add_input(sp)
    sp.add_argument("--output-tokens", type=int, default=300)
    sp.add_argument("--max-tokens", type=int, default=1000)
    sp.add_argument("--calls", type=int, default=1)
    sp.set_defaults(fn=cmd_estimate)
    sp = sub.add_parser("chunk"); add_input(sp)
    sp.add_argument("--tokens", type=int, default=200)
    sp.add_argument("--overlap", type=int, default=20)
    sp.set_defaults(fn=cmd_chunk)
    sp = sub.add_parser("extract"); add_input(sp)
    sp.add_argument("--live", action="store_true")
    sp.set_defaults(fn=cmd_extract)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
