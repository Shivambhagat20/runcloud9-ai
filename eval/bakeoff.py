"""Compare models on saved post-mortem contexts from live sessions.

Each capture folder holds the ai-context.json that a live post-mortem used.
This script sends that context to one or more models through the production
generator and saves each reply for scoring by hand against a rubric.

With --augment, the script appends hand-written facts from
<captures>/augment/<run>.json to the context. Compare plain and augmented
replies to see if a fix needs better evidence or a better model.

Usage:
    uv run python -m eval.bakeoff --captures <dir> --run S1 --run S4 \
        --model anthropic/claude-haiku-5-5 --model anthropic/claude-sonnet-5-5
    add --augment for the second round, and --dry-run to check inputs only.

Variant flags (see eval/bakeoff_variants.py): --effort, --procedure, --digest,
--design-card (needs --templates-dir), --fixed-inputs, --cite, --max-tokens,
--repeat N. --dry-run --show prints the rewritten messages for the first run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from app.catalog import RulesCatalogClient
from app.models import AIContext, Fact
from app.postmortem.generator import build_messages, generate_postmortem

from eval import claude_code
from eval.bakeoff_variants import Variant, make_complete_fn, make_context_citable

DEFAULT_API_URL = "https://api.runcloud9.io"

# USD per million tokens (input, output), Claude API list prices cached
# 2026-11-03. Used only for the cost column. Check current prices before
# you quote them.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


def load_context(captures: Path, run: str, augment: bool, fixed: bool = False) -> AIContext:
    """Read a run's saved context. With augment, append its hand-written facts.

    With fixed, also apply the corrections to those facts.
    """
    raw = json.loads((captures / run / "ai-context.json").read_text(encoding="utf-8"))
    context = AIContext.model_validate(raw)
    if not augment:
        return context
    extra = load_augment(captures, run, fixed)
    if not context.runs:
        raise ValueError(f"{run}: context has no runs to augment")
    context.runs[0].facts.extend(Fact.model_validate(f) for f in extra)
    return context


def load_augment(captures: Path, run: str, fixed: bool = False) -> list[dict[str, Any]]:
    """Read a run's hand-written facts, with <run>.fixes.json merged in when fixed."""
    folder = captures / "augment"
    facts = json.loads((folder / f"{run}.json").read_text(encoding="utf-8"))
    fixes_path = folder / f"{run}.fixes.json"
    if fixed and fixes_path.exists():
        fixes = json.loads(fixes_path.read_text(encoding="utf-8"))
        for fact in facts:
            fact["value"] = {**fact["value"], **fixes.pop(fact["ref"], {})}
        if fixes:
            raise ValueError(f"{fixes_path.name}: no such fact: {', '.join(fixes)}")
    return facts


def estimate_cost(model: str, usage: dict[str, Any] | None) -> float | None:
    """Return the USD cost of one call, or None for an unknown model."""
    if not usage:
        return None
    price = PRICES.get(model.split("/")[-1])
    if price is None:
        return None
    prompt = usage.get("promptTokens", 0)
    completion = usage.get("completionTokens", 0)
    return (prompt * price[0] + completion * price[1]) / 1_000_000


def short_name(model: str) -> str:
    return model.split("/")[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--captures", type=Path, required=True, help="folder with one subfolder per run")
    parser.add_argument("--run", action="append", required=True, help="run folder name, for example S6a")
    parser.add_argument("--model", action="append", required=True, help="LiteLLM model id")
    parser.add_argument("--augment", action="store_true", help="append <captures>/augment/<run>.json facts")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="ganymede API for the rules catalog")
    parser.add_argument("--dry-run", action="store_true", help="build inputs, make no model calls")
    parser.add_argument("--show", action="store_true", help="with --dry-run, print the messages")
    parser.add_argument("--effort", choices=["low", "medium", "high"], help="override reasoning effort")
    parser.add_argument("--max-tokens", type=int, help="override the output cap (reasoning counts against it)")
    parser.add_argument("--procedure", action="store_true", help="system prompt with a working procedure")
    parser.add_argument("--digest", action="store_true", help="send a text digest instead of raw JSON")
    parser.add_argument("--design-card", action="store_true", help="prepend the template's request paths")
    parser.add_argument("--fixed-inputs", action="store_true", help="correct misleading library and prompt text")
    parser.add_argument("--cite", action="store_true", help="list the slots of every number the model can cite")
    parser.add_argument("--templates-dir", type=Path, help="ganymede pkg/templates/definitions")
    parser.add_argument("--repeat", type=int, default=1, help="calls per run and model")
    parser.add_argument(
        "--subscription", action="store_true", help="call through the Claude Code sign-in, not the API"
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # template text has arrows

    if not args.dry_run and not args.subscription and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Set it in this shell, or use --dry-run.", file=sys.stderr)
        return 2

    suffix_model = claude_code.SUFFIX if args.subscription else ""
    send = claude_code.complete_json_with_usage if args.subscription else None
    if args.subscription:
        # The generator returns "skipped" when there is no key. This value lets it run,
        # and it makes an API call by mistake fail instead of using a real key.
        os.environ["ANTHROPIC_API_KEY"] = "not-a-key"
    variant_spec = Variant(
        effort=args.effort,
        procedure=args.procedure,
        digest=args.digest,
        design_card=args.design_card,
        fixed_inputs=args.fixed_inputs,
        cite=args.cite,
    )
    variant = "augmented" if args.augment else "plain"
    if not variant_spec.is_production():
        variant += "+" + variant_spec.tag()
    out_dir = args.captures / "bakeoff"
    out_dir.mkdir(exist_ok=True)
    catalog_client = RulesCatalogClient(base_url=args.api_url)

    total_cost = 0.0
    failures = 0
    in_a_row = 0
    print(f"{'run':<6} {'model':<20} {'variant':<36} {'status':<8} {'in':>7} {'out':>6} {'cost $':>8}")
    for run in args.run:
        context = load_context(args.captures, run, args.augment, args.fixed_inputs)
        if args.cite:
            make_context_citable(context)
        complete_fn = make_complete_fn(variant_spec, context, args.templates_dir, args.max_tokens, send)
        if args.dry_run:
            captured: list[list[dict[str, str]]] = []
            messages = build_messages(context, catalog_client.fetch())
            _capture_messages(complete_fn, messages, captured)
            chars = sum(len(m["content"]) for m in captured[0])
            print(f"{run:<6} {'-':<20} {variant:<36} {'dry':<8} {chars // 4:>7} {'-':>6} {'-':>8}  (~tokens)")
            if args.show and run == args.run[0]:
                for message in captured[0]:
                    print(f"----- {message['role']} -----")
                    print(message["content"])
            continue
        for model in args.model:
            for attempt in range(1, args.repeat + 1):
                suffix = f"__r{attempt}" if args.repeat > 1 else ""
                label = short_name(model) + suffix_model
                name = f"{run}__{label}__{variant}{suffix}.json"
                input_hash = _input_hash(complete_fn, context, catalog_client, model + suffix_model)
                if _already_done(out_dir / name, input_hash):
                    print(f"{run:<6} {label:<20} {variant:<36} saved earlier, not called again")
                    continue
                started = time.monotonic()
                record = _call(context, catalog_client, model, complete_fn)
                record["inputHash"] = input_hash
                record["seconds"] = round(time.monotonic() - started)
                failed = record["status"] != "ok"
                failures += failed
                in_a_row = in_a_row + 1 if failed else 0
                (out_dir / name).write_text(json.dumps(record, indent=2), encoding="utf-8")
                usage = record.get("usage")
                cost = estimate_cost(model, usage)
                total_cost += cost or 0.0
                tokens_in = usage.get("promptTokens", 0) if usage else 0
                tokens_out = usage.get("completionTokens", 0) if usage else 0
                cost_text = f"{cost:.4f}" if cost is not None else "?"
                print(
                    f"{run:<6} {label:<20} {variant:<36} {record['status']:<8} "
                    f"{tokens_in:>7} {tokens_out:>6} {cost_text:>8} {record['seconds']:>4}s",
                    flush=True,
                )
                if failed:
                    print(f"       {record.get('error', 'no reply')}"[:300])
                if in_a_row >= 2:
                    print("Stopped: two calls in a row failed. Fix the cause, then run the same command again.")
                    return 1

    if not args.dry_run:
        bill = "on the subscription; the API price would be" if args.subscription else "total"
        print(f"{bill} ${total_cost:.4f}; replies in {out_dir}")
    return 1 if failures else 0


def _input_hash(
    complete_fn: Any, context: AIContext, catalog_client: RulesCatalogClient, model: str
) -> str:
    """Identify a call by everything that is sent to the model."""
    sent: list[Any] = []
    _capture_messages(complete_fn, build_messages(context, catalog_client.fetch()), sent, with_kwargs=True)
    return hashlib.sha256(json.dumps([model, sent], sort_keys=True).encode()).hexdigest()[:16]


def _already_done(path: Path, input_hash: str) -> bool:
    if not path.exists():
        return False
    saved = json.loads(path.read_text(encoding="utf-8"))
    return saved.get("status") == "ok" and saved.get("inputHash") == input_hash


def _call(
    context: AIContext, catalog_client: RulesCatalogClient, model: str, complete_fn: Any
) -> dict[str, Any]:
    """Make one post-mortem call. A failure becomes an error record, not an exception."""
    try:
        response = generate_postmortem(context, catalog_client, model=model, complete_fn=complete_fn)
        return response.model_dump(mode="json", by_alias=True, exclude_none=True)
    except Exception as exc:  # one failed call must not stop the others
        return {"status": "error", "model": model, "error": f"{type(exc).__name__}: {exc}"}


def _capture_messages(complete_fn, messages, captured, with_kwargs: bool = False) -> None:
    """Run the variant's rewrite without a model call."""
    complete_fn(messages, capture=lambda msgs, **kw: captured.append([msgs, kw] if with_kwargs else msgs))


if __name__ == "__main__":
    raise SystemExit(main())
