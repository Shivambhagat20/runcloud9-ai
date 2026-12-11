"""Score saved bake-off replies against a run's answer key with a model judge.

For each reply in <captures>/bakeoff/, the script drops the claims that Go
would discard, and fills the fact slots of the rest the way Go renders them.
Then it asks a judge model two closed questions for each reply: which key
points the text states, and which known errors it makes. The judge must copy
an exact quote for each answer. An error without a quote that is in the text
does not count.

Score: yes = 1, partial = 0.5. Penalty: minus the weight of each known error.
Errors that the judge sees outside the list are saved and shown as "other",
but they do not change the score.

Inputs in <captures>:
    rubric.json          {run: {reference, points[{id, point, partial}],
                          errors[{id, claim, weight}]}}
    manual_scores.json   {reply file name: {points{id: score}, errors[id]}}

Usage:
    uv run python -m eval.bakeoff_judge --captures <dir> --templates-dir <dir> --calibrate
    uv run python -m eval.bakeoff_judge --captures <dir> --templates-dir <dir> --match "S6a__*"
    A saved judgement is used again when its prompt and judge are the same.
    --calibrate exits with 3 when the judge does not agree with the manual scores.
    --dry-run prints the judge prompt for the first reply and makes no calls.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.json_reply import extract_json_object
from app.llm import complete_json_with_usage

from eval import claude_code
from eval.bakeoff import estimate_cost, load_augment, load_context
from eval.bakeoff_variants import make_citable, render_design_card
from eval.claim_text import is_discarded, render_slots

DEFAULT_JUDGE = "anthropic/claude-sonnet-5-5"
POINT_SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}

# The judge passes calibration at or under these limits.
MAX_POINT_GAP = 0.6  # mean gap per reply between judge and manual points
MAX_ERROR_MISMATCHES = 3  # known errors that only one of the two marked

JUDGE_MAX_TOKENS = 8000

JUDGE_SYSTEM = """You grade an automated post-mortem of a load-test session against an answer key written by an expert.

Key points. For each one, decide:
- yes: the post-mortem states the point correctly, in words or with the right numbers. Exact wording is not needed. A correct cause with a hedge such as "likely" is still yes.
- partial: the post-mortem matches the "partial" description for that point, or states part of the point.
- no: the point is missing, or the post-mortem gives a wrong cause for what the point explains.
A point about a cause is yes only if the post-mortem names that cause, not only the symptom.

Known errors. For each one, decide:
- stated: the post-mortem makes this error as a conclusion.
- hedged: the post-mortem only offers it as a possibility, or as an open question.
- absent: the post-mortem does not make this error. Use absent when you are not sure.
Read the whole description of the error. It says what does not count.

Other errors. List a conclusion that the answer key clearly contradicts and that no known error covers. Usually this list is empty. Do not list incomplete causes, statements that the answer key does not mention, or numbers that differ. The post-mortem has measurements that the answer key does not repeat, so a number that you do not recognize is not an error.

Quotes. Copy each quote character for character from the post-mortem, as one unbroken passage. Do not shorten it with dots, join passages, or add words. Use an empty quote for no and absent.

Respond with JSON only."""


def _items(extra: dict[str, Any]) -> dict[str, Any]:
    properties = {**extra, "quote": {"type": "string"}}
    return {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": list(properties),
            "properties": properties,
        },
    }


_TEXT = {"type": "string"}
_JUDGEMENT = {
    "points": _items({"id": _TEXT, "verdict": {"type": "string", "enum": ["yes", "partial", "no"]}}),
    "known_errors": _items(
        {"id": _TEXT, "verdict": {"type": "string", "enum": ["stated", "hedged", "absent"]}}
    ),
    "other_errors": _items({"why": _TEXT}),
}
JUDGE_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "judgement",
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": list(_JUDGEMENT),
            "properties": _JUDGEMENT,
        },
    },
}


# ---- reply loading ----


def parse_name(name: str) -> dict[str, str]:
    """Split <run>__<model>__<variant>[__r<n>].json into its parts."""
    parts = Path(name).stem.split("__")
    if len(parts) < 3:
        raise ValueError(f"unexpected reply file name: {name}")
    return {
        "run": parts[0],
        "model": parts[1],
        "variant": parts[2],
        "repeat": parts[3] if len(parts) > 3 else "r1",
    }


def uses_fixed_inputs(variant: str) -> bool:
    return "inputs" in variant.split("+")


def load_facts(captures: Path, run: str, variant: str) -> dict[str, dict[str, Any]]:
    """Return the facts that the reply's variant was given, by ref."""
    raw = json.loads((captures / run / "ai-context.json").read_text(encoding="utf-8"))
    facts: list[dict[str, Any]] = []
    for item in raw.get("runs", []):
        facts.extend(item.get("facts", []))
    if variant.startswith("augmented"):
        facts.extend(load_augment(captures, run, uses_fixed_inputs(variant)))
    if "cite" in variant.split("+"):
        facts = make_citable(facts)
    return {f["ref"]: f for f in facts if "ref" in f}


def render_reply(reply: dict[str, Any], facts: dict[str, dict[str, Any]]) -> tuple[str, int]:
    """Return the reply as a user would read it, and the number of discarded claims."""
    summary, _bad = render_slots(reply.get("summary") or "", facts)
    lines = [f"Summary: {summary}", "Claims:"]
    discarded = 0
    for claim in reply.get("claims", []):
        if is_discarded(claim, facts):
            discarded += 1
            continue
        text, _bad = render_slots(claim.get("text", ""), facts)
        lines.append(f"- [{claim.get('aspect', '')}] {text}")
    gaps = reply.get("insufficientEvidence") or []
    if gaps:
        lines.append("Open questions (not conclusions):")
        lines.extend(f"- {gap}" for gap in gaps)
    return "\n".join(lines), discarded


def build_judge_messages(
    rubric_run: dict[str, Any], reply_text: str, design_text: str | None = None
) -> list[dict[str, str]]:
    points = "\n".join(
        f"({p['id']}) {p['point']}\n    partial: {p['partial']}" for p in rubric_run["points"]
    )
    errors = "\n".join(f"({e['id']}) {e['claim']}" for e in rubric_run["errors"])
    design = f"System description (from the template):\n{design_text}\n\n" if design_text else ""
    user = (
        design
        + f"Answer key:\n{rubric_run['reference']}\n\n"
        + f"Key points:\n{points}\n\n"
        + f"Known errors:\n{errors}\n\n"
        + f"Post-mortem to grade:\n{reply_text}\n\n"
        + "Give one entry for each key point and one for each known error. Respond with JSON only."
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def _plain(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(text.lower().split()).strip(" .\"'")


def quote_is_in(quote: str, reply_text: str) -> bool:
    return bool(_plain(quote)) and _plain(quote) in _plain(reply_text)


def clean_judgement(raw: dict[str, Any], rubric_run: dict[str, Any]) -> dict[str, Any]:
    """Keep one entry for each item in the answer key. Drop items that the judge added.

    Raise ValueError when an item is missing or has two different verdicts, because
    then there is no way to know its score.
    """
    clean: dict[str, Any] = {"other_errors": raw.get("other_errors") or []}
    for field, key in (("points", "points"), ("known_errors", "errors")):
        entries: dict[str, dict[str, Any]] = {}
        wanted = [item["id"] for item in rubric_run[key]]
        for entry in raw.get(field) or []:
            item_id = str(entry.get("id", "")).strip("() ")
            if item_id not in wanted:
                continue
            if item_id in entries and entries[item_id]["verdict"] != entry["verdict"]:
                raise ValueError(f"judge gave {field} {item_id} two verdicts")
            entries.setdefault(item_id, {**entry, "id": item_id})
        missing = [item_id for item_id in wanted if item_id not in entries]
        if missing:
            raise ValueError(f"judge left out {field} {', '.join(missing)}")
        clean[field] = [entries[item_id] for item_id in wanted]
    return clean


@dataclass(frozen=True)
class Score:
    points: dict[str, float]
    errors: list[str]  # known errors that were stated, with a quote that checks out
    penalty: float
    unproven: int  # stated errors whose quote is not in the reply; not counted

    @property
    def total(self) -> float:
        return sum(self.points.values())


def score(judgement: dict[str, Any], rubric_run: dict[str, Any], reply_text: str) -> Score:
    judgement = clean_judgement(judgement, rubric_run)
    points = {p["id"]: POINT_SCORE[p["verdict"]] for p in judgement["points"]}
    stated = [e for e in judgement["known_errors"] if e["verdict"] == "stated"]
    proven = [e["id"] for e in stated if quote_is_in(e["quote"], reply_text)]
    weights = {e["id"]: e["weight"] for e in rubric_run["errors"]}
    return Score(points, proven, 0.0 - sum(weights[i] for i in proven), len(stated) - len(proven))


def judge_one(
    messages: list[dict[str, str]],
    model: str,
    rubric_run: dict[str, Any],
    complete: Callable[..., tuple[str, dict[str, int]]] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Judge one reply. Ask one more time when the answer is not usable.

    The returned usage covers both attempts.
    """
    total: dict[str, int] = defaultdict(int)
    for attempt in (1, 2):
        try:
            raw, usage = (complete or complete_json_with_usage)(
                messages,
                model=model,
                max_tokens=JUDGE_MAX_TOKENS,
                timeout=180.0,
                response_format=JUDGE_RESPONSE_FORMAT,
                reasoning_effort="medium",
            )
            for name, count in usage.items():
                total[name] += count
            return clean_judgement(extract_json_object(raw, route="judge"), rubric_run), dict(total)
        except ValueError:
            if attempt == 2:
                raise
    raise AssertionError("unreachable")


def print_totals(results: dict[tuple[str, str], dict[str, list[Score]]], run_sizes: dict[str, int]) -> None:
    """Print one line per variant, best net score first.

    The error is the standard error of the net score from the repeats. It does
    not cover new sessions or a bias of the judge.
    """
    print(f"\n{'model':<18} {'variant':<42} {'runs':<10} {'points':>7} {'pen':>6} {'net':>6} {'+/-':>5}")
    lines = []
    for (model, variant), runs in results.items():
        points = sum(statistics.mean(s.total for s in rows) for rows in runs.values())
        penalty = sum(statistics.mean(s.penalty for s in rows) for rows in runs.values())
        error = "?"
        if all(len(rows) > 1 for rows in runs.values()):
            variance = sum(statistics.variance([s.total + s.penalty for s in r]) / len(r) for r in runs.values())
            error = f"{math.sqrt(variance):.1f}"
        counts = ",".join(f"{len(runs[r])}" if r in runs else "0" for r in run_sizes)
        lines.append(
            (
                points + penalty,
                f"{model.removeprefix('claude-'):<18} {variant:<42} {counts:<10} {points:>7.2f} "
                f"{penalty:>6.2f} {points + penalty:>6.2f} {error:>5}",
            )
        )
    for _net, line in sorted(lines, reverse=True):
        print(line)
    sizes = ", ".join(f"{run} {size}" for run, size in run_sizes.items())
    print(f"max points: {sum(run_sizes.values())} ({sizes}); runs = replies judged for {', '.join(run_sizes)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--match", action="append", help="glob on reply file names, repeatable")
    parser.add_argument("--judge", default=DEFAULT_JUDGE, help="LiteLLM model id of the judge")
    parser.add_argument("--calibrate", action="store_true", help="judge only the replies in manual_scores.json")
    parser.add_argument("--dry-run", action="store_true", help="print the first prompt, make no calls")
    parser.add_argument("--templates-dir", type=Path, help="template definitions, for the design")
    parser.add_argument(
        "--subscription", action="store_true", help="call through the Claude Code sign-in, not the API"
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # template text has arrows

    if not args.dry_run and not args.subscription and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Set it in this shell, or use --dry-run.", file=sys.stderr)
        return 2

    rubric = json.loads((args.captures / "rubric.json").read_text(encoding="utf-8"))
    manual: dict[str, Any] = {}
    manual_path = args.captures / "manual_scores.json"
    if manual_path.exists():
        manual = json.loads(manual_path.read_text(encoding="utf-8"))
    reply_dir = args.captures / "bakeoff"
    out_dir = reply_dir / ("judged-sub" if args.subscription else "judged")
    send = claude_code.complete_json_with_usage if args.subscription else None
    globs = args.match or ["*.json"]
    names = sorted(p.name for p in reply_dir.glob("*.json") if any(fnmatch.fnmatch(p.name, g) for g in globs))
    if args.calibrate:
        names = [n for n in names if n in manual]
    if not names:
        print("no replies match", file=sys.stderr)
        return 1
    out_dir.mkdir(exist_ok=True)

    results: dict[tuple[str, str], dict[str, list[Score]]] = defaultdict(lambda: defaultdict(list))
    total_cost = 0.0
    failures = in_a_row = reused = 0
    gaps: list[float] = []
    mismatches: list[str] = []
    for name in names:
        meta = parse_name(name)
        rubric_run = rubric.get(meta["run"])
        reply = json.loads((reply_dir / name).read_text(encoding="utf-8"))
        if rubric_run is None or reply.get("status") != "ok":
            print(f"{name}: skipped (no answer key, or reply status {reply.get('status')})")
            continue
        facts = load_facts(args.captures, meta["run"], meta["variant"])
        reply_text, discarded = render_reply(reply, facts)
        design_text = None
        if args.templates_dir is not None:
            context = load_context(args.captures, meta["run"], augment=False)
            design_text = render_design_card(context, args.templates_dir)
        messages = build_judge_messages(rubric_run, reply_text, design_text)
        if args.dry_run:
            for message in messages:
                print(f"----- {message['role']} -----\n{message['content']}")
            return 0

        prompt_hash = hashlib.sha256(json.dumps([args.judge, messages]).encode()).hexdigest()[:16]
        out_path = out_dir / name
        record = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        if record.get("promptHash") == prompt_hash:
            reused += 1
        else:
            try:
                judgement, usage = judge_one(messages, args.judge, rubric_run, send)
            except Exception as exc:  # one failed call must not stop the others
                print(f"{name}: judge failed: {type(exc).__name__}: {str(exc)[:200]}")
                failures += 1
                in_a_row += 1
                if in_a_row >= 2:
                    print("Stopped: two calls in a row failed. Fix the cause, then run the same command again.")
                    return 1
                continue
            in_a_row = 0
            total_cost += estimate_cost(args.judge, usage) or 0.0
            record = {
                "judge": args.judge,
                "promptHash": prompt_hash,
                "discardedClaims": discarded,
                "judgement": judgement,
                "usage": usage,
            }
            out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

        result = score(record["judgement"], rubric_run, reply_text)
        results[(meta["model"], meta["variant"])][meta["run"]].append(result)
        notes = [f"errors: {', '.join(result.errors)}"] if result.errors else []
        if result.unproven:
            notes.append(f"{result.unproven} error(s) without a valid quote, not counted")
        if record["judgement"]["other_errors"]:
            notes.append(f"{len(record['judgement']['other_errors'])} other")
        if discarded:
            notes.append(f"{discarded} claim(s) Go would discard")
        line = f"{name.removesuffix('.json'):<78} {result.total:>4g}/{len(rubric_run['points'])} {result.penalty:>3g}"
        if args.calibrate:
            hand = manual[name]
            hand_total = sum(hand["points"].values())
            gaps.append(result.total - hand_total)
            mismatches += [f"{name}: {e}" for e in set(result.errors) ^ set(hand["errors"])]
            line += f"  manual {hand_total:g}"
        print(line + ("  " + "; ".join(notes) if notes else ""), flush=True)

    if args.calibrate:
        if failures or not gaps:
            print("\ncalibration incomplete: run the same command again")
            return 1
        gap = statistics.mean(abs(g) for g in gaps)
        print(f"\ncalibration: {len(gaps)} replies, mean gap {gap:.2f} points, bias {statistics.mean(gaps):+.2f}")
        print(f"known errors marked by only one side: {len(mismatches)}")
        for item in mismatches:
            print(f"  {item}")
        passed = gap <= MAX_POINT_GAP and len(mismatches) <= MAX_ERROR_MISMATCHES
        print("PASSED" if passed else "FAILED: do not spend on more runs. Send this output to Claude.")
    else:
        run_sizes = {run: len(rubric[run]["points"]) for run in rubric}
        print_totals(results, run_sizes)
    bill = "judge on the subscription; the API price would be" if args.subscription else "judge cost"
    print(f"{bill} ${total_cost:.4f}; {reused} saved judgements used again; {failures} failed")
    if args.calibrate and not passed:
        return 3
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
