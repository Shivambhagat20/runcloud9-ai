# Model bake-off

Compares models and prompt setups for the post-mortem route on contexts saved from live sessions. A judge model scores each reply against an answer key. Nothing here runs in CI. Only the unit tests (`tests/test_bakeoff*.py`) run there, with no model calls.

## Capture folder

The captures hold session data and stay out of git. One folder:

```
<captures>/
  <run>/ai-context.json     the AIContext the live post-mortem used, one folder per session (S1, S4, ...)
  augment/<run>.json        hand-written evidence facts, added with --augment
  augment/<run>.fixes.json  corrections to those facts, used with --fixed-inputs
  rubric.json               per run: answer key, key points, known errors
  manual_scores.json        hand scores, used to check the judge (--calibrate)
  templates/                template definitions for the design card
  bakeoff/                  replies (written by bakeoff.py)
  bakeoff/judged/           judgements made through the API
  bakeoff/judged-sub/       judgements made through the subscription
```

## Run

```
uv run python -m eval.bakeoff --captures <dir> --run S1 --run S4 --model anthropic/claude-haiku-5-5 \
    --augment --repeat 3 [variant flags] [--subscription] [--dry-run --show]
uv run python -m eval.bakeoff_judge --captures <dir> --templates-dir <dir>/templates [--match "S1__*"] [--calibrate] [--subscription]
```

Variant flags (`eval/bakeoff_variants.py`): `--effort`, `--max-tokens`, `--procedure`, `--digest`, `--design-card` (needs `--templates-dir`), `--fixed-inputs`, `--cite`. With none of them, the call is the production one.

The runner saves each reply with a hash of its input. It does not call again for a saved reply with the same input, so a stopped run can start again without new spend. The runner and the judge each stop after two failures in a row.

## Two routes

- **API** (default): needs `ANTHROPIC_API_KEY` and costs money. The script prints the list-price cost.
- **Subscription** (`--subscription`): runs the Claude Code CLI on the user's own sign-in, on the local machine only. It strips every `ANTHROPIC*` and `CLAUDE*` variable, so it never uses an API key. Model names get the suffix `@sub` in file names and tables.

Compare replies only within one route. The subscription route enforces the JSON shape with a tool call and has its own output limit. In the 2026-12 study it scored Haiku about 1.3 points higher than the API did. Sonnet scored the same on both.

## Scoring

Score: yes = 1, partial = 0.5 per key point. Each known error the judge finds costs its weight, and the judge must quote it exactly from the reply. Claims that Go would drop (a typed number, a bad slot, an unknown fact) are removed before judging (`eval/claim_text.py` mirrors `pkg/rules/verify`). Run `--calibrate` against the hand scores before you trust a new judge or rubric.
