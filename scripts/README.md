# Supported commands

Run these from the repository root. Historical research scripts live in [`experiments/`](../experiments/README.md).

| Command | Purpose |
|---|---|
| `python scripts/reproduce.py check` | Verify course CSV hashes, frozen recipes and the deployment manifest |
| `python -m unittest discover -s tests -v` | Check market timing, solver constraints, the SPO+ gradient and published trace |
| `python scripts/reproduce.py benchmark --split forward --device cpu` | Compare four forecasts on 198 days. Add `--baseline-only` to skip training |
| `python -m experiments.reproduction.walkthrough` | Recreate the December trace from the README |
| `python scripts/reproduce.py all --device cpu` | Retrain, score the shortlist, package and replay |
| `python scripts/reproduce.py all --device cpu --smoke` | One-epoch integration test |
| `python scripts/replay.py <package>` | Replay both entry points on the released year |
| `python scripts/build_submission.py ...` | Assemble an inference package and zip |
| `python scripts/check_package.py --zip <zip>` | Isolated import check with training packages blocked |
| `python scripts/check_independent.py --zip <zip>` | Independent replay against the course specification |
| `python scripts/verify_submission.py --zip <zip>` | Hold-out replay of a packaged zip |

See [docs/reproduction.md](../docs/reproduction.md) for the full protocol.
