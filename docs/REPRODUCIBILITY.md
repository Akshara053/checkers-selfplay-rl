# Reproducing the checkers experiments

Use the environment from [Play locally](../README.md#play-locally). Run the commands below from the repository root in PowerShell.

```powershell
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pytest -q
```

## Inspect the saved evidence

| Path | Contents |
| --- | --- |
| [`runs/main/`](../runs/main/) | The 500-game prototype, its untrained checkpoint, and the original comparison |
| [`runs/improve/`](../runs/improve/) | Hybrid evaluation games and replayed positions |
| [`runs/v2/ab/`](../runs/v2/ab/) | Training variant checkpoints, scores, and the selected configuration |
| `runs/v2/seed7/`, `seed8/`, `seed9/` | The three 10,000-game runs with checkpoints every 1,000 games and training logs |
| [`runs/v2/curve/`](../runs/v2/curve/) | Learning-curve matchups for checkpoints measured every 2,000 games |
| [`runs/v2/eval/`](../runs/v2/eval/) and [`runs/v2/eval_d3/`](../runs/v2/eval_d3/) | Final depth-two evaluations and the matched depth-three comparison |

Each evaluation records the opening moves, colors, outcome, search depth, and how the game ended. The [primary report](../runs/v2/results.md) aggregates the held-out results. To rebuild the reports from the recorded games, run `& $python report.py`. The command updates the reports in `runs/v2/`. Use `--secondary-only` to regenerate only the decisive-game and depth-three reports.

## Repeat a matchup

This repeats the seed-7 depth-two comparison using the saved checkpoint. The output goes into a fresh directory.

```powershell
$exclude = @('runs/v2/openings_303.csv', 'runs/v2/openings_404.csv', 'runs/main/openings.csv', 'runs/improve/fresh/openings.csv')
& $python evaluate.py --candidate runs/v2/seed7/final.pt --opponent material --depth 2 --opponent-depth 2 --opening-pairs 100 --seed 505 --randomize --workers 4 --exclude @exclude --openings runs/v2/openings_505.csv --out runs/repro/seed7_vs_material
```

Use the same settings for seeds 8 and 9 or substitute `runs/main/final.pt` for the prototype. For the random-play reference matchups, use `--opponent random --opening-pairs 50`. To replay the material baseline against random, pass `--candidate material`. For the depth-three comparison, set both depths to `3` and use `--opening-pairs 20`. Use a new output directory for each run.

## Train from scratch

The main configuration uses one-step TD with discount `0.99`, an online value network, replay batches of 64, and the Adam optimizer. Its search is applied at evaluation time. In the 3,000-game variant comparison, the discounted online configuration outscored both the undiscounted online configuration and the undiscounted target-network configuration on the selection openings. [Variant scores](../runs/v2/ab/summary.csv)

```powershell
foreach ($seed in 7,8,9) {
    & $python train.py --games 10000 --seed $seed --checkpoint-every 1000 --out "runs/repro/seed$seed"
    if ($LASTEXITCODE -ne 0) { break }
}
```

The original runs took roughly six hours per seed on CPU when trained concurrently. [Recorded training times](../runs/v2/main_training_times.csv)

## Code map

- [`game.py`](../game.py) encodes positions and uses `pydraughts` for legal moves and game outcomes.
- [`model.py`](../model.py) defines the value network. [`train.py`](../train.py) handles self-play, replay, and model updates.
- [`search.py`](../search.py) implements negamax, alpha-beta pruning, and the material evaluator.
- [`evaluate.py`](../evaluate.py) and [`match_eval.py`](../match_eval.py) run paired games and compute scores and confidence intervals. [`curve.py`](../curve.py) measures checkpoints during training. [`report.py`](../report.py) reads saved results.
- [`app.py`](../app.py) provides the Streamlit demo. [`tests/`](../tests/) covers game rules, training, search, evaluation, and the app.
