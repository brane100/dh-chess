# DH-Chess

A hybrid engine for **Atomic chess**. It combines negamax alpha-beta search (iterative deepening, transposition table, quiescence) with a LightGBM position evaluator trained on Lichess Atomic games and compiled to native code with lleaves (LLVM).

The project tests one claim: **at equal time per move, the learned evaluator beats a hand-crafted one.**

Status: Phase 0, environment and project skeleton.

## Requirements

- Python 3.11–3.13. The llvmlite version lleaves needs (<0.45) has no wheels for 3.14.
- Linux or macOS. On Windows, use **WSL2 with Ubuntu 24.04** (ships Python 3.12), because lleaves does not support native Windows.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[all]"
pip freeze --exclude-editable > requirements.lock
```

Dependency groups in `pyproject.toml`:

| Extra | Contents | Needed from |
|---|---|---|
| core | `chess`, `numpy` | Phase 1 (search) |
| `ml` | `lightgbm`, `scikit-learn`, `pandas`, `pyarrow`, `zstandard` | Phase 3 (data) |
| `compile` | `lleaves` | Phase 5 (model compile) |
| `ui` | `streamlit` | Phase 7 (UI) |
| `dev` | `pytest`, `py-spy`, `ruff` | now |

## Verify

```bash
pytest                                # environment smoke tests
python tools/perft_bench.py --depth 3 # move-generation ceiling
```

## Layout

Files marked with a phase number arrive in that phase.

```
dh-chess/
  pyproject.toml          dependencies, pytest and ruff config
  dhchess/                engine package (installed editable)
    board.py              Phase 1: AtomicBoard helpers, transposition key, terminal detection
    search.py             Phase 1: negamax alpha-beta, ID, TT, quiescence, move ordering
    engine.py             Phase 1: time management, best_move()
    features.py           Phase 4: board -> float32 feature vector
    eval/
      base.py             Phase 1: Evaluator protocol
      material.py         Phase 1: hand-crafted baseline
      ml.py               Phase 6: LightGBM / lleaves evaluator + eval cache
  data/                   Phase 3-4: PGN -> positions -> feature matrices
  train/                  Phase 5: training and model compilation
  tools/
    perft_bench.py        move-generation throughput
    eval_bench.py         Phase 4: feature + model latency
    match.py              Phase 2: engine vs engine runner, Elo with confidence interval
  app/                    Phase 7: Streamlit UI
  tests/                  pytest suite
  datasets/               raw PGN, parquet, .npy (git-ignored)
  models/                 model.txt and compiled models (git-ignored)
```

## Benchmarks

Measured on the development machine. Fill in after running the commands above.

| Benchmark | Result |
|---|---|
| perft kiwipete d=3, leaves/s | |
| Feature extraction, median µs | |
| Model single-row predict, median µs | |
| Total per-leaf eval, median µs | |

## License

python-chess is licensed GPL-3.0, so this repository is GPL-3.0-or-later.
