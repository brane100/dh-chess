# DH-Chess <img src="assets/explosion.svg" width="32" alt="in progress">

A hybrid engine for **Atomic chess**. It combines negamax alpha-beta search (iterative deepening, transposition table, quiescence) with a LightGBM position evaluator trained on Lichess Atomic games and compiled to native code with lleaves (LLVM).

The project tests one claim: **at equal time per move, the learned evaluator beats a hand-crafted one.**

Status: Phase 3, building the training dataset from Lichess Atomic games. 

## Requirements

- Python 3.11–3.13. The llvmlite version lleaves needs (<0.45) has no wheels for 3.14.
- [uv](https://docs.astral.sh/uv/) for the environment and the lockfile (`uv.lock`).
- Phases 1–4 run on native Windows, Linux or macOS. Compiling the model with lleaves (Phase 5) needs Linux or macOS; on Windows, use **WSL2 with Ubuntu 24.04** for that step.

## Setup

```bash
uv sync                  # core dependencies + the dev group (pytest, ruff, py-spy)
uv sync --extra ml       # add the data/training stack when Phase 3 starts
```

`uv run <command>` runs inside the project environment, so there is no venv to activate.

Dependency groups in `pyproject.toml`:

| Extra | Contents | Needed from |
|---|---|---|
| core | `chess`, `numpy` | Phase 1 (search) |
| `ml` | `lightgbm`, `scikit-learn`, `pandas`, `pyarrow`, `zstandard` | Phase 3 (data) |
| `compile` | `lleaves` | Phase 5 (model compile) |
| `ui` | `streamlit` | Phase 7 (UI) |

Development tools (`pytest`, `py-spy`, `ruff`) are the `dev` entry under `[dependency-groups]`, which uv installs by default.

## Verify

```bash
uv run pytest                                  # environment + search tests
uv run ruff check . && uv run ruff format --check .
uv run python tools/perft_bench.py --depth 3   # move-generation ceiling
uv run python tools/search_bench.py --depth 4 --configs full no-tt no-ordering bare
```

## Use

```bash
uv run python -m dhchess.engine --movetime 2000            # analyse the starting position
uv run python -m dhchess.engine --fen "<FEN>" --depth 5    # analyse a position
uv run python tools/play.py --movetime 2000                # play against the engine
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
    stats.py              Phase 2: Elo, 95% confidence interval, LOS
    match.py              Phase 2: engine vs engine runner (python -m dhchess.match)
    features.py           Phase 4: board -> float32 feature vector
    eval/
      base.py             Phase 1: Evaluator protocol
      material.py         Phase 1: hand-crafted baseline
      heuristic.py        Phase 2: baseline v2, material + mobility + king safety
      ml.py               Phase 6: LightGBM / lleaves evaluator + eval cache
    dataset/
      pgn_reader.py       Phase 3: stream games from .pgn and .pgn.zst
      filters.py          Phase 3: which games are good enough to learn from
      header_stats.py     Phase 3: header counts and the filter yield grid
      positions.py        Phase 3: replay games, sample and label positions
      build.py            Phase 3: write the training positions to Parquet
      report.py           Phase 3: describe and check the training set
  train/                  Phase 5: training and model compilation
  tools/
    perft_bench.py        move-generation throughput
    search_bench.py       Phase 1: search ablation (TT / move ordering on and off)
    play.py               Phase 1: play against the engine in the terminal
    eval_bench.py         Phase 4: feature + model latency
  app/                    Phase 7: Streamlit UI
  tests/                  pytest suite
  datasets/               raw PGN, parquet, .npy (git-ignored)
  models/                 model.txt and compiled models (git-ignored)
```

## Benchmarks

Measured on the development machine (Windows 11, Python 3.13, python-chess 2.0).

| Benchmark | Result |
|---|---|
| perft startpos d=3, leaves/s | 32,098 |
| perft kiwipete d=3, leaves/s | 30,279 |
| Search, starting position d=5 | 45,798 nodes, 4.25 s |
| Feature extraction, median µs | |
| Model single-row predict, median µs | |
| Total per-leaf eval, median µs | |

### Search ablation (`search_bench.py --depth 4`, 5 positions)

| Config | Nodes | Time |
|---|---|---|
| full | 37,956 | 2.41 s |
| no-tt | 41,836 | 2.59 s |
| no-ordering | 1,220,072 | 87.41 s |
| bare (no TT, no ordering) | 1,598,715 | 132.10 s |

Move ordering cuts the work about 32x; the transposition table saves about 10% at this depth.

## Data decisions

Games kept from November 2026 (348,662 games in total):

| min_elo | base ≥ 60 s | base ≥ 180 s |
|---|---|---|
| 1400 | 113,304 | 73,175 |
| 1500 | 86,850 | 55,127 |
| 1600 | 55,755 | 33,480 |
| 1700 | 37,318 | 21,983 |
| 1800 | 23,263 | 12,867 |
| 1900 | 12,570 | 6,359 |
| 2000 | 6,022 | 3,157 |

I first chose min_elo = 1500 and base ≥ 180 s, the highest rating in this grid that still keeps at least 50,000 games from November. Stronger players blunder less, so the result of a game says more about its positions. Very fast games are left out for the same reason.

Over all three months, 1500 gave only 945,860 positions, and I needed at least 1,000,000. So I compared lower limits:

| min_elo | Positions | Games | Median rating of the weaker player |
|---|---|---|---|
| 1400 | 1,191,941 | 171,112 | 1625 |
| 1450 | 1,074,820 | 152,827 | 1652 |
| **1475** | **1,012,639** | **143,160** | **1668** |
| 1485 | 986,511 | 139,081 | 1675 |
| 1500 | 945,860 | 132,848 | 1685 |

I chose min_elo = 1475: of the limits I compared, it is the highest that still gives at least 1,000,000 positions. The cost is a median rating of 1668 instead of 1685.

The final training set (September to November 2026, up to 8 positions per game):

| Training set | Value |
|---|---|
| Positions | 1,012,639 |
| Games | 143,160 |
| Win / draw / loss for the side to move | 54.1% / 4.8% / 41.1% |
| Positions with a Lichess eval | 14.0% |
| Games in both splits | 0 |

Wins are more common than losses mainly because positions where the side to move has its king in danger are skipped, and those are mostly lost.

## Match results

| Date | A vs B | ms/move | Games | +W =D -L | Score | Elo [95% CI] |
|---|---|---|---|---|---|---|
| 2026-12-22 | material vs random | 100 | 20 | +20 =0 -0 | 100% | +inf |
| 2026-12-22 | heuristic vs material | 100 | 100 | +84 =5 -11 | 86.5% | +323 [+243, +445] |

## License

python-chess is licensed GPL-3.0, so this repository is GPL-3.0-or-later.
