# Batting Order and Expected Runs

**A Markov Analysis of Positional Value in Major League Baseball**

Mateen Mokhtarani · Claremont McKenna College · December 2026

How much can a team change its expected scoring by rearranging the same nine hitters? This repository reproduces the seven chapters of the senior thesis. The primary specification is MokMetrics lineup model 1.0. It holds hitter batting probabilities fixed, tracks individual baserunners, and individualizes eligible steal attempts with state-pooled success. A model game comprises nine complete offensive innings. Results scaled by 162 are expected runs over 162 repetitions of that game.

Start with the [consolidated findings](docs/findings.md). The [verification record](docs/verification.md) identifies which computations were rerun from source and which were checked using their saved outputs.

## Reproduce the paper figures and tables

Use CPython 3.12 and a C++17 compiler available as `c++`. The verified environment is macOS on Apple Silicon. The source also targets Unix-like systems with a compatible compiler. Run these commands at the root of a checkout:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python reproduce.py
```

The last command works offline. It verifies the data fingerprints, runs an independent scoring calculation, checks published claims, and writes seven numbered figures and seven tables to `results/exhibits/`. It also writes model validation results to `build/ch4/` and the strategy and projection summaries to `results/lineups/`. The first run compiles the numeric kernels. Figures use vector PDF and tables use CSV. The two paper chapters without exhibits are the introductory literature review and the discussion.

**How much is recomputed?** The lightweight route uses count tables, fitted probabilities, per-game predictions, swap contrasts and paired projection scores. For example, it recomputes eight-inning RMSE across 4,856 team sides and the optimization decision criteria from the individual draws. It additionally rescores selected lineups using the frozen mathematical model. It does not enumerate every order. For Figure 3.1 the lightweight route supplies the printed paper exhibit. A reader with the original team data can regenerate the point-level comparison and Table 3.1 using the full route below. Table B.1 defines the study populations.

## Rebuild from original data

The [data guide](docs/data.md) gives the source URLs, retrieval dates, filters, corrections, access conditions and file naming. `data_acquisition/sources.csv.gz` identifies the individual snapshot requests and checksums. The three descriptive seasons are 2024–2026. The frozen 2026 model uses player histories through 2025 and the 2025 scoring environment. Reacquisition depends on provider access and whether the exact historical snapshot remains available.

Once the source snapshots are available under `data/raw/`, the main reconstruction sequence is:

```sh
python data_acquisition/sources.py verify
python data_acquisition/preprocess.py
python -m analyses.historical.chapters_1_2
python -m analyses.historical.chapter_3
python -m analyses.historical.verify --results build/historical
python -m analyses.model.fit
python -m analyses.model.check_refit build/refit
MOKMETRICS_MODEL_DATA=build/refit python reproduce.py --historical-dir build/historical
```

Use the [model guide](docs/model.md) for the independent runner-identity solver, the earlier validation specifications, reconstruction of the forecast inputs and additional validation cohorts. Use the [lineup experiments guide](docs/lineups.md) for the positional, full-order and uncertainty experiments, their seeds, scoring conventions and commands.

## Chapter map

| Paper | Starting point | What to check |
|---|---|---|
| 1. Introduction and literature review | Data guide, game data | The illustrative Arizona–New York box score and the fixed-nine research question. |
| 2. Understanding offensive run production | `analyses/historical/chapters_1_2.py` | Data on opportunity creation and conversion, RE24, Sprint Speed and situational hitting. Figures 2.1–2.2. |
| 3. Evaluating offensive production | `analyses/historical/chapter_3.py` | wRC+, offensive BaseRuns, the identity-line comparison and Washington–Texas. Figure and Table 3.1. |
| 4. Mathematical model development and validation | `model/` and `analyses/model/` | Stage 1, runner-aware progression, model 1.0, situational sensitivity, forecast and same-nine checks. Figure and Table 4.1, Appendices A and B. |
| 5. Understanding positional value | `analyses/lineups/abilities.py`, `full.py` and `contrasts.py` | Neutral-lineup improvements, exposure, player-profile trade-offs and 6,480 paired swaps. Figure and Table 5.1. |
| 6. Optimizing the batting order | `analyses/lineups/full.py`, `draws.py` and `reproduce.py` | Exact fixed-projection census, constraints, strategies and paired projection uncertainty. Figures 6.1–6.2 and Tables 6.1–6.3. |
| 7. Discussion and conclusion | [Findings](docs/findings.md) and chapter 4–6 checks | Interpret roster strength, positional fit and real-game directional agreement separately. |

## Inspect or repeat expensive experiments

One roster has 40,320 circular orders, each with nine distinct starting batters. To run all 362,880 orders for Kansas City's opening nine, including an agreement check on the archived scores:

```sh
python -m analyses.lineups.full census --team KC --home-game 1
```

Use `--all` in place of the two selectors to regenerate all 180 ledgers. The 65,318,400 float64 scores alone occupy about 498 MiB (0.52 GB). At 20 seconds per roster the sequential fixed-input census would take about one hour, before any uncertainty calculations. Benchmark one roster on your machine first. Separate paired-projection searches and exact draw audits cost substantially more. The 30 opening lineups and 150 later lineups contain 179 distinct sets of nine players. For a full-ledger cross-check:

```sh
python -m tests.check_order_ledgers results/lineups/full
```

The full experiment describes mathematical optima conditional on estimated inputs. The same-nine historical check provides much weaker evidence about which order would actually score more in games.

## Data credit

The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org". [Retrosheet’s notice](https://www.retrosheet.org/notice.txt)

MLB, Baseball Savant and FanGraphs are additional sources. The repository contains research code and selected aggregates, fitted inputs and model outputs. For provider-specific access and redistribution information see the [data guide](docs/data.md).
