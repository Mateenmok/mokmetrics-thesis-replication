# Scoring model and Chapter 4 replication

The primary estimator is MokMetrics lineup model 1.0, frozen on December 6, 2026. Its original research fingerprint is `2037980cd81bf10f3c95bcd0152065158632846e880daeb392544efa0e51bf5e`. Porting file access and replacing individual records with sufficient statistics changes file hashes. [Source lineage](model_sources.csv) identifies the original solver files. The numerical comparisons below test the behavior of the port independently of file names.

## Worked example and simulator check

`python -m analyses.model.illustration` reconstructs Ohtani's eight original event probabilities and the weighted double branch in Equation 4.2. It then scores the two Dodgers lineups using the original one-season projections. The Freeman-led order gains 2.318 expected home-run runs and loses 1.926 runs on other events per 162 games, for a net difference of 0.391.

`python -m analyses.model.parity` replays the original Stage 1 simulation check using the archived C++ random-number stream. It compares four lineups at one, eight and nine innings, with 120,000 games per configuration, to the exact model. The six quantities are runs, turns, leadoff turns, RISP turns, bases-empty zero-out turns and all zero-out turns. All 72 comparisons are written to `build/ch4/parity.csv`. The largest absolute difference was 2.563 simulation standard errors.

## Offline verification

From the repository root with the pinned Python environment active and a C++17 compiler on the path:

```sh
python -m analyses.model.verify
python -m analyses.model.validate --check-sides 2 --check-rosters 1
```

The first command checks the neutral nine-inning scoring anchor, the third-out next-batter rule and all nine starting rotations for the Dodgers over eight and nine complete offensive innings. The second recalculates the eight-arm scoring comparison, conditional scoring, double advancement, fixed-nine agreement and historical same-nine comparisons from compact archived evidence. It additionally scores two distinct held-out batting orders under each model and rebuilds the seeded 4,608-arrangement mean for one fixed-nine lineup. The chapter outputs are `build/ch4/eight_inning_validation.csv` and `build/ch4/validation.json`.

The fixed-nine and eight-inning validation calculations can also be checked in full. This invocation covers 4,068 distinct documented orders in 4,856 team sides and all 180 fixed-nine comparisons. The latter costs 92,160 circular-order evaluations with nine possible opening hitters. The Chapter 6 exhaustive search is a separate calculation.

```sh
python -m analyses.model.validate --check-sides 4856 --check-rosters 180
```

## Rebuild from authorized upstream data

Follow the [data acquisition and preprocessing guide](data.md) first. The fit takes three MLB tables in `build/historical/`, the 2024 and 2025 annual Sprint Speed CSVs in `data/raw/statcast/`, and the 2025 regular-play archive in `data/raw/retrosheet/2025plays.zip`. Filter history and source retrieval are documented in that guide.

```sh
python -m analyses.model.fit --out build/refit
python -m analyses.model.check_refit build/refit
MOKMETRICS_MODEL_DATA=build/refit python -m analyses.model.verify
MOKMETRICS_MODEL_DATA=build/refit python -m analyses.model.validate --check-sides 4856 --check-rosters 180
MOKMETRICS_MODEL_DATA=build/refit python -m analyses.model.cohort --tags
MOKMETRICS_MODEL_DATA=build/refit python -m analyses.model.event_validation
```

The refit reconstructs the original 522 observed Retrosheet outcome/state branches, the 1,744 joint batting branches with runner destinations, the 216 standalone branches with their event-clock denominators, the eligible hitter counts, speed groups and individual stealing opportunity counts. It also rebuilds the BaseRuns event/environment crosswalk, the held-out doubles sample, and the state-dependent batting sensitivity. The checker compares fitted values by keys; CSV row ordering and gzip encoding are incidental. The data-path switch changes fitted parameters. The independent validation targets remain in `data/model/` for comparison.

The cohort command reads the MLB schedule and official filtered box scores and play feeds in `data/raw/mlb/2026/`. It identifies starters by batting-order codes 100 through 900 and sorts completed regular-season games by scheduled UTC time and game ID, keeping a resumed game once. It reconstructs observations in sides with eight complete offensive innings, compares the repeated-order substitution flags, and reconstructs the six preselected home lineups per team (games 1, 15, 30, 45, 60 and 75). The tagged-runner calculation reads the event and opportunity ledgers. It carries the last observed occupant of each batting slot at the time of the reach, applies only runner substitutions already observed, then integrates all compatible subsequent plays. It includes the incomplete-game cases only where the sampled half-inning was complete. Forecasts are conditioned on the observed reach; the subsequent realized batting or running outcomes are used only to evaluate it.

## Model specification

Let a hitter's eight-event counts be unintentional walks, hit by pitch, singles, doubles, triples, home runs, strikeouts and residual eligible nonhits. The eligible denominator is AB + BB − IBB + HBP + SF. The residual class includes some safe reaches, fielder's choices and multi-out plays. Season counts retain official credited-hitter overrides. The primary 2026 distribution is the sum of the player's 2024–25 counts and 150 turns at the 2025 league distribution, divided by his two-season eligible turns plus 150. A hitter with no history receives the league distribution. All 24 base-out states use the same vector.

The modeled runners advance jointly. A walk or HBP forces advance, a triple or HR scores incumbent runners, and the HR additionally scores its hitter. Singles use the previous-year speed quintile of the runner on second if present, otherwise the runner on first. Doubles use the runner on first if present. For each legal hit/state outcome, use the group count plus 48 times its pooled frequency, divided by group exposure plus 48. Missing speed uses the pooled movement law. Group codes 0–4 correspond to Q1–Q5. Code −1 is missing. The historical preseason cutpoints use annually ranked players with at least ten competitive runs, retaining tied speed values together.

Clean steals and caught stealings are individualized for a runner attempting second with first alone or first and third occupied and for a runner attempting third with second alone. Attempts use prior runner action opportunities in 2024 and 2025, including nonattempts. Prior log-odds standard deviations are 0.8 for the speed group and 0.95 for the runner, evaluated on the archived 221-point grid with centering to 2025 exposure. Success conditional on attempting is the 2025 base-out-state frequency. Other standalone events use the pooled physical joint movement. A runner's speed and observed activity affect future state probabilities through distinct mechanisms.

The paper's scoring environment fixes nine hitters, no substitutions, and league-average opposition. Each complete offensive inning starts empty with zero outs. A batting outcome advances the next-hitter slot. A runner action preserves the slot, even if it records the third out. The native solver composes runner-only transitions before the next batting endpoint, then propagates inning rewards and the nine next-batter probabilities. The independent Python reference enumerates 594 absolute-slot/base/outs states, solves the inning reward and ending-slot systems directly with linear algebra, and carries ending-slot probabilities forward. An empty-base zero-out neutral lineup of middle-speed hitters with no individual runner histories yields 4.428916143494 expected runs per nine complete innings.

| Eight-inning validation arm | Batting history | Advancement and standalone actions |
| --- | --- | --- |
| League (`league`) | 2025 league average | Initial pooled transitions, same profile in all slots |
| Same nine (`same_nine`) | Equal mixture of the nine single-season projections | Initial pooled transitions, exchangeable turns |
| Model 1 (`model1`) | 2025 + 150 league turns | Eight eligible outcomes, pooled Retrosheet movement, 216 active states |
| Model 2 (`model2`) | Same as Model 1 | Named runners, official-feed joint movement and speed effects on hits |
| Model 3 (`model3`) | Same as Model 1 | Model 2 plus pooled standalone actions |
| Refined pooled (`pooled`) | 2024–25 + 150 league turns | Model 3 movement and pooled stealing |
| Frozen 1.0 (`primary`) | Same two-year history | Individual attempt frequency, pooled success |
| Situational sensitivity (`situational`) | Same two-year history | Frozen 1.0 plus a league-wide terminal-state batting tilt |

The sensitivity estimates eight state features with hitter-season intercepts and ridge penalty 100. It balances each hitter's resulting state-specific forecasts to his original marginal probabilities under the same reference state distribution. It draws a batting outcome at the batting endpoint after any runner-only action.

## Interpretation and file map

- `data/model/counts_*.csv`, `groups.csv`, `decisions.csv.gz`, the two movement kernels, `standalone.csv` and `tilt.npz` are fitted inputs. These are sufficient for documented lineups, neutral interventions, alternative profiles, swaps and exhaustive ordering analyses. Parameter generation is in `analyses/model/fit.py` and `movements.py`.
- `rosters.csv` contains the 180 experimental nines with MLB identifiers and the batting positions as documented. `validation_field.csv.gz` records one observation and eight archived forecasts per eligible 2026 team side. The scoring forecast fixes the documented starters using pre-2026 player histories; actual scoring includes substitutions and game-specific opposition. The 2026 sample had already informed model selection.
- `fixed_nine.csv` contains actual-order scores, estimated mean across orders and projected BaseRuns. Each roster draws 512 distinct circular orders with a reproducible roster-hash seed and integrates all nine opening slots, giving 4,608 orders. The `baseruns_*.csv` tables map eligible events into projected Box-score components under 27 physical outs. `benchmark.py` applies the published FanGraphs team BaseRuns formula to the projected common environment, including pooled SB/CS rates for order invariance. This is a benchmark between scoring frameworks; it uses no observed same-nine scoring target.
- `tagged_cells.csv` stores cohort counts, observed scored runners and probability sums, grouped by starting base, occupied bases and outs. `heldout_doubles.csv.gz` stores labeled counts by game, occupied bases, outs and prior speed group. The latter tests immediate scoring from first on a double. `cohort.py` and `tagged.py` rebuild the underlying conditional calculation for all 50,871 reaches. Direct conditioning on the reach answers a different question from an eight-inning forecast made with pregame starters.
- `event_validation.csv` preserves ten archived results for batting-history, situational batting and stealing forecasts. The event-validation command reconstructs the 182,537-turn full-year sample, the 164,804 eligible turns in the complete halves of innings 1–8, and the 53,178-action steal risk set. It calculates the same paired 1,500-draw game bootstrap for the batting tilt and game-clustered sandwich intervals for steal decisions. Standalone action counts from 2026 are written to `build/refit/heldout_actions.csv.gz` for grading and excluded from parameter estimation.
- `historical_sides.csv` records whether anyone outside the starting nine took part in the first eight innings, for the 436 team sides in the repeated-orders cohort. The comparison selects rosters with at least two different orders, each appearing at least twice for the same team. It enumerates 109 order pairs across 59 rosters and weights each roster equally for the MAE. Only 46 of the 103 non-tied directions agree. Those retrospective observations cannot identify a causal effect of a small predicted difference.

A minimal scoring call for a new arrangement:

```python
from model.api import FrozenModel, load_rosters

model = FrozenModel()
team = load_rosters().query("team == 'LAD' and home_game == 1").sort_values("slot")
ids = team.player_id.to_numpy()
batting, speed = model.history.lineup(ids, "equal_150")
print(model.score(batting, speed, ids))
```
