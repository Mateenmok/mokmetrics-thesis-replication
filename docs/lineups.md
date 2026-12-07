# Reproducing the lineup experiments

Paper Chapter 5 measures the value of changing one ability or exchanging two hitters. Chapter 6 scores alternative arrangements of the same nine hitters, then examines what happens when their projected batting probabilities vary. Chapter 7 interprets those results. All primary calculations use frozen lineup model 1.0.

## Start with the saved results

Run from the repository root in the environment specified in the README. Use ordinary Python with assertions enabled.

```sh
python -m analyses.lineups.reproduce
```

This offline command reads compact fitted-model outputs from `data/lineups/`. It recalculates the swap counts, strategy summaries, decision thresholds, posterior probabilities, approximation errors and opportunity totals. The four outputs are `results/lineups/checks.csv`, `strategy_summary.csv`, `decision_results.csv` and `team_decisions.csv`. Run `python reproduce.py` for the paper's exhibits. Both routes avoid the cost of rescoring millions of orders.

The calculations below start with fitted model inputs. To use inputs rebuilt from the play-by-play, follow the [data guide](data.md) and [model guide](model.md), then set `MOKMETRICS_MODEL_DATA` to the rebuilt input directory before running the same commands. These lineup analyses use Python, NumPy, pandas, and the model's C++17 solver. The posterior challenger search also compiles `analyses/lineups/nominate.cpp` with the system's `c++`.

## Chapter 5. Positional value

```sh
python -m analyses.lineups.abilities
python -m analyses.lineups.full smoke --team KC --home-game 1
python -m analyses.lineups.full swaps --all
python -m analyses.lineups.contrasts profiles
python -m analyses.lineups.contrasts swap-draws
```

- **Controlled experiments.** Nine identical league-average hitters start at middle-quintile speed and the corresponding baseline attempt activity. Each trial substitutes one profile and plays nine complete offensive innings, starting with the first batter. `abilities.py` specifies every probability transfer, checks the 117 slot effects, evaluates ten contrasts in all 24 base-out states and reproduces the four-arm interaction and equal-value comparisons. A per-100-turn gain uses the neutral lineup's expected turns at that slot. The state table values one completed event followed by the rest of that inning. The lineup totals include all later opportunities and inning carry.
- **Player swaps.** Every one of 36 pairs is exchanged on each of 180 lineup dates. The partnered orders use identical players, projected batting probabilities, opposition and game length. The checked outputs include the primary score difference, pooled-steal and situational-batting sensitivities and an ancillary comparison putting the same pair among seven neutral hitters. The sign convention is rearranged minus documented. The 3,236 eligible OBP/power or OBP/speed comparisons comprise 2,709 distinct swaps because one pair can qualify in both families.
- **Projection intervals.** `swap-draws` recomputes the original balanced sample of 180 swaps, with each position pair represented five times. The selection seed is 910036. There are 1,000 paired hitter-projection draws per lineup, keyed by player ID and seed 9170036. The 2.5th and 97.5th percentiles describe uncertainty from projected batting probabilities. Speed, attempt rates and the scoring environment are held fixed. A shorter real-data check is `python -m analyses.lineups.contrasts swap-draws --team KC --home-game 1`.

The smallest full-model check scores one documented nine. The `swaps` and `census` commands write one set of files per game beneath `results/lineups/full/`. `contrasts profiles` reads the available per-game swap files there. Use `--out` and `--ledger-dir` for separate runs or to select a different source directory.

## Chapter 6. Fixed-projection order census and construction rules

Start with one roster, then expand to the full sample if needed.

```sh
python -m analyses.lineups.full census --team KC --home-game 1
python -m analyses.lineups.contrasts cases --team KC
python -m analyses.lineups.contrasts exposure --team KC --exposure-group near
python -m analyses.lineups.full census --all
python -m tests.check_order_ledgers results/lineups/full
python -m analyses.lineups.aggregate fixed
python -m analyses.lineups.contrasts cases
python -m analyses.lineups.contrasts exposure
```

The sample contains the first, 15th, 30th, 45th, 60th and 75th 2026 home game for each club. The 180 dated lineups contain 179 distinct sets of nine players. Each player list is sorted by MLB ID for indexing. The code fixes the smallest ID at the start of each circular ordering, permutes the other eight and scores all nine possible first batters. A positional base-9 encoding checks that the resulting 362,880 rows are distinct legal assignments. Advancing through the nine innings preserves the next hitter after the third out.

Every regenerated score is a float64 expected run total over nine complete offensive innings. Differences per 162 are 162 times the nine-inning difference. Each roster produces a 40,320-by-nine NumPy score array, indices and costs for all 81 player/slot constraints, the eight named order scores and a census summary. The strategies are documented order, descending OBP, descending HR probability, descending isolated overall quality, conventional roles, optimal assignment from neutral-slot contributions, iterative best pairwise swaps and the exhaustive maximum. The opening cohort selected the neutral-slot rule as the simple comparator before the later-lineup check.

Within one run means within 1.00 expected run per 162 games, with a numerical tie allowance of 0.00000001 in that unit. Reported actual percentiles use the midpoint of ties. `cases` independently solves the best constrained order in every slot for the selected Kansas City, Houston and Colorado players, including turns and inherited runners. The Houston two-player test accounts for joint constraints. `exposure` measures the expected batting turns of each roster's three highest isolated-quality hitters over the near-best and uniform sets. Its default includes every order, requiring a separate pass through all 30 opener ledgers. `--exposure-group near` is a short check of the near-best set only.

The 65,318,400 scores occupy approximately 498 MiB before summary files. In the replication build, individual complete censuses for four real lineups took roughly 18–20 seconds each on Apple Silicon. At 20 seconds per roster a sequential run takes about one hour. Benchmark your machine on one club. Constrained posterior audits and the optional exhaustive turn-exposure pass require additional time. Independent rosters can be run in separate processes using team or game selectors and separate output locations if needed.

## Chapter 6. Projection uncertainty and placement

```sh
python -m analyses.lineups.full census --team KC --home-game 1
python -m analyses.lineups.draws --team KC --draws 1
```

This is a real replay with the paper's seeds. It uses all 32 discovery draws and 192 policy-selection draws, the first evaluation draw and a complete 362,880-order census for that draw. To reproduce the whole posterior analysis, first produce the opening ledgers, then run:

```sh
python -m analyses.lineups.full census --home-game 1
python -m analyses.lineups.draws --all
python -m analyses.lineups.aggregate posterior
```

Each Dirichlet parameter vector is the player's eight 2024 plus 2025 eligible event counts, plus 150 times the 2025 league event proportions. NumPy generators are seeded from a phase key and the MLB player ID. The discovery, training and evaluation keys are 100132, 100192 and 100512. A player retains the same sampled profile across arrangements. The initial candidate orders include the fixed-input leaders, named strategies and challengers from the discovery sample. The training phase selects an order with maximum mean scoring and an order with the best mean gain in the worst tenth of draws. Maximizing mean scoring and minimizing mean regret select the same order on a common set of candidates and draws.

Named orders receive direct deterministic evaluations on all 512 evaluation draws per club. Their gain over the documented order does not use a search maximum. Draw-specific optimality, regret and constrained placement costs use a bounded challenger search. The full command rebuilds both the unrestricted search and the wider two-round constrained search. The 69 exact audits exhaust every order on draws 0 and 4 for all 30 clubs and on draws 1, 2 and 3 for the three case-study clubs. Their exact maxima replace the search maxima on those draws. Draw 4 supplies the reserved check of one unrestricted maximum and 81 position costs per club. The other draw-specific maxima remain search estimates. Exhausting every order on all 15,360 draws would be a different procedure.

The full command writes the paired policy scores, maxima, 81 cell costs per draw, audit summaries and policy decisions to `results/lineups/posterior/<club>/`. Estimated support for changing orders requires a paired median advantage above one run per 162 and a probability of a positive advantage of at least 90%. The two aggregation commands reconstruct the cohort strategy, policy and placement tables directly from your regenerated scores in results/lineups/regenerated/. A partial cohort can be processed with --partial and a separate output directory. These are fixed-nine counterfactual model outputs. The study contains no observed season played under each hypothetical order.

## Reference files and verification scope

| Compact input | Contents |
|---|---|
| `positional.csv`, `controlled.csv`, `state_values.csv` | Controlled trial scoring, selected paired contrasts and conditional state values. |
| `swaps.csv`, `profile_transport.csv`, `swap_uncertainty.csv` | Individual swap, profile-family and representative uncertainty records. |
| `opening.csv`, `later_order_ranges.csv`, `construction.csv` | Order ranges and eight fixed strategies per date; the large per-order ledgers can be regenerated. |
| `exposure_quality.csv`, `case_exposures.csv`, `joint_constraint.csv` | Exact turn exposure and constrained placement summaries. |
| `paired_scores.npz` | Teams, named policies, all paired score draws and audited/search maxima. NumPy reads them with object loading disabled. |
| `placement_posterior.csv`, `neutral_quality.csv`, `reserved_cells.csv`, `reserved_orders.csv` | Posterior cost summaries, matched player-quality scores and error measurements on the reserved exact censuses. |
| `source_hashes.csv` | SHA-256 digests of the original result tables used to select these paper inputs. The repository inventory verifies the shipped subsets separately. |

Fresh replication work verified the complete controlled trials, all 6,480 three-specification swaps, the all-roster profile comparison, four complete fixed-input censuses, the three constrained case rosters, Kansas City's 1,000-draw selected swap interval and its first posterior evaluation draw including a full draw-specific census. The lightweight workflow checks all 15,360 saved paired posterior draws. See the [verification record](verification.md) for the independent clean-checkout tests and exact extent of the full ledger audit. The release preparation did not rerun the entire 30-team posterior search from fitted histories.
