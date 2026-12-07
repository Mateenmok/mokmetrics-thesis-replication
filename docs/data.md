# Data, access, and the historical analyses

The full-source route starts from saved original provider responses. Complete game feeds, player-level provider exports and reconstructed play-by-play ledgers stay under the ignored `data/raw/` and `build/` directories. The lightweight route includes study-derived hitter counts and speed groups, selected starting lineups, game-level validation observations and fitted model outputs. Run the commands below from the repository root with its pinned Python environment.

## Source register

`data_acquisition/sources.csv.gz` identifies each input by relative destination, exact request URL, original retrieval date or UTC timestamp, and SHA-256. The digest is for the uncompressed response if the filename ends in `.gz`, or for the exact ZIP bytes for Retrosheet. The gzip packaging of a response can change without changing its contents. Inspect the register before downloading anything:

```sh
python data_acquisition/sources.py list --prefix mlb/2024/schedule
python data_acquisition/sources.py list --prefix fangraphs/
python data_acquisition/sources.py list --prefix statcast/
python data_acquisition/sources.py list --prefix retrosheet/
```

| Provider and source | Snapshot and selection | Reproduction use |
|---|---|---|
| [MLB Stats API](https://statsapi.mlb.com/api/v1/) | 2024–26 MLB regular seasons. The December 2, 2026 UTC acquisition retained 2,429, 2,430 and 2,429 unique certified-final games, respectively. The schedule specifies MLB, regular season and hydrated linescores. The individual live feeds retain official box scores, all plays, movement legs, substitutions and inning scoring using a field filter recorded in every URL. Team directories, official team batting game logs and team hitting totals were acquired November 29 UTC. | Batting-order and runner identities, PA-start and event states, scoring and games played, historical hitting counts and chronological forecasts. |
| [Retrosheet parsed plays](https://www.retrosheet.org/downloads/plays.html) | `2024plays.zip` acquired December 2, 2026 UTC and `2025plays.zip` November 22, 2026 UTC. Filter to MLB regular-season play records for the applicable study. | Independent PA-state checks and the original pooled transition law. No 2026 Retrosheet play file is required for the 2026 forecast. |
| [Baseball Savant Sprint Speed](https://baseballsavant.mlb.com/leaderboard/sprint_speed) | All teams, positions, opportunity limits set to zero, one annual player CSV per season. 2024/25 exports acquired December 5, 2026; the 2026 export November 26 UTC. Select valid speed and at least ten competitive runs, giving 566, 579 and 567 qualified MLBAM IDs. | Descriptive speed groups use the same season. Forecasts use earlier measurements. Five groups use the observed 20th, 40th, 60th and 80th percentile speeds, nearest rank, with ties assigned to the lower group. |
| [FanGraphs Advanced team batting](https://www.fangraphs.com/leaders/major-league) and [offensive BaseRuns standings](https://www.fangraphs.com/standings/pythagorean-baseruns) | Six full-precision public pages saved December 5, 2026. Team batting, all positions, MLB, both leagues, regular season, minimum zero PA, 30 teams, one season per page. The standings use that same season. | Historical team wRC+, wRC and published offensive BaseRuns. The Advanced page's G is a player-games aggregate. Use the official team games denominator, including the 161-game clubs. |

## Obtain the original inputs

Retrosheet permits reuse with attribution. The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at www.retrosheet.org. The archive notice accompanying the original data also identifies Retrosheet, 20 Sunset Rd., Newark, DE 19711. [Retrosheet notice](https://www.retrosheet.org/notice.txt)

```sh
python data_acquisition/sources.py fetch-retrosheet
```

The MLB and Statcast services have their own terms. MLB's general terms cover MLB-operated digital properties and address redistribution and automated collection. The public URLs describe the original sources. The repository supplies no license to redistribute them. Use locally held authorized copies or obtain provider access for acquisition at this scale. MLB provides a Stats API registration/contact route. FanGraphs' public pages supplied the historical team benchmarks without an account in the original study; member-only player exports from other analyses are unnecessary for these paper exhibits. Logged-in export rights and redistribution rights are separate. [MLB terms](https://www.mlb.com/official-information/terms-of-use) · [MLB Stats API registration](https://inside.mlb.com/UserRegistrationForm/?GROUP=StatsAPI) · [FanGraphs exports](https://plus.fangraphs.com/product/fangraphs-membership/)

To import saved data, arrange locally obtained source files by the names printed by `list`. A browser's "save source" or "save page, HTML only" must preserve the server HTML and the full-precision embedded data; the displayed rounded table cannot regenerate the paper exactly. For Savant, use the official CSV download. An input whose destination ends in `.gz` can be supplied uncompressed at the same path without that suffix. These examples use a local folder called `incoming/`:

```sh
python data_acquisition/sources.py import --from-directory incoming --prefix fangraphs/
python data_acquisition/sources.py import --from-directory incoming --prefix statcast/
python data_acquisition/sources.py import --from-directory incoming --prefix mlb/
python data_acquisition/sources.py verify
```

The original MLB collection requested each certified final game once by gamePk, with a single field-filtered feed per game, after deduplicating schedule entries. If your provider authorization covers programmatic collection, `python data_acquisition/sources.py fetch-authorized --prefix mlb/2024/` uses those exact recorded URLs sequentially, verifies every response before storing it and reuses verified files on restart. Select the relevant season/provider with `--prefix`. An absent license, an unavailable original response or a revised provider snapshot can prevent an exact raw rebuild. The command reports the first changed file and preserves existing data. Equivalent-looking newer data must be evaluated separately before using them as a replacement. There are no credentials, cookies or browser sessions in the repository.

## Historical pipeline

```sh
python data_acquisition/preprocess.py
python -m analyses.historical.chapters_1_2
python -m analyses.historical.chapter_3
python analyses/historical/verify.py --results build/historical
```

A limited parser check is `python data_acquisition/preprocess.py --season 2026 --limit 2`. This writes to `build/historical-sample/`, leaving the result of a complete run intact. It still needs the season's schedule and official team logs, since it validates scoring credits. Complete runs write three compressed CSVs beneath `build/historical/`:

- `plate_appearances.csv.gz`. One row per completed official PA with the hitter's actual lineup slot. The starting state is recorded before pitches and physical running actions, after any automatic placement or administrative substitution. The terminal pre-event state is retained separately. There are 549,224 rows. A PA is assigned to the correct credited batter for aggregate hitting statistics even when an inherited strike count changes the credit.
- `event_ledger.csv.gz`. One row per physical batting or running action, totaling 568,257. State ID is eight times outs plus occupied-base bits 1, 2 and 4; 24 marks three outs. The action carries official runs, all runner destinations, batting-slot identities, residual scoring in the half, and whether its inning qualifies for the first-eight/complete-inning analysis. Credited GDP, steals, caught stealing, PA and runs are reconciled to team-game logs. Three independently reviewed MLB PA-state corrections affect original 2025 source records. Exact keys, guard values and relocations are in `reviewed_corrections.json`; changed sources fail verification.
- `opportunity_ledger.csv.gz`. A batter remaining on base after a nonterminal batting play creates one opportunity, which follows the runner or his pinch-runner replacement until he scores, is retired or is stranded. Automatic extra-inning runners, the batter's own home-run score and reaches ending the half are outside this population. There are 166,607 eligible episodes and 47,002 eventual runs.

The game example in Chapter 1 uses game 747219. For Chapter 2 the event and runner ledgers supply immediate scoring by hit and base, conversion mechanism, the fraction of all runs on home runs, zero-out lone-runner scores, and opportunity counts by batting slot. RE24 uses only complete three-out half-innings one through eight in games reaching regulation length. The speed comparison standardizes each group to the same pool of season, outs and occupied bases for each hit, retaining strata with five or more observations in each group. The 95% intervals cluster on MLBAM runner ID. The RISP prediction locks shrinkage and situational weight using the 2024-to-2025 comparison before evaluating returning hitters with at least 200 prior PA in 2026. The paired 4,000-replicate interval resamples hitters. All three historical panels, count denominators and these chapter results are stored under `data/historical/` as study summaries.

For Chapter 3 the join uses season and official team identity, reconciles official games and runs with the standings, and keeps published official and reconstructed raw BaseRuns separate. Correlations and unweighted regressions treat 90 club-seasons as 90 observations. Direct errors compare a runs-per-game estimate with the observed runs-per-game value. The raw-data command writes all 90 plot coordinates to `build/historical/f3_benchmarks.csv`; the public inputs include the paper's rounded two-team comparison and aggregate agreement statistics.

## Verification scope

All 7,398 entries in the source register were matched to the researcher's locally preserved files. The complete historical pipeline was run offline against those files. The 25 rows of Chapter 2 plot coordinates and 90 rows of Chapter 3 points were compared field by field to the thesis exhibits, including pointwise speed intervals. The rebuilt PA, physical-action and runner ledgers were checked against their archived counterparts. Chapter 2's out counts, base-out visits, conversion totals, hitter-resampled RISP log-loss difference and interval, and Chapter 3's correlations and errors were checked at manuscript precision. The two Retrosheet archives were freshly downloaded and both matched the recorded hashes. The full MLB/FanGraphs/Savant collection was not repeated remotely during repository verification. The raw hashes identify the exact original snapshots used for this test.
