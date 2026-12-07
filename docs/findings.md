# Findings in the paper

All modeled season differences below are expected team runs over 162 repetitions of nine complete offensive innings. Observed team-seasons use their actual games. A roster comparison changes the nine players. An order comparison keeps those players fixed.

| Paper chapter | Quantity | Result | Interpretation |
|---|---|---:|---|
| 2 | Batting-created baserunners who eventually scored | 47,002 of 166,607 (28.2%) | A home-run hitter's own run is outside this denominator. |
| 2 | Scored from first immediately on a double, adjusted for situation | 23.9% slowest speed quintile, 53.7% fastest | The same hit can produce different runner movements. |
| 3 | Pearson correlation with actual team runs per game, 90 club-seasons | .846 for wRC+, .954 for published offensive BaseRuns | The benchmarks summarize events that already occurred. |
| 4 | Projected order-averaged model scoring and order-independent BaseRuns across 180 lineup dates | 4.48377 and 4.63559 per nine, correlation .9986 | High agreement about relative roster strength coexists with an absolute scoring offset. |
| 4 | Eight-inning game-level forecast error, 4,856 team sides | RMSE 3.1073 for frozen 1.0, 3.1097 for the league baseline | A small aggregate bias does not establish individual game accuracy. |
| 4, 7 | Predicted and observed direction for two historical orders of the same nine | 46 of 103 non-tied comparisons | Directional discrimination was weak. Managers chose the orders, and many sides used substitutes. |
| 5 | Neutral lineup, modeled OBP .314041 | 4.428916 expected runs per nine | The position experiment starts afresh from nine identical hitters each time. |
| 5 | +.010 balanced modeled OBP | 5.341 runs at leadoff per 162; .7386 runs per 100 baseline turns when fifth | Frequency and value per opportunity favor different slots. |
| 5, 7 | More productive hitter favored earlier among swaps worth at least one run per 162 | 2,749 of 2,865, from 6,480 tested swaps | Both offensive quality and the threshold are defined under fixed model inputs. |
| 5 | Material teammate reversals | 6 of 6,480 | Changing the seven surrounding hitters reversed direction with at least one run at stake in both settings. |
| 6 | Exact order census | 362,880 orders per date × 180 dates = 65,318,400 | One set of nine recurred. There were 179 distinct rosters. |
| 6 | Median best-to-worst span and best-minus-documented gap, 30 home openers | 15.10 and 3.07 runs per 162 | The gap from the order actually used is smaller than the full range. |
| 6 | Simple assignment using neutral teammates, 150 later lineups | +3.22 over documented; 0.73 below the best, on average | Assigned order and maximum are scored for the same nine. |
| 6 | Fixed-input winner under paired hitter-projection draws | 90.5% beat documented; 23.1% within one run of best found; 1.7% tied for best found | The three criteria answer different decision questions. Unrestricted draw maxima were searched, with 69 exact audits. |
| 6, 7 | Mean-selected alternative passed both decision thresholds | 19 of 30 opening lineups | Median gain above one run, with positive gain in at least 90% of evaluation draws. |

The positional effects are substitution-specific. For example, increasing home-run probability at the expense of singles differs from improving a hitter's overall OBP. The frozen scorer uses player histories available before 2026. Validation data were examined during development. Numerical reproducibility of its rankings is stronger than the evidence that a narrow order advantage would be realized in games.
