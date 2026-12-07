"""Independent small checks against the paper's definitions and reported results."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"

def read(section, file):
    return pd.read_csv(DATA/section/file, float_precision="round_trip")

class PaperChecks(unittest.TestCase):
    def test_occupancy_denominators(self):
        d = read("historical", "f2_opportunities.csv").set_index("position")
        self.assertEqual(549224, d.pa.sum())
        self.assertEqual([14576], list(d.team_games.unique()))
        self.assertEqual(26.5, round(100*d.at[4,"risp_pa"]/d.at[4,"pa"], 1))
        self.assertEqual(4.615, round(d.at[1,"pa"]/d.at[1,"team_games"], 3))
        h = read("historical", "f2_conversion_hit.csv")
        np.testing.assert_allclose(h.pct, 100*h.scored_on_play/h.n)
        s = read("historical", "f2_conversion_speed.csv").query("outcome=='score_from_first_double'").sort_values("quintile")
        self.assertEqual(7078, s.n.sum())
        np.testing.assert_equal(np.round(100*s.adjusted.iloc[[0,-1]].to_numpy(),1), [23.9, 53.7])

    def test_scoring_and_fixed_nine(self):
        sides = read("model", "validation_field.csv.gz")
        self.assertEqual(4856, len(sides))
        observed = sides.runs
        self.assertAlmostEqual(observed.mean(), 4.0064, places=4)
        self.assertAlmostEqual(np.sqrt(((sides.primary-observed)**2).mean()), 3.1073, places=4)
        f=read("model","fixed_nine.csv")
        self.assertEqual(180, len(f))
        self.assertAlmostEqual(f.mean_9.corr(f.common_br), .9986, places=4)
        self.assertAlmostEqual((f.mean_9-f.common_br).mean(), -.1518, places=4)

    def test_positional_contrasts(self):
        d = read("lineups","positional.csv")
        for _,g in d.groupby("contrast"):
            self.assertEqual(set(g.slot), set(range(1,10)))
            np.testing.assert_allclose(g.gain_per100_turns, g.gain_162*100/(162*g.baseline_turns_9), atol=1e-9)
        p=d[d.contrast=="balanced_obp"].set_index("slot")
        self.assertEqual((p.gain_162.idxmax(),p.gain_per100_turns.idxmax()),(1,5))
        h=read("lineups","swaps.csv")
        self.assertEqual(6480,len(h))
        self.assertTrue((h.groupby("game_pk").size()==36).all())
        self.assertFalse(h.duplicated(["game_pk","early_slot","late_slot"]).any())
        large=h[h.swap_162.abs()>=1]
        self.assertEqual((2865,2749),(len(large),int((large.quality_diff_162*large.swap_162>0).sum())))

    def test_order_census_and_projection_uncertainty(self):
        opening=read("lineups","opening.csv")
        self.assertTrue((opening.n_orders==362880).all())
        self.assertEqual(30,len(opening))
        self.assertAlmostEqual(np.median(162*(opening.best_9-opening.actual_9)),3.07,places=2)
        self.assertAlmostEqual(np.median(162*(opening.best_9-opening.worst_9)),15.10,places=2)
        rosters=read("model","rosters.csv")
        sets=rosters.groupby("game_pk").player_id.agg(lambda group:tuple(sorted(group)))
        self.assertEqual((180,179),(len(sets),sets.nunique()))
        from analyses.lineups.reproduce import lower_decile
        # Ten observations give exactly one value to the worst tenth.
        self.assertAlmostEqual(lower_decile(np.arange(10)),0)
        # For 15 observations the second worst value has half weight.
        self.assertAlmostEqual(lower_decile(np.arange(15)),1/3)

if __name__ == "__main__":
    unittest.main()
