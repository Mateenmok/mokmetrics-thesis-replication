"""Independent frozen-score, probability-conservation and inning-continuity tests."""
import numpy as np

from model.api import FrozenModel, baseline_probabilities, load_rosters
from model.reference import Reference


def main():
    fm = FrozenModel()
    ref = Reference()
    p0 = baseline_probabilities()
    np.testing.assert_allclose(p0.sum(), 1., atol=1e-14, rtol=0)
    assert np.isclose(p0[:6].sum(), .31404, atol=5e-6)
    ids0 = -np.arange(1,10)
    groups0 = np.full(9,2,dtype=np.int32)
    neutral = fm.score(np.tile(p0,(9,1)),groups0,ids0)
    np.testing.assert_allclose(neutral,4.428916143494169,atol=2e-11,rtol=0)
    print(f"Neutral nine-inning score {neutral:.12f}")
    roster=load_rosters().query("team=='LAD' and home_game==1").sort_values('slot')
    ids=roster.player_id.to_numpy()
    p,g=fm.history.lineup(ids,'equal_150')
    rates=fm.law.probabilities(ids,g,'individual_attempt')
    for h in [8,9]:
        actual=fm.orientations(p,g,ids,h)
        reference=ref.solve(p,g,rates,h)
        np.testing.assert_allclose(actual[0],reference['runs'],atol=2e-11,rtol=0)
        starts=np.eye(9);expectation=np.zeros(9)
        for _ in range(h):
            expectation+=starts@reference['inning_runs']
            starts=starts@reference['end_slots']
        np.testing.assert_allclose(actual,expectation,atol=2e-11,rtol=0)
        assert reference['carry_error']<1e-12 and reference['residual']<1e-12
        assert reference['runner_only_endings']>0
        print(f"{h} innings: all nine opening orientations agree with independent absolute-ID solve.")
    law=ref.law
    ends=~law.live
    np.testing.assert_array_equal(law.nextslot[ends],(law.due[ends]+law.bat[ends])%9)
    print("Third-out runner actions retain the batter due; completed batting events advance the order.")


if __name__=='__main__':
    main()
