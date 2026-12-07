"""Replay the paper's 72 Monte Carlo checks against the initial exact Markov chain."""
import csv
import ctypes
import hashlib
import itertools
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from model.core import M2_OUTCOME_NAMES
from model.paths import NATIVE_CACHE, ROOT
from model.profiles import History
from model.stage1 import load_kernel, score_order


def anonymous_destinations(mask, branch):
    """Assign anonymous survivors consistently with the aggregate Stage 1 transition."""
    origins = [0] + [base for base in (1, 2, 3) if mask & (1 << (base - 1))]
    targets = [base for base in (1, 2, 3) if branch.bases_after & (1 << (base - 1))]
    targets += [4] * branch.runs
    for movers in itertools.combinations(origins, len(targets)):
        if all(start <= end for start, end in zip(movers, targets)):
            dest = [0] * 4
            for start, end in zip(movers, targets):
                dest[start] = end
            return dest
    raise ValueError((mask, branch))


def branch_tables(kernel):
    width = max(map(len, kernel.all_rows.values()))
    cdf = np.ones((8, 24, 6, width))
    codes = np.zeros((*cdf.shape, 6), dtype=np.int8)
    # The parity experiment uses pooled movement (group zero) throughout.
    for (event, outs, mask), branches in kernel.all_rows.items():
        idx = M2_OUTCOME_NAMES.index(event), 8 * outs + mask, 0
        weights = np.cumsum([b.probability for b in branches])
        np.testing.assert_allclose(weights[-1], 1, atol=1e-12, rtol=0)
        weights[-1] = 1
        cdf[idx][:len(branches)] = weights
        for j, b in enumerate(branches):
            codes[idx][j] = [b.outs_after, b.runs, *anonymous_destinations(mask, b)]
    return cdf, codes


def sampler():
    source = Path(__file__).with_suffix('.cpp')
    binary = NATIVE_CACHE / ('parity-' + hashlib.sha256(source.read_bytes()).hexdigest()[:16] + '.so')
    if not binary.exists():
        with tempfile.TemporaryDirectory(dir=NATIVE_CACHE) as directory:
            artifact = Path(directory) / 'parity.so'
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O3', '-shared',
                            '-fPIC', str(source), '-o', str(artifact)], check=True)
            os.replace(artifact, binary)
    run = ctypes.CDLL(str(binary)).sample_games
    p, i, u = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
    run.argtypes = [p, p, i, p, p, p, i, i, u, u, p, p, p]
    run.restype = i
    return run


def main():
    n = 120_000
    history = History()
    # The roster register is study design, so is shared with raw-refitted kernels.
    rosters = pd.read_csv(ROOT / 'data/model/rosters.csv')
    def opening(team):
        ids = rosters.query('team == @team and home_game == 1').sort_values('slot').player_id
        assert len(ids) == 9
        return history.probabilities(ids)
    lad = opening('LAD')
    swapped = lad.copy()
    swapped[[0, 3]] = lad[[3, 0]]
    settings = [('LAD A', lad), ('LAD B', swapped),
                ('League neutral', np.tile(history.league, (9, 1))), ('KC A', opening('KC'))]
    kernel = load_kernel()
    cdf, codes = branch_tables(kernel)
    run = sampler()
    names = ['runs', 'turns', 'leadoff_turns', 'risp_turns', 'empty_zero_turns', 'zero_out_turns']
    rows = []
    for j, (name, probabilities) in enumerate(settings):
        exact = score_order(probabilities, kernel)
        for innings in (1, 8, 9):
            seed = 2012126 + j * 53 + innings * 7
            groups = np.full(9, -1, dtype=np.int8)
            correction = np.zeros((innings, 24, 9, 2, 6))
            games = np.zeros((n, 7))
            visits = np.zeros((24, 9), dtype=np.uint64)
            attribution = np.zeros((9, 2))
            inputs = [probabilities.cumsum(axis=1), groups, cdf.shape[-1], cdf, codes,
                      correction, innings, n, seed, 0, games, visits, attribution]
            status = run(*(v.ctypes.data if isinstance(v, np.ndarray) else v for v in inputs))
            assert status == 0 and visits.sum() == games[:, 1].sum() and not games[:, 6].any()
            sol = exact[innings]
            v = sol.visits
            target = [sol.runs, v.sum(), v[0].sum(), v[:, :, 2:].sum(), v[:, 0, 0].sum(), v[:, 0].sum()]
            for col, reference in enumerate(target):
                simulated = games[:, col].mean()
                se = games[:, col].std(ddof=1) / np.sqrt(n)
                rows.append((name, innings, names[col], reference, simulated, se, (simulated-reference)/se))
    largest = max(abs(r[-1]) for r in rows)
    np.testing.assert_allclose(largest, 2.562765113067391, rtol=0, atol=1e-7)
    out = ROOT / 'build/ch4/parity.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['lineup','innings','measure','exact','simulated','standard_error','z'])
        writer.writerows(rows)
    print(f'{len(rows)} parity checks across 1,440,000 simulated games. Maximum |z| = {largest:.8f}.')


if __name__ == '__main__':
    main()
