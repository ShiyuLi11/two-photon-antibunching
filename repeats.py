"""Repeat each Table I test for 1000 independent draws of C."""
import numpy as np
from table1 import table_row, spectra

N = 1000
rows = spectra(np.random.default_rng(0))
rng = np.random.default_rng(2026)
print(f"{'n':>4} {'max |B-B_min|':>14} {'max Delta':>10}   ({N} draws each)")
for name, sigma in rows:
    errs, Ds = [], []
    for _ in range(N):
        if name == "100":           # fresh random spectrum for every draw
            s = np.sort(rng.random(100))[::-1]
            sigma = s / np.linalg.norm(s)
        _, err, Delta = table_row(sigma, rng)
        errs.append(err)
        Ds.append(Delta)
    print(f"{name:>4} {max(errs):14.1e} {max(Ds):10.1e}")
