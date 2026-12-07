"""Reproduce Table I and the n = 100 stage timings of Sec. V."""
import platform
import time
import numpy as np
from antibunching import (spectral_deficit, min_bunching, haar_unitary,
                          takagi, optimal_W)


def table_row(sigma, rng):
    """One realization: C = V diag(sigma) V^T with Haar-random V, U_m = W_m V^dag."""
    n = len(sigma)
    V = haar_unitary(n, rng)
    C = V @ np.diag(sigma) @ V.T
    Wm = optimal_W(sigma)
    Um = Wm @ V.conj().T
    d = np.diag(Um @ C @ Um.T)
    Bmin = min_bunching(sigma)
    err = abs(np.sum(np.abs(d) ** 2) - Bmin)
    Delta = np.max(np.abs(np.abs(d) - spectral_deficit(sigma) / n))   # Eq. (73)
    return Bmin, err, Delta


def spectra(rng):
    rows = [
        ("2", np.array([np.sqrt(3) / 2, 1 / 2])),
        ("3", np.sqrt([0.85, 0.10, 0.05])),
        ("4", np.sqrt([0.80, 0.10, 0.05, 0.05])),
        ("5", np.array([10, 7, 5, 4, 3]) / np.sqrt(199)),
    ]
    # n = 100: entries i.i.d. uniform on [0, 1], sorted, normalized
    s = np.sort(rng.random(100))[::-1]
    rows.append(("100", s / np.linalg.norm(s)))
    return rows


def best_ms(f, k=20):
    ts = []
    for _ in range(k):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return 1e3 * min(ts), 1e3 * np.median(ts)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = spectra(rng)
    print("Table I (one realization per row)")
    print(f"{'n':>4} {'B_min':>10} {'|B-B_min|':>10} {'Delta':>10}")
    for name, sigma in rows:
        Bmin, err, Delta = table_row(sigma, rng)
        print(f"{name:>4} {Bmin:10.1e} {err:10.1e} {Delta:10.1e}")

    # stage timings at n = 100
    sigma = rows[-1][1]
    V = haar_unitary(100, np.random.default_rng(1))
    C = V @ np.diag(sigma) @ V.T
    Vt, s = takagi(C)
    Wm = optimal_W(s)
    print(f"\nStage timings at n = 100 (best / median of 20 runs, ms)"
          f"\n  Python {platform.python_version()}, NumPy {np.__version__}, {platform.machine()}")
    print("  W_m                 %6.2f / %6.2f" % best_ms(lambda: optimal_W(s)))
    print("  Takagi decomposition %6.2f / %6.2f" % best_ms(lambda: takagi(C)))
    print("  U_m = W_m V^dagger  %6.3f / %6.3f" % best_ms(lambda: Wm @ Vt.conj().T))
