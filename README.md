# two-photon-antibunching

Code for the paper

> S. Li, Y. Wang, Z. Wang, and C. Guo, *Antibunching a photon pair with unitary linear optics*.

Given a pure two-photon state with amplitude matrix $C$, the code computes the exact minimum bunching $B_{\min}(C)=\delta_n(\boldsymbol{\sigma})^2/n$ from the spectral deficit of the Takagi spectrum $\boldsymbol{\sigma}$, and constructs a unitary network $U_m$, built from beam splitters and phase shifters, that attains it.

## Files

| File | Content |
| --- | --- |
| `antibunching.py` | Spectral deficit, minimum bunching, Takagi decomposition, and the construction of $W_m$ and $U_m = W_m V^\dagger$ |
| `table1.py` | Reproduces Table I and the stage timings at $n=100$ (Sec. V) |
| `repeats.py` | Repeats each Table I test for $10^3$ independent draws of $C$ |

## Usage

```bash
pip install -r requirements.txt
python table1.py
python repeats.py
```

```python
import numpy as np
from antibunching import optimal_network, bunching, min_bunching, takagi

C = ...                       # complex symmetric amplitude matrix, sum |C_ij|^2 = 1
U = optimal_network(C)        # optimal unitary network
print(bunching(C, U), min_bunching(takagi(C)[1]))
```

## Protocol of Table I

For each row, the Takagi spectrum $\boldsymbol{\sigma}$ is prescribed ($n\leq5$) or drawn at random ($n=100$: entries independent and uniform on $[0,1]$, sorted in decreasing order, normalized to $\sum_k\sigma_k^2=1$). A unitary $V$ is drawn uniformly at random from $U(n)$, and $C=V\,\mathrm{diag}(\boldsymbol{\sigma})\,V^T$. The algorithm builds $W_m$ from $\boldsymbol{\sigma}$, and $U_m=W_mV^\dagger$. Each row is a single realization with seed `0`; `repeats.py` uses seed `2026`.

Expected output of `table1.py` (Python 3.11, NumPy 2.4.2; the last digits may vary with the NumPy version and platform):

```
   n      B_min  |B-B_min|      Delta
   2    6.7e-02    2.8e-16    3.9e-16
   3    4.9e-02    1.4e-16    1.9e-16
   4    4.3e-03    7.5e-17    4.1e-16
   5    0.0e+00    8.4e-32    1.8e-16
 100    0.0e+00    3.2e-31    1.8e-16
```

Stage timings at $n=100$ on an Apple M2 Pro: building $W_m$ about 18 ms, the Takagi decomposition about 7 ms, and forming $U_m$ less than 1 ms.

## Note

`takagi` uses the singular value decomposition and assumes distinct singular values, which holds with probability one for random $C$.

## License

MIT; see `LICENSE`.
