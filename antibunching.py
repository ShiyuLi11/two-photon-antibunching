"""Minimum bunching of a photon pair and an optimal unitary network.

Implements the results of S. Li, Y. Wang, Z. Wang, and C. Guo,
"Antibunching a photon pair with unitary linear optics".

Conventions (as in the paper):
  input state   |psi_in> = (1/sqrt 2) sum_ij C_ij a_i^dag a_j^dag |0>,  C = C^T,
  output matrix C' = U C U^T,  same-mode amplitudes d_i = C'_ii,
  bunching      B(U) = sum_i |d_i|^2,
  Takagi        C = V diag(sigma) V^T,  sigma_1 >= ... >= sigma_n >= 0.
"""
import numpy as np


def spectral_deficit(sigma):
    """Spectral deficit delta_n(sigma), Eq. (31)."""
    sigma = np.asarray(sigma, dtype=float)
    n = len(sigma)
    if n == 2:
        return sigma[0] - sigma[1]
    if n == 3:
        return abs(sigma[0] - sigma[1] - sigma[2])
    return max(0.0, sigma[0] - np.sum(sigma[1:]))


def min_bunching(sigma):
    """Exact minimum bunching B_min = delta_n^2 / n, Eq. (30)."""
    return spectral_deficit(sigma) ** 2 / len(sigma)


def bunching(C, U):
    """Bunching probability B(U) = sum_i |(U C U^T)_ii|^2."""
    return float(np.sum(np.abs(np.diag(U @ C @ U.T)) ** 2))


def haar_unitary(n, rng):
    """Unitary drawn uniformly at random (Haar measure) from U(n)."""
    X = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def takagi(C):
    """Takagi decomposition C = V diag(sigma) V^T of a complex symmetric C.

    Uses the singular value decomposition; valid when the singular values
    are distinct, which holds with probability one for random C.
    """
    X, sigma, Yh = np.linalg.svd(C)
    phases = np.diag(X.conj().T @ Yh.T)      # X = conj(Y) diag(conj(phases))
    return X * np.sqrt(phases), sigma


def optimal_W(sigma, eps=1e-12):
    """Unitary W_m that attains B_min for the diagonal input diag(sigma).

    sigma must be sorted, sigma_1 >= ... >= sigma_n >= 0 (Sec. V and Appendix C).
    """
    sigma = np.asarray(sigma, dtype=float)
    n = len(sigma)
    t = spectral_deficit(sigma) / n

    def embed(A, ind):
        Q = np.eye(n, dtype=complex)
        Q[np.ix_(ind, ind)] = A
        return Q

    H2 = np.array([[1, 1], [-1, 1]], dtype=complex) / np.sqrt(2)

    if n == 2:
        return H2 @ np.diag([1, 1j])

    if n == 3:
        lam = np.array([sigma[0], -sigma[1], -sigma[2]])
        if np.sum(lam) < 0:
            lam *= -1
        D = np.diag([1 if x >= 0 else 1j for x in lam])
        c = np.sqrt(abs(t - lam[1]) / abs(lam[0] - lam[1]))
        s = np.sqrt(abs(t - lam[0]) / abs(lam[0] - lam[1]))
        R12 = np.array([[c, s], [-s, c]], dtype=complex)
        return embed(H2, [1, 2]) @ embed(R12, [0, 1]) @ D

    # n >= 4: rotations R_n, ..., R_5 reduce to four modes
    W = np.eye(n, dtype=complex)
    r = sigma.copy()
    active = list(range(n))
    for _ in range(n, 4, -1):
        order = sorted(active, key=lambda j: r[j], reverse=True)
        i, j = order[0], order[-1]
        a, b = r[i], r[j]
        R = np.array([[np.sqrt(b + t), 1j * np.sqrt(a - t)],
                      [-np.sqrt(a - t), 1j * np.sqrt(b + t)]], dtype=complex) / np.sqrt(a + b)
        W = embed(R, [i, j]) @ W
        r[j] = a - b - t
        active.remove(i)

    # remaining four modes, ordered r1 >= r2 >= r3 >= r4
    active = sorted(active, key=lambda j: r[j], reverse=True)
    rr = r[active]
    # t is exactly 0.0 in the admissible case, so branch on t > 0
    if t > 0:
        phi = np.array([0, np.pi, np.pi, np.pi])
    elif rr[0] < eps:
        phi = np.zeros(4)
    else:
        # at the boundary sigma_1 = sum(rest) the argument is -1; clip rounding
        x = ((rr[2] + rr[3]) ** 2 - rr[0] ** 2 - rr[1] ** 2) / (2 * rr[0] * rr[1])
        theta = np.arccos(np.clip(x, -1.0, 1.0))
        gamma = np.angle(rr[0] + rr[1] * np.exp(1j * theta))
        phi = np.array([-gamma, theta - gamma, np.pi, np.pi])
    H4 = np.array([[1, 1, 1, 1],
                   [1, -1, 1, -1],
                   [1, 1, -1, -1],
                   [1, -1, -1, 1]], dtype=complex) / 2
    return embed(H4, active) @ embed(np.diag(np.exp(1j * phi / 2)), active) @ W


def optimal_network(C):
    """Optimal network U_m = W_m V^dagger for a general amplitude matrix C."""
    V, sigma = takagi(C)
    return optimal_W(sigma) @ V.conj().T
