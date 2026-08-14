"""
Check 10: learnable shell radii for multi-shell hyperoctahedron
(Idea A from phc_sota_ideas §III.A).

Claim: κ можно вычислять из блоков (A×A) без построения полной матрицы,
дифференцируется по радиусам s_a, оптимизируется координатным спуском.
"""
from __future__ import annotations
import math
import time
import numpy as np


def phi_TPS(r):
    return r * r * math.log(r) if r > 0 else 0.0


def block_M_odd(shell_radii, phi_s):
    A = len(shell_radii)
    M = np.zeros((A, A))
    for a in range(A):
        for b in range(A):
            sa, sb = shell_radii[a], shell_radii[b]
            M[a, b] = phi_s(abs(sa - sb)) - phi_s(sa + sb)
    return M


def block_M_even(shell_radii, phi_s):
    A = len(shell_radii)
    M = np.zeros((A, A))
    for a in range(A):
        for b in range(A):
            sa, sb = shell_radii[a], shell_radii[b]
            M[a, b] = (phi_s(abs(sa - sb)) + phi_s(sa + sb)
                       - 2 * phi_s(math.sqrt(sa * sa + sb * sb)))
    return M


def block_T(n, shell_radii, phi_s):
    """Small (A+1)×(A+1) apex + radial block."""
    A = len(shell_radii)
    T = np.zeros((A + 1, A + 1))
    # T[0, 0] = phi(0)
    T[0, 0] = phi_s(0.0)
    for a in range(A):
        # apex-to-shell block: sum over 2n shell nodes at distance s_a
        # apex node = e_0 (norm 1);  radial vec of shell a with 2n nodes,
        # normalized: v_a = (1/sqrt(2n)) sum of 2n unit vectors at radius s_a.
        # <apex, K v_a> = (1/sqrt(2n)) sum <apex, K e_shell> = sqrt(2n) phi(s_a)
        T[0, a + 1] = math.sqrt(2 * n) * phi_s(shell_radii[a])
        T[a + 1, 0] = T[0, a + 1]
    for a in range(A):
        for b in range(A):
            sa, sb = shell_radii[a], shell_radii[b]
            # Radial block: <v_a, K v_b>
            # v_a corresponds to sum over shell a divided by sqrt(2n).
            # Each pair of shell-a and shell-b nodes contributes phi(|c_a - c_b|).
            # Same axis (self): phi(|s_a - s_b|) + phi(s_a + s_b), 2 same-axis pairs per axis
            # Different axis (n-1 of them per axis): 2*(n-1) pairs at distance sqrt(sa² + sb²)
            # Total per unit i: 2 same-axis contrib (positive s_a, positive s_b + neg neg)
            # Simpler: build explicitly using formula, cross-check with direct
            same_axis = phi_s(abs(sa - sb)) + phi_s(sa + sb)
            diff_axis = 2 * (n - 1) * phi_s(math.sqrt(sa * sa + sb * sb))
            # For n axes, each shell has 2 nodes per axis. Radial vec: (1/sqrt(2n)) sum.
            # <v_a, K v_b> = (1 / (2n)) * sum_{i,j} K(c_{a,i}, c_{b,j})
            # For n axes:
            #   same axis (n): 2 pairs at ±s_a, ±s_b -> both K(s_a, s_b) and K(s_a, -s_b) etc.
            #   K((s_a, 0..), (s_b, 0..)) = phi(|s_a - s_b|)
            #   K((s_a, 0..), (-s_b, 0..)) = phi(s_a + s_b)
            #   K((-s_a, 0..), (s_b, 0..)) = phi(s_a + s_b)
            #   K((-s_a, 0..), (-s_b, 0..)) = phi(|s_a - s_b|)
            #   Sum per axis = 2*phi(|s_a-s_b|) + 2*phi(s_a+s_b)
            #   Over n axes: n * (2*phi(|s_a-s_b|) + 2*phi(s_a+s_b))
            # Different axis (n choose 2 * 2 orderings):
            #   K((s_a, 0..), (0, s_b, 0..)) = phi(sqrt(s_a² + s_b²))
            #   All 4 sign combos give same value.
            #   Per unordered axis pair: 4 * phi(sqrt(sa² + sb²))
            #   Number of ordered axis pairs (i ≠ j): n*(n-1)
            #   Total: n*(n-1) * 4 * phi(sqrt(sa² + sb²)) / 2 (undouble ordered->unordered)
            #   Actually ordered pairs (i, j) with i ≠ j give n*(n-1) contributions,
            #   each of 4*phi(sqrt(...)) — no wait, each ordered pair (i, j) contributes
            #   sum over sign of both = 4 * phi(sqrt(sa² + sb²)).
            #   So total = n*(n-1) * 4 * phi(sqrt(sa² + sb²)) / 2 = 2*n*(n-1) * phi(...)
            # Actually easier: total sum = n * same_axis + n*(n-1) * (4 * phi_cross)
            phi_cross = phi_s(math.sqrt(sa * sa + sb * sb))
            per_axis_sum = 2 * phi_s(abs(sa - sb)) + 2 * phi_s(sa + sb)
            total_sum = n * per_axis_sum + n * (n - 1) * 4 * phi_cross
            T[a + 1, b + 1] = total_sum / (2 * n)
    return T


def spectrum_from_blocks(n, shell_radii, phi_s):
    """Full spectrum via block decomposition (block-diagonal in basis)."""
    eig_odd = np.linalg.eigvalsh(block_M_odd(shell_radii, phi_s))
    eig_even = np.linalg.eigvalsh(block_M_even(shell_radii, phi_s))
    eig_T = np.linalg.eigvalsh(block_T(n, shell_radii, phi_s))
    spec = np.concatenate([
        np.tile(eig_odd, n),
        np.tile(eig_even, n - 1) if n >= 2 else np.array([]),
        eig_T,
    ])
    return np.sort(spec)


def build_full_K(n, shell_radii, phi_s):
    A = len(shell_radii)
    N = 2 * n * A + 1
    C = np.zeros((N, n))
    idx = 1
    for s in shell_radii:
        for i in range(n):
            C[idx, i] = s
            C[idx + 1, i] = -s
            idx += 2
    r = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1)
    K = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            K[i, j] = phi_s(r[i, j])
    return K


def kappa_from_blocks(n, shell_radii, phi_s):
    spec = spectrum_from_blocks(n, shell_radii, phi_s)
    # ignore zeros (quotient); take min positive magnitude
    abs_spec = np.abs(spec)
    abs_spec = abs_spec[abs_spec > 1e-12]
    if len(abs_spec) == 0:
        return float("inf")
    return float(abs_spec.max() / abs_spec.min())


def main():
    print("=" * 90)
    print("Test 10: learnable shell radii, κ via blocks")
    print("=" * 90)

    phi_s = phi_TPS

    # 1. Verify block spectrum ≡ full spectrum
    print("\nStep 1: verify block spectrum == full spectrum")
    print(f"{'n':>4} {'A':>3} {'radii':>25} {'||spec_full - spec_blocks||':>30}")
    for n in [5, 10, 20]:
        for A in [2, 4, 8]:
            radii = list(np.linspace(0.5, 2.5, A))
            spec_blocks = spectrum_from_blocks(n, radii, phi_s)
            K = build_full_K(n, radii, phi_s)
            spec_full = np.sort(np.linalg.eigvalsh(K))
            diff = float(np.max(np.abs(spec_full - spec_blocks)))
            print(f"{n:>4} {A:>3} {str([round(x, 2) for x in radii]):>25}"
                  f" {diff:>30.3e}")

    # 2. Coordinate descent on κ
    print("\nStep 2: coordinate descent on κ")
    print(f"{'n':>4} {'A':>3} {'init κ':>10} {'final κ':>10} {'speedup':>10} {'time_s':>10}")
    for n, A in [(10, 4), (20, 4), (20, 8), (100, 8)]:
        radii = list(np.linspace(0.5, 2.5, A))
        kappa_init = kappa_from_blocks(n, radii, phi_s)
        t0 = time.perf_counter()
        for step in range(30):
            improved = False
            for i in range(A):
                for delta in [-0.1, -0.05, 0.05, 0.1]:
                    r2 = list(radii)
                    r2[i] = max(0.05, r2[i] + delta)
                    k = kappa_from_blocks(n, r2, phi_s)
                    if k < kappa_from_blocks(n, radii, phi_s) - 1e-8:
                        radii = r2
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        t_opt = time.perf_counter() - t0
        kappa_final = kappa_from_blocks(n, radii, phi_s)
        print(f"{n:>4} {A:>3} {kappa_init:>10.2f} {kappa_final:>10.2f}"
              f" {kappa_init / kappa_final:>10.2f}x {t_opt:>10.3f}")
        print(f"          final radii: {[round(x, 3) for x in radii]}")


if __name__ == "__main__":
    main()
