"""Multi-column (matrix) additive errors against t checksum rows, and the
partial-cofactor depth/row trade-off.

Theorem 5.3 of the draft bounds a SINGLE-column fixed-coefficient affine error
    d(K) = b + sum_i M_i K_i^T        by   beta := q^-(t-1) + q^-t.
A pinned verifier checks every output column, so the evaluator may add a
matrix error D(K) in F_q^{n x m} whose columns are different affine maps.
This script checks, by exhaustive enumeration over K:

 A. the value attained by the multi-column alternating example with two known
    pool vectors (columns d_i = (K_i w) u - (K_i u) w, i = 1..m):
        m = 1 : (1 - q^-2) q^-(t-1)                      [draft, Thm 5.3]
        m = 2 : (1 - q^-2) (q^-(t-1) + q^-t)
        m = t : (1 - q^-t) (q^-(t-1) + q^-t)
 B. hill-climbing over general affine matrix errors, to see whether anything
    exceeds beta or the proven matrix bound (q/(q-1)) * beta;
 C. the partial cofactor forgery: kill rows 1..s with the degree-s cofactor
    vector and hope for the remaining t-s rows,
        Pr = prod_{i<s} (1 - q^{i-(s+1)}) * q^-(t-s).

Pure Python.  Run:  py -I elc_matrix_error_check.py [out.json]
"""
import itertools
import json
import random
import sys
import time
from fractions import Fraction


def all_vecs(q, n):
    return list(itertools.product(range(q), repeat=n))


def dot(a, b, q):
    return sum(x * y for x, y in zip(a, b)) % q


def matvec(M, x, q):
    return tuple(sum(M[i][j] * x[j] for j in range(len(x))) % q for i in range(len(M)))


def count_matrix(q, n, t, B, Ms, vecs):
    """#{K : D(K) != 0 and K D(K) = 0}, D column j = B[j] + sum_i Ms[j][i] K_i^T."""
    m = len(B)
    tabs = [[{x: matvec(Ms[j][i], x, q) for x in vecs} for i in range(t)] for j in range(m)]
    zero = (0,) * n
    total = 0
    for K in itertools.product(vecs, repeat=t):
        nonzero = False
        ok = True
        for j in range(m):
            d = list(B[j])
            for i in range(t):
                mx = tabs[j][i][K[i]]
                for l in range(n):
                    d[l] = (d[l] + mx[l]) % q
            if tuple(d) != zero:
                nonzero = True
                for r in range(t):
                    if dot(K[r], d, q):
                        ok = False
                        break
                if not ok:
                    break
        if ok and nonzero:
            total += 1
    return total


def zero_m(n):
    return [[0] * n for _ in range(n)]


def alt01(n, q):
    """u = e_0, w = e_1:  x -> (x.w) u - (x.u) w."""
    M = zero_m(n)
    M[0][1] = 1
    M[1][0] = q - 1
    return M


def structured(q, n, t, m):
    B = [(0,) * n for _ in range(m)]
    Ms = [[alt01(n, q) if i == j else zero_m(n) for i in range(t)] for j in range(m)]
    return B, Ms


def beta_count(q, n, t):
    return q ** (t * n - t) * (q + 1)


def hill(q, n, t, m, rng, restarts, steps, seed_structured=True):
    vecs = all_vecs(q, n)
    best, best_cfg = -1, None
    for r in range(restarts):
        if seed_structured and r == 0:
            B, Ms = structured(q, n, t, m)
            B = [tuple(b) for b in B]
        else:
            B = [tuple(rng.randrange(q) if rng.random() < 0.3 else 0 for _ in range(n)) for _ in range(m)]
            Ms = [[[[rng.randrange(q) if rng.random() < 0.5 else 0 for _ in range(n)] for _ in range(n)]
                   for _ in range(t)] for _ in range(m)]
        cur = count_matrix(q, n, t, B, Ms, vecs)
        for _ in range(steps):
            B2 = [list(b) for b in B]
            Ms2 = [[[row[:] for row in M] for M in col] for col in Ms]
            if rng.random() < 0.1:
                B2[rng.randrange(m)][rng.randrange(n)] = rng.randrange(q)
            else:
                Ms2[rng.randrange(m)][rng.randrange(t)][rng.randrange(n)][rng.randrange(n)] = rng.randrange(q)
            B2 = [tuple(b) for b in B2]
            c2 = count_matrix(q, n, t, B2, Ms2, vecs)
            if c2 >= cur:
                B, Ms, cur = B2, Ms2, c2
        if cur > best:
            best, best_cfg = cur, (B, Ms)
    return best, best_cfg


def det(M, q):
    n = len(M)
    if n == 1:
        return M[0][0] % q
    if n == 2:
        return (M[0][0] * M[1][1] - M[0][1] * M[1][0]) % q
    s = 0
    for j in range(n):
        minor = [row[:j] + row[j + 1:] for row in M[1:]]
        s += (-1) ** j * M[0][j] * det(minor, q)
    return s % q


def partial_cofactor_count(q, n, t, s):
    """Pool = e_0..e_s (public). d = sum_j a_j e_j with a = signed maximal minors of
    Z' = first s rows restricted to columns 0..s.  Count K with K d = 0, d != 0."""
    vecs = all_vecs(q, n)
    total = 0
    for K in itertools.product(vecs, repeat=t):
        Z = [list(K[i][: s + 1]) for i in range(s)]
        a = []
        for j in range(s + 1):
            minor = [row[:j] + row[j + 1:] for row in Z]
            a.append(((-1) ** j * det(minor, q)) % q)
        if not any(a):
            continue
        d = tuple(a) + (0,) * (n - s - 1)
        if all(dot(K[r], d, q) == 0 for r in range(t)):
            total += 1
    return total


def main():
    rng = random.Random(2026111502)
    out = {}

    # A. structured multi-column examples
    A = []
    for (q, n, t) in [(3, 2, 2), (5, 2, 2), (3, 3, 2), (3, 2, 3), (5, 2, 3), (3, 4, 2)]:
        vecs = all_vecs(q, n)
        tot = q ** (t * n)
        for m in sorted({1, 2, t}):
            if m > t:
                continue
            B, Ms = structured(q, n, t, m)
            c = count_matrix(q, n, t, B, Ms, vecs)
            beta = Fraction(1, q ** (t - 1)) + Fraction(1, q ** t)
            if m == 1:
                pred = (1 - Fraction(1, q * q)) * Fraction(1, q ** (t - 1))
            elif m == t:
                pred = (1 - Fraction(1, q ** t)) * beta
            else:
                pred = (1 - Fraction(1, q * q)) * beta
            rec = {"q": q, "n": n, "t": t, "m": m, "count": c, "total_K": tot,
                   "predicted_count": int(pred * tot), "match": Fraction(c, tot) == pred,
                   "single_column_bound_beta_count": beta_count(q, n, t),
                   "ratio_to_beta": float(Fraction(c, tot) / beta)}
            A.append(rec)
            print("A", rec, flush=True)
    out["A_structured_multicolumn"] = A

    # C. partial cofactor trade-off
    C = []
    for (q, n, t, s) in [(3, 3, 2, 1), (3, 3, 2, 2), (3, 3, 3, 1), (3, 3, 3, 2), (5, 3, 2, 2), (3, 4, 3, 3)]:
        if s + 1 > n:
            continue
        c = partial_cofactor_count(q, n, t, s)
        tot = q ** (t * n)
        pred = Fraction(1, q ** (t - s))
        for i in range(s):
            pred *= (1 - Fraction(1, q ** (s + 1 - i)))
        rec = {"q": q, "n": n, "t": t, "s": s, "count": c, "total_K": tot,
               "predicted_count": int(pred * tot), "match": Fraction(c, tot) == pred}
        C.append(rec)
        print("C", rec, flush=True)
    out["C_partial_cofactor"] = C

    # B. hill climbing over general affine matrix errors
    Bres = []
    for (q, n, t, m, restarts, steps) in [(3, 2, 2, 2, 10, 400), (3, 3, 2, 2, 8, 350), (3, 2, 3, 2, 6, 300),
                                          (3, 3, 2, 3, 5, 300), (5, 2, 2, 2, 5, 250)]:
        t0 = time.time()
        best, cfg = hill(q, n, t, m, rng, restarts, steps)
        tot = q ** (t * n)
        beta = Fraction(1, q ** (t - 1)) + Fraction(1, q ** t)
        rec = {"q": q, "n": n, "t": t, "m": m, "best_count": best, "total_K": tot,
               "beta_count": beta_count(q, n, t),
               "matrix_bound_count_q_over_qm1_beta": float(Fraction(q, q - 1) * beta * tot),
               "exceeds_beta": Fraction(best, tot) >= beta,
               "seconds": round(time.time() - t0, 1)}
        Bres.append(rec)
        print("B", rec, flush=True)
    out["B_hill_climb_matrix"] = Bres

    with open(sys.argv[1] if len(sys.argv) > 1 else "elc_matrix_error_check_result.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
