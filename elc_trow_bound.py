"""Exhaustive / randomized check of the t-row additive-evaluator bound.

Claim (Theorem "one-row refund"): for independent uniform rows K in F_q^{t x n}
and any fixed-coefficient affine error
    d(K) = b + sum_i M_i K_i^T          (b in F_q^n, M_i in F_q^{n x n}),
    Pr_K[ K d(K) = 0  and  d(K) != 0 ]  <  q^{-(t-1)} + q^{-t}.

The script checks, for small (q, n, t):
  1. the counting identity used in the proof,
         #{K : d != 0, K d = 0} = sum_{w != 0, w-b in I_w} q^{t(n-1)} / |I_w|,
     where I_w = sum_i M_i (w^perp);
  2. the bound itself, on every coefficient choice (exhaustive where feasible)
     or on random + hill-climbed choices;
  3. the value reached by the rank-2 / full-basis alternating examples.

Pure Python (no numpy).  Run:  py -I elc_trow_bound.py
"""
import itertools
import json
import random
import sys
import time


def all_vecs(q, n):
    return list(itertools.product(range(q), repeat=n))


def matvec(M, x, q):
    n = len(M)
    return tuple(sum(M[i][j] * x[j] for j in range(len(x))) % q for i in range(n))


def dot(a, b, q):
    return sum(x * y for x, y in zip(a, b)) % q


def tables(q, n, Ms, vecs):
    return [{x: matvec(M, x, q) for x in vecs} for M in Ms]


def count_accept_wrong(q, n, t, b, Ms, vecs):
    """Exhaustive count over all K of [K d(K) = 0 and d(K) != 0]."""
    tabs = tables(q, n, Ms, vecs)
    zero = (0,) * n
    wrong = 0
    for K in itertools.product(vecs, repeat=t):
        d = list(b)
        for i in range(t):
            mx = tabs[i][K[i]]
            for j in range(n):
                d[j] = (d[j] + mx[j]) % q
        if tuple(d) == zero:
            continue
        ok = True
        for r in range(t):
            if dot(K[r], d, q):
                ok = False
                break
        if ok:
            wrong += 1
    return wrong


def predicted_count(q, n, t, b, Ms, vecs):
    """Right-hand side of the counting identity."""
    tabs = tables(q, n, Ms, vecs)
    total = 0
    for w in vecs:
        if not any(w):
            continue
        perp = [x for x in vecs if dot(w, x, q) == 0]
        span = {(0,) * n}
        for i in range(t):
            imgs = {tabs[i][x] for x in perp}
            span = {tuple((s[j] + y[j]) % q for j in range(n)) for s in span for y in imgs}
        target = tuple((w[j] - b[j]) % q for j in range(n))
        if target in span:
            num = q ** (t * (n - 1))
            assert num % len(span) == 0
            total += num // len(span)
    return total


def bound_count(q, n, t):
    """q^{tn} * (q^{-(t-1)} + q^{-t}) as an integer."""
    return q ** (t * n - t) * (q + 1)


def J_matrix(n, q):
    M = [[0] * n for _ in range(n)]
    for i in range(0, n - 1, 2):
        M[i][i + 1] = 1
        M[i + 1][i] = (q - 1) % q
    return M


def zero_matrix(n):
    return [[0] * n for _ in range(n)]


def rand_matrix(n, q, rng):
    return [[rng.randrange(q) for _ in range(n)] for _ in range(n)]


def exhaustive_max(q, n, t):
    vecs = all_vecs(q, n)
    entries = list(itertools.product(range(q), repeat=n * n))
    best = -1
    best_cfg = None
    nconf = 0
    hist = {}
    for b in vecs:
        for flat in itertools.product(entries, repeat=t):
            Ms = [[list(f[i * n:(i + 1) * n]) for i in range(n)] for f in flat]
            c = count_accept_wrong(q, n, t, b, Ms, vecs)
            hist[c] = hist.get(c, 0) + 1
            nconf += 1
            if c > best:
                best = c
                best_cfg = (b, Ms)
    return best, best_cfg, nconf, hist


def hill_climb(q, n, t, rng, restarts, steps, seed_J=False):
    vecs = all_vecs(q, n)
    best = -1
    best_cfg = None
    for r in range(restarts):
        if seed_J and r == 0:
            b = (0,) * n
            Ms = [J_matrix(n, q)] + [zero_matrix(n) for _ in range(t - 1)]
        else:
            b = tuple(rng.randrange(q) for _ in range(n))
            Ms = [rand_matrix(n, q, rng) for _ in range(t)]
        cur = count_accept_wrong(q, n, t, b, Ms, vecs)
        for _ in range(steps):
            b2 = list(b)
            Ms2 = [[row[:] for row in M] for M in Ms]
            if rng.random() < 0.15:
                b2[rng.randrange(n)] = rng.randrange(q)
            else:
                Ms2[rng.randrange(t)][rng.randrange(n)][rng.randrange(n)] = rng.randrange(q)
            c2 = count_accept_wrong(q, n, t, tuple(b2), Ms2, vecs)
            if c2 >= cur:
                b, Ms, cur = tuple(b2), Ms2, c2
        if cur > best:
            best, best_cfg = cur, (b, Ms)
    return best, best_cfg


def main():
    rng = random.Random(20261115)
    out = {"claim": "Pr[K d = 0 and d != 0] < q^-(t-1) + q^-t", "cases": []}

    # 1. counting identity + bound on random instances
    ident = []
    for (q, n, t, trials) in [(3, 2, 1, 40), (3, 2, 2, 40), (3, 3, 2, 25), (3, 2, 3, 25),
                              (5, 2, 2, 25), (5, 3, 2, 6), (3, 4, 2, 6), (5, 2, 3, 6)]:
        vecs = all_vecs(q, n)
        bad_ident = 0
        bad_bound = 0
        mx = 0
        for _ in range(trials):
            mode = rng.randrange(3)
            b = tuple(rng.randrange(q) for _ in range(n)) if mode != 0 else (0,) * n
            Ms = [rand_matrix(n, q, rng) for _ in range(t)]
            if mode == 2:  # low-rank / structured
                for M in Ms:
                    for i in range(n):
                        if rng.random() < 0.5:
                            M[i] = [0] * n
            c = count_accept_wrong(q, n, t, b, Ms, vecs)
            p = predicted_count(q, n, t, b, Ms, vecs)
            if c != p:
                bad_ident += 1
            if t >= 2 and not c < bound_count(q, n, t):
                bad_bound += 1
            mx = max(mx, c)
        ident.append({"q": q, "n": n, "t": t, "trials": trials,
                      "identity_mismatches": bad_ident, "bound_violations": bad_bound,
                      "max_count_seen": mx, "bound_count": bound_count(q, n, t),
                      "total_K": q ** (t * n)})
        print("identity", ident[-1], flush=True)
    out["random_identity_checks"] = ident

    # 2. structured examples: alternating map on row 1 only
    struct = []
    for (q, n, t) in [(3, 2, 2), (5, 2, 2), (7, 2, 2), (3, 4, 2), (3, 2, 3), (5, 2, 3), (3, 3, 2), (5, 3, 2)]:
        vecs = all_vecs(q, n)
        Ms = [J_matrix(n, q)] + [zero_matrix(n) for _ in range(t - 1)]
        c = count_accept_wrong(q, n, t, (0,) * n, Ms, vecs)
        rk = 2 * (n // 2)
        expect = (q ** rk - 1) * q ** (t * n - rk - (t - 1))
        struct.append({"q": q, "n": n, "t": t, "count": c, "expected_(1-q^-rank)q^-(t-1)": expect,
                       "bound_count": bound_count(q, n, t), "total_K": q ** (t * n),
                       "match": c == expect})
        print("structured", struct[-1], flush=True)
    out["alternating_row1_examples"] = struct

    # 3. exhaustive maximum for the smallest nontrivial case
    t0 = time.time()
    best, cfg, nconf, hist = exhaustive_max(3, 2, 2)
    out["exhaustive_q3_n2_t2"] = {
        "configs": nconf, "max_count": best, "total_K": 81,
        "bound_count": bound_count(3, 2, 2),
        "argmax_b": cfg[0], "argmax_M": cfg[1],
        "histogram": {str(k): v for k, v in sorted(hist.items())},
        "seconds": round(time.time() - t0, 1),
    }
    print("exhaustive", out["exhaustive_q3_n2_t2"], flush=True)

    # 4. hill climbing on larger cases
    hc = []
    for (q, n, t, restarts, steps) in [(5, 2, 2, 12, 250), (3, 3, 2, 12, 250), (3, 2, 3, 12, 250),
                                       (7, 2, 2, 4, 120)]:
        best, cfg = hill_climb(q, n, t, rng, restarts, steps, seed_J=True)
        hc.append({"q": q, "n": n, "t": t, "best_count": best, "bound_count": bound_count(q, n, t),
                   "total_K": q ** (t * n), "below_bound": best < bound_count(q, n, t),
                   "argmax_b": cfg[0], "argmax_M": cfg[1]})
        print("hillclimb", hc[-1], flush=True)
    out["hill_climb"] = hc

    with open(sys.argv[1] if len(sys.argv) > 1 else "elc_trow_bound_result.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
