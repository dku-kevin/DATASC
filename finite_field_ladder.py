"""Finite-field simulation of the printed DataSeal verifier interpretations.

This checks algebraic acceptance patterns in 2,000 fresh instances over F_65537.
It is not an FHE implementation or an estimate of deployment success rates.
"""
import json
import random

rng = random.Random(20261115)

def matmul(X, Y, q):
    return [[sum(a * b for a, b in zip(r, c)) % q for c in zip(*Y)] for r in X]


def rowmat(v, M, q):
    return [sum(a * b for a, b in zip(v, c)) % q for c in zip(*M)]


def rand_mat(r, c, q):
    return [[rng.randrange(q) for _ in range(c)] for _ in range(r)]


# ---------- 6.1: verifier ladder ----------
def verifiers(k, alpha, vo, q, C, h, g):
    kc = rowmat(k, C, q)
    chk_golden = g == vo                       # Alg. 4: returned golden == client-held
    chk_sum = kc == h                          # Alg. 4 / App. A: k C' == h'
    chk_scal = g == [alpha * x % q for x in h]  # App. A: g' == alpha h'
    return {"alg4": chk_golden and chk_sum,
            "appA": chk_sum and chk_scal,
            "union": chk_golden and chk_sum and chk_scal}


def honest(A, w, gin, B, q):
    return matmul(A, B, q), rowmat(w, B, q), rowmat(gin, B, q)


def atk_wrongB_keep_golden(A, w, gin, B, q):   # affine, no keys
    B2 = [[(x + 1 + rng.randrange(q - 1)) % q for x in r] for r in B]
    return matmul(A, B2, q), rowmat(w, B2, q), rowmat(gin, B, q)


def atk_add_input_column(A, w, gin, B, q):     # affine: C_0 += v_1, h_0 += z_1
    C, h, g = honest(A, w, gin, B, q)
    C = [r[:] for r in C]
    for i in range(len(A)):
        C[i][0] = (C[i][0] + A[i][0]) % q
    h = h[:]
    h[0] = (h[0] + w[0]) % q
    return C, h, g


def atk_wrongB_all_rows(A, w, gin, B, q):      # affine
    B2 = [[(x + 1 + rng.randrange(q - 1)) % q for x in r] for r in B]
    return matmul(A, B2, q), rowmat(w, B2, q), rowmat(gin, B2, q)


def atk_kernel(A, w, gin, B, q):               # one multiplication level
    C, h, g = honest(A, w, gin, B, q)
    C = [r[:] for r in C]
    for i in range(len(A)):
        C[i][0] = (C[i][0] + w[1] * A[i][0] - w[0] * A[i][1]) % q
    return C, h, g


def ladder(q=65537, n=6, d=5, m=3, trials=2000):
    attacks = {"honest": honest, "wrongB_keep_golden": atk_wrongB_keep_golden,
               "add_input_column": atk_add_input_column,
               "wrongB_all_rows": atk_wrongB_all_rows, "kernel": atk_kernel}
    out = {a: {"wrong": 0, "alg4": 0, "appA": 0, "union": 0} for a in attacks}
    for _ in range(trials):
        A, B = rand_mat(n, d, q), rand_mat(d, m, q)
        k = [rng.randrange(q) for _ in range(n)]
        alpha = 1 + rng.randrange(q - 1)
        w = rowmat(k, A, q)
        gin = [alpha * x % q for x in w]
        vo = rowmat(gin, B, q)
        truth = matmul(A, B, q)
        for name, f in attacks.items():
            C, h, g = f(A, w, gin, B, q)
            wrong = C != truth
            out[name]["wrong"] += wrong
            for v, ok in verifiers(k, alpha, vo, q, C, h, g).items():
                # count "accepted" for honest, "accepted AND wrong" for attacks
                out[name][v] += ok and (wrong or name == "honest")
    return {"q": q, "shape": [n, d, m], "trials": trials, "counts": out}


if __name__ == "__main__":
    print(json.dumps(ladder(), indent=2))
