"""Algebraic counterexamples to DataSeal, published Algorithms 1 and 4.

This tests the published equations over a finite field. It does not execute
Microsoft SEAL or claim to reproduce an unavailable implementation.
Algorithms 1 and 4 label the final two rows inconsistently, so verify()
uses the intended assignment that accepts honest encoded results.
"""

from random import Random

P = 65537


def matmul(a, b):
    return [
        [sum(x * y for x, y in zip(row, col)) % P for col in zip(*b)]
        for row in a
    ]


def rowmul(k, a):
    return [sum(x * y for x, y in zip(k, col)) % P for col in zip(*a)]


def verify(c, v1, v2, k, golden):
    # Intended Algorithm 4: v1 is checksum, v2 is golden.
    return v2 == golden and rowmul(k, c) == v1


def check_literal_row_order():
    # Algorithm 1 appends checksum then golden; Algorithm 4 calls the *last*
    # row v1 and the second-last row v2, so its literal checks reject this
    # ordinary honest output.
    a = [[1, 2], [3, 4]]
    b = [[5], [6]]
    k = [7, 11]
    alpha = 13
    c = matmul(a, b)
    h = rowmul(k, c)
    g = [alpha * x % P for x in h]
    assert c == [[17], [39]] and h == [548] and g == [7124]
    literal_v1, literal_v2 = g, h
    assert not (literal_v2 == g and rowmul(k, c) == literal_v1)
    assert verify(c, h, g, k, g)


def forge(c, v1, v2, scale):
    # The server needs only the honest encrypted output rows. The same
    # ciphertext/plaintext scalar operation can be applied before decryption.
    return (
        [[scale * x % P for x in row] for row in c],
        [scale * x % P for x in v1],
        v2[:],
    )


def forge_nullspace(c, v1, v2):
    """Derive a nonzero checksum-kernel error from encrypted output alone.

    The server can homomorphically evaluate each multiply/add below. It does
    not use the secret vector, alpha, or a decryption oracle.
    """
    forged = [row[:] for row in c]
    for i in range(len(c)):
        delta = (v1[1] * c[i][0] - v1[0] * c[i][1]) % P
        forged[i][0] = (forged[i][0] + delta) % P
    return forged, v1[:], v2[:]


def verify_strong(c, v1, v2, k, alpha, golden):
    # A natural repair to Algorithm 4 adds the currently absent relation.
    return verify(c, v1, v2, k, golden) and v2 == [alpha * x % P for x in v1]


def trial(rng):
    a = [[rng.randrange(P) for _ in range(3)] for _ in range(3)]
    b = [[rng.randrange(P) for _ in range(3)] for _ in range(3)]
    k = [rng.randrange(P) for _ in range(3)]
    alpha = rng.randrange(1, P)
    c = matmul(a, b)
    v1 = rowmul(k, c)
    golden = [alpha * x % P for x in v1]
    assert verify(c, v1, golden, k, golden)

    forged_c, forged_v1, forged_v2 = forge(c, v1, golden, 0)
    assert forged_c != c
    assert verify(forged_c, forged_v1, forged_v2, k, golden)
    # A missing relation is exactly what distinguishes the forgery.
    assert forged_v2 != [alpha * x % P for x in forged_v1] or golden == [0] * 3

    kernel_c, kernel_v1, kernel_v2 = forge_nullspace(c, v1, golden)
    assert kernel_c != c
    assert verify_strong(kernel_c, kernel_v1, kernel_v2, k, alpha, golden)
    return a, b, c, golden, forged_c, kernel_c


if __name__ == "__main__":
    check_literal_row_order()
    rng = Random(20261114)
    first = trial(rng)
    for _ in range(99):
        trial(rng)
    print("100/100 trials: zeroed output accepted by Algorithm 4")
    print("100/100 trials: kernel forgery accepted even with alpha relation added")
    print("Literal Algorithm 1/4 row labels reject a concrete honest output")
    print("A =", first[0])
    print("B =", first[1])
    print("A*B =", first[2])
    print("retained golden row =", first[3])
    print("accepted forged output =", first[4])
    print("accepted kernel-forged output =", first[5])
