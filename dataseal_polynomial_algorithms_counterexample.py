"""Counterexample to printed DataSeal Algorithms 3 and 6 (IEEE S&P 2025).

This models one matrix column over F_65537. It is a check of the printed
equations, not of the authors' unavailable implementation.
"""

import json

Q = 65537
POWER = 2
KEY = 7


def product(xs):
    out = 1
    for x in xs:
        out = out * x % Q
    return out


def encode_algorithm_3(column):
    tag_input = KEY * product(column) % Q
    golden = pow(tag_input, POWER, Q)
    return tag_input, golden


def verify_algorithm_6(plain_result, returned_tag, input_column, golden):
    # The printed verifier never references plain_result.
    del plain_result
    return (returned_tag == golden and
            returned_tag == pow(KEY, POWER, Q) * product(input_column) % Q)


def verify_natural_correction(plain_result, returned_tag, golden):
    # Hypothetical correction: compare against the output-column product.
    return (returned_tag == golden and
            returned_tag == pow(KEY, POWER, Q) * product(plain_result) % Q)


def case(column):
    tag_input, golden = encode_algorithm_3(column)
    honest_result = [pow(x, POWER, Q) for x in column]
    honest_returned_tag = pow(tag_input, POWER, Q)
    forged_result = [0 for _ in column]
    permuted_result = honest_result[::-1]
    return {
        "input": column,
        "input_product": product(column),
        "honest_result": honest_result,
        "forged_result": forged_result,
        "permuted_result": permuted_result,
        "golden": golden,
        "returned_tag": honest_returned_tag,
        "printed_third_check_value": pow(KEY, POWER, Q) * product(column) % Q,
        "honest_accepted": verify_algorithm_6(honest_result, honest_returned_tag, column, golden),
        "forgery_accepted": verify_algorithm_6(forged_result, honest_returned_tag, column, golden),
        "natural_correction_honest_accepted": verify_natural_correction(
            honest_result, honest_returned_tag, golden),
        "natural_correction_permutation_accepted": verify_natural_correction(
            permuted_result, honest_returned_tag, golden),
    }


if __name__ == "__main__":
    special = case([2, pow(2, -1, Q)])  # product is 1.
    generic = case([2, 3])  # product is 6, with 6^2 != 6.
    assert special["honest_result"] != special["forged_result"]
    assert special["honest_accepted"] and special["forgery_accepted"]
    assert not generic["honest_accepted"]
    assert not generic["forgery_accepted"]
    assert generic["honest_result"] != generic["permuted_result"]
    assert generic["natural_correction_honest_accepted"]
    assert generic["natural_correction_permutation_accepted"]
    print(json.dumps({"modulus": Q, "power": POWER, "key": KEY,
                      "special_input": special, "generic_input": generic}, indent=2))
