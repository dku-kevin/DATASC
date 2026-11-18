"""Check the saved, public result records against key manuscript numbers."""

import json
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parent / "results"


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def close(actual, expected, tolerance=0.001):
    assert abs(actual - expected) <= tolerance, (actual, expected)


ladder = load("finite_field_ladder.json")
assert ladder["trials"] == 2000
assert ladder["counts"]["kernel"]["union"] == 2000
assert ladder["counts"]["wrongB_keep_golden"]["union"] == 0

trow = load("elc_trow_bound_result.json")
assert all(x["identity_mismatches"] == x["bound_violations"] == 0
           for x in trow["random_identity_checks"])
matrix = load("elc_matrix_error_check_result.json")
assert all(x["match"] for x in matrix["A_structured_multicolumn"])

dense = load("dense64_15_runs.json")
assert len(dense) == 15 and all(x["acceptedIncorrect"] for x in dense)
assert len({x["machine"] for x in dense}) == 5
close(median(x["honestEvalMs"] for x in dense), 12471.069)
close(median(x["forgeMs"] for x in dense), 3.371)
assert min(x["minimumOutputNoiseBits"] for x in dense) == 121

kernel = load("input_kernel_18_runs.json")
assert len(kernel) == 18 and all(x["acceptedIncorrectResult"] for x in kernel)
assert all(x["nonzeroErrorCount"] == x["rows"] for x in kernel)
close(median(x["attackMs"] for x in kernel if x["rows"] == 128), 399.169)

linear = load("dataseal_linear_mnist_bgv_n8192_20261115.json")
assert linear["allChecksAccepted"] and linear["forgeryDecryptsAsIntended"]
assert (linear["changedAmongEligible"], linear["eligibleCorrect"]) == (7, 54)

quadratic = load("dataseal_reencoded_chain_bgv_n8192_20261115.json")
assert quadratic["correctToChanged"] == 22 and quadratic["honestCorrect"] == 60

lenet = load("dataseal_lenet_reencoded_chain_bgv_n8192_20261115.json")
assert lenet["allDownstreamEncryptedOperationsVerified"]
assert (lenet["honestPrediction"], lenet["forgedPrediction"]) == (7, 5)

for name, trials, depth in [
    ("multirow_multicol_t2_N2048.json", 3, 0),
    ("multirow_partial_t3s2_N8192.json", 8, 2),
    ("multirow_full_t3laplace_N8192.json", 8, 2),
]:
    row = load(name)["summary"]
    assert row["trials"] == row["wrongAccepted"] == trials
    assert row["measuredDepth"] == depth and row["minForgedNoise"] > 0

for name, accepted in [
    ("multirow_umc_multicol_t2_N2048.json", 142),
    ("multirow_umc_partial_t3_s2_enc_N8192.json", 130),
]:
    row = load(name)
    assert row["totals"]["instances"] == 10002432
    assert row["totals"]["wrongAccepted"] == accepted
    assert row["totals"]["decisionMismatch"] == 0

print("Saved result records match the listed manuscript numbers.")
