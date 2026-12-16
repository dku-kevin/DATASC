# DataSeal printed-equation cryptanalysis artifact

This repository contains **independent** tests of the verification equations
printed in *DataSeal* (IEEE S&P 2025), plus tests of a hypothetical multi-row
checksum extension. It does not contain code, parameters, packing layouts, or
models from the DataSeal authors. The MNIST models here were trained separately.

The saved results correspond to the manuscript's verifier ladder, BGV
feasibility and parameter tables, multi-row circuits, and application examples.
Every executable attack checks both that the returned data are wrong and that
the modeled verifier accepts them. The tests establish behavior in the stated
layouts and parameters; they do not establish behavior in an unpublished
DataSeal implementation.

## Requirements and quick check

- Node.js 20 or later with npm; `node-seal` 5.1.1 (Microsoft SEAL 4.1.1).
- Python 3.12 for result checks. The MNIST training and oracle scripts also
  require NumPy, PyTorch, and torchvision as listed in `requirements.txt`.
- The scripts were run with BGV plaintext modulus 65537 and SEAL's `tc128`
  security-level context check. Fresh encryption randomness changes timings
  and remaining noise; exact acceptance assertions should remain stable in
  the demonstrated configurations.

From this directory:

```sh
npm install
python verify_artifact.py
npm run smoke
```

`verify_artifact.py` checks the committed result records against the principal
numbers in the manuscript. `npm run smoke` executes a depth-zero public-basis
forgery at polynomial degree 2048. These checks require no MNIST download.

## Reproduce the principal experiments

Run the commands from the repository root. Create `generated/` before using
an `out=generated/...` argument. Redirect stdout to a file if you want a
machine-readable record. `generated/` is ignored by Git.

| Manuscript evidence | Command or source | Saved record |
|---|---|---|
| Finite-field verifier ladder (2,000 instances) | `python finite_field_ladder.py` | `results/finite_field_ladder.json` |
| Printed verifier ladder and parameter sensitivity | `node dataseal_review_bgv_validation.js ladder 8192 6 default 5` and `node dataseal_review_bgv_validation.js tight 2048 8 default 8` | `results/dataseal_review_bgv_ladder_rerun_20261115.json`, `results/dataseal_tight_*.json` |
| Basic encrypted-input kernel forgery | `node dataseal_seal_bgv_repro.js` | `results/dataseal_seal_bgv_result.json` |
| One-column scaling | `node dataseal_input_kernel_scaling.js 128` (three fresh processes for each size 3, 8, 16, 32, 64, 128) | `results/input_kernel_18_runs.json` |
| Public basis, even and odd input sizes | `node dataseal_symplectic_basis_bgv.js 2048 4`, `node dataseal_symplectic_basis_bgv.js 2048 3`, `node dataseal_odd_basis_bgv.js 8192` | `results/dataseal_symplectic_basis_n2048_20261115.json` and adjacent records |
| Dense 64×64 cost | `node dataseal_dense_bgv_cost.js 64` | `results/dense64_15_runs.json` (three repetitions on five machines, machine labels anonymized) |
| Alternative dense layouts | `dataseal_dense_basis_bgv_cost.js`, `dataseal_dense_augmented_packed_bgv_cost.js`, `dataseal_dense_generic_packed_bgv_cost.js`, each with argument `64` | Regenerate from source; no duplicate raw trials are committed |
| Hypothetical multi-row affine, partial-cofactor, and full-cofactor circuits | `multirow/elc_new_families_bgv.js` | `results/multirow_*.json` |
| Uniform-key slot-parallel checks | `multirow/elc_uniform_key_montecarlo_bgv.js` | `results/multirow_umc_*.json` |
| Finite-field affine and partial-cofactor checks | `python elc_trow_bound.py generated/trow.json` and `python elc_matrix_error_check.py generated/matrix.json` | `results/elc_trow_bound_result.json`, `results/elc_matrix_error_check_result.json` |
| Printed algorithm and polynomial verifier examples | `python dataseal_alg4_counterexample.py`, `python dataseal_polynomial_algorithms_counterexample.py`, `node dataseal_polynomial_bgv_repro.js`, `node dataseal_polynomial_packed_bgv_repro.js` | `results/dataseal_polynomial_packed_bgv_result.json` |
| Independent MNIST inference | See below | `results/dataseal_*mnist*.json` and `results/dataseal_reencoded_chain_bgv_n8192_20261115.json` |

For the three multi-row circuit examples reported in the main text:

```sh
mkdir generated
node multirow/elc_new_families_bgv.js family=multicol t=2 used=2 N=2048 n=64 cols=64 keys=accepting trials=3 seed=20261118 out=generated/multicol.json
node multirow/elc_new_families_bgv.js family=cofactor t=3 s=2 N=8192 n=8 cols=4 keys=accepting trials=8 seed=20261118 out=generated/partial.json
node multirow/elc_new_families_bgv.js family=cofactor t=3 s=3 N=8192 n=8 cols=4 keys=uniform trials=8 seed=20261118 out=generated/full.json
```

The selected-key runs above show circuit feasibility, not a uniform-key
success rate. For the latter, the saved records report 142 and 130 accepted
wrong outputs among 10,002,432 slot instances. A short reproducibility run is:

```sh
node multirow/elc_uniform_key_montecarlo_bgv.js family=multicol t=2 used=2 N=2048 n=64 cols=64 batches=5 seed=20261118 out=generated/montecarlo_short.json
```

The manuscript-scale run used 4,884 batches at `N=2048` for the public-pair
case and 1,221 batches at `N=8192` for the partial-cofactor case. These runs
take several minutes. The committed records retain configuration, aggregate
counts, expected counts, and noise information; bulky per-batch arrays were
omitted from the public copy. The code regenerates them.

## MNIST examples

The committed JSON transcripts and the small LeNet-like model checkpoint
allow BGV replay without downloading MNIST. To retrain, install
`requirements.txt` and run the corresponding `*_train.py` or
`dataseal_lenet_mnist_impact.py`; torchvision downloads MNIST to
`data/mnist/`, which is ignored by Git. Retraining can vary slightly across
hardware and library versions.

```sh
node dataseal_linear_mnist_bgv.js 8192
node dataseal_reencoded_chain_bgv.js 8192
node dataseal_lenet_mnist_firstconv_bgv.js 8192 > dataseal_lenet_mnist_bgv_n8192_20261115.json
python dataseal_lenet_mnist_bgv_downstream.py
node dataseal_lenet_reencoded_chain_bgv.js 8192
python dataseal_lenet_chain_oracle.py
```

The first command is a fully encrypted one-layer classifier with final
DataSeal-equation checks. The second is a sequentially verified and
re-encoded quadratic proxy. The final three commands replay a client-mediated
LeNet-like chain; its two ReLU stages run at the client. These are separate
models and verification flows, as specified in the paper. The oracle compares
every final logit with an independent PyTorch/NumPy calculation.

`node dataseal_full_fhe_mnist_bgv.js 16384` reproduces the separate
continuous-ciphertext quadratic proxy, which changes a prediction but does
not pass the final same-key checksum. The sequential re-encoding experiment
above is the accepted multi-operation witness. After retraining the
LeNet-like proxy, run `python dataseal_lenet_chain_export.py` before its BGV
chain to regenerate the quantized weight fixture.

## License and data provenance

The original DATASC code, documentation, generated result records, and
independently trained model checkpoint are released under the [MIT License](LICENSE)
to the extent that the DATASC authors hold the relevant rights. The license
does not relicense third-party material.

Three saved transcripts contain transformed MNIST image values and labels:
`dataseal_full_fhe_mnist_transcript_20261115.json`,
`dataseal_lenet_mnist_bgv_transcript_20261115.json`, and
`dataseal_linear_mnist_transcript_20261115.json`. Rights in these
MNIST-derived values remain subject to the [MNIST dataset terms](https://keras.io/api/datasets/mnist/)
(CC BY-SA 3.0); the MIT grant applies only to our original contributions to
those files. The original MNIST dataset is not included. External dependencies,
including node-seal, Microsoft SEAL, NumPy, PyTorch, and torchvision, retain
their own licenses and are not bundled here. No DataSeal-author source code is
included.

## What is intentionally absent

The package excludes third-party paper PDFs, the MNIST dataset, virtual
environments, `node_modules`, private host inventory, machine addresses,
internal review notes, manuscript revision files, rendered pages, compiler
output, repeated failed probes, and redundant experiment JSON. The source
scripts retain comments that explain attack inputs, client/server separation,
packing, assertions, and known limitations.
