"""Verify the full causal chain from decrypted BGV first layer to a plaintext classifier."""
import json
from pathlib import Path

import numpy as np
import torch

from dataseal_lenet_mnist_impact import LeNetProxy, Q, SCALE_W, centered


ROOT = Path(__file__).resolve().parent
source = json.loads((ROOT / "dataseal_lenet_mnist_bgv_transcript_20261115.json").read_text())
decrypted = json.loads((ROOT / "dataseal_lenet_mnist_bgv_decrypted_n8192_20261115.json").read_text())
model = LeNetProxy()
model.load_state_dict(torch.load(ROOT / "dataseal_lenet_proxy_mnist_20261115.pt", map_location="cpu", weights_only=True))
model.eval()

A = np.asarray(source["A"], dtype=np.int64)
B = np.asarray(source["B"], dtype=np.int64)
k = np.asarray(source["k"], dtype=np.int64)
alpha = int(source["alpha"])
honest = np.asarray(decrypted["honestFirstLayer"], dtype=np.int64)
forged = np.asarray(decrypted["forgedFirstLayer"], dtype=np.int64)
truth = A @ B % Q
tags = k @ A % Q
d = (tags[1] * A[:, 0] - tags[0] * A[:, 1]) % Q
expected_forged = truth.copy()
expected_forged[:, 0] = (expected_forged[:, 0] + d) % Q
assert np.array_equal(honest, truth)
assert np.array_equal(forged, expected_forged)
assert np.array_equal(k @ honest % Q, k @ forged % Q)
assert np.array_equal(alpha * (k @ honest) % Q, alpha * (k @ forged) % Q)


def infer(c):
    first_layer = torch.from_numpy(centered(c).T.reshape(1, 6, 24, 24).astype(np.float32))
    first_layer = first_layer / (255 * SCALE_W) + model.conv1.bias.detach().view(1, 6, 1, 1)
    with torch.no_grad():
        return int(model.from_conv1(first_layer).argmax(1).item())


honest_pred = infer(honest)
forged_pred = infer(forged)
assert honest_pred == source["quantized_prediction"]
assert forged_pred == source["forged_prediction"]
report = {
    "scope": "BGV encrypted first convolution, actual decrypted first-layer output, plaintext downstream LeNet-like proxy",
    "authorCode": False,
    "fullNetworkEncrypted": False,
    "sampleIndex": int(source["sample_index"]),
    "trueLabel": int(source["true_label"]),
    "honestPredictionFromBgvDecryption": honest_pred,
    "forgedPredictionFromBgvDecryption": forged_pred,
    "firstLayerMatchesExactModularProduct": True,
    "forgedFirstLayerMatchesEncryptedKernelFormula": True,
    "allSixFilterChecksumsPreserved": True,
    "allSixFilterGoldensPreserved": True,
    "changedFirstFilterEntries": int(np.count_nonzero(honest[:, 0] != forged[:, 0])),
}
(ROOT / "dataseal_lenet_mnist_bgv_downstream_20261115.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)
print(json.dumps(report, indent=2))
