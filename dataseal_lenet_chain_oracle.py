"""Independent NumPy/PyTorch oracle for the BGV LeNet-like chain."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dataseal_lenet_mnist_impact import LeNetProxy, Q, SCALE_W, centered

ROOT = Path(__file__).resolve().parent
first = json.loads((ROOT / "dataseal_lenet_mnist_bgv_decrypted_n8192_20261115.json").read_text())
result = json.loads((ROOT / "dataseal_lenet_reencoded_chain_bgv_n8192_20261115.json").read_text())
model = LeNetProxy()
model.load_state_dict(torch.load(ROOT / "dataseal_lenet_proxy_mnist_20261115.pt",
                                 map_location="cpu", weights_only=True))
model.eval()


def dense(x, layer):
    a = np.rint(x * 256).astype(np.int64)
    w = np.rint(layer.weight.detach().numpy().T * 256).astype(np.int64)
    b = np.rint(layer.bias.detach().numpy() * 256**2).astype(np.int64)
    return (a @ w + b) / 256**2


def oracle(branch):
    raw = centered(np.asarray(first[f"{branch}FirstLayer"], dtype=np.int64))
    x = raw.T.reshape(1, 6, 24, 24) / (255 * SCALE_W)
    x += model.conv1.bias.detach().numpy().reshape(1, 6, 1, 1)
    z = np.rint(x * 1024).astype(np.int64)
    x = F.avg_pool2d(torch.from_numpy((z*z).astype(np.float64)), 2).numpy() / 1024**2
    patches = F.unfold(torch.from_numpy(x), 5).squeeze(0).T.numpy()
    a = np.rint(patches * 256).astype(np.int64)
    w = np.rint(model.conv2.weight.detach().numpy().reshape(16, 150).T * 256).astype(np.int64)
    b = np.rint(model.conv2.bias.detach().numpy() * 256**2).astype(np.int64)
    x = ((a @ w + b) / 256**2).T.reshape(1, 16, 8, 8)
    z = np.rint(x * 256).astype(np.int64)
    x = F.avg_pool2d(torch.from_numpy((z*z).astype(np.float64)), 2).numpy() / 256**2
    x = x.reshape(-1)
    x = np.maximum(dense(x, model.fc1), 0)
    x = np.maximum(dense(x, model.fc2), 0)
    return dense(x, model.fc3)


report = {}
for branch in ("honest", "forged"):
    expected = oracle(branch)
    actual = np.asarray(result[f"{branch}Logits"])
    assert np.array_equal(actual, expected), f"{branch} logits differ from independent oracle"
    assert int(np.argmax(expected)) == result[f"{branch}Prediction"]
    report[branch] = {"prediction": int(np.argmax(expected)), "maxAbsoluteLogitError": 0.0}
print(json.dumps(report, indent=2))
