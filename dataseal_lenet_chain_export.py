"""Export fixed-point weights for the independent LeNet-like chain experiment."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dataseal_lenet_mnist_impact import LeNetProxy

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "dataseal_lenet_proxy_mnist_20261115.pt"
WEIGHT_SCALE = 256
ACTIVATION_SCALE_FIRST = 1024
ACTIVATION_SCALE_SECOND = 256

model = LeNetProxy()
model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
model.eval()


def quantize(a, scale):
    return np.rint(a.detach().numpy() * scale).astype(np.int64).tolist()


def linear(layer):
    # Row-vector convention: input feature by output feature.
    return {
        "weights": quantize(layer.weight.T, WEIGHT_SCALE),
        "bias": quantize(layer.bias, WEIGHT_SCALE**2),
    }


result = {
    "sourceModelSha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
    "architecture": "conv5x5(1,6)-square-avgpool-conv5x5(6,16)-square-avgpool-fc120-ReLU-fc84-ReLU-fc10",
    "firstConvolutionRawScale": 255 * 16,
    "firstSquareInputScale": ACTIVATION_SCALE_FIRST,
    "secondSquareInputScale": ACTIVATION_SCALE_SECOND,
    "linearInputScale": WEIGHT_SCALE,
    "linearWeightScale": WEIGHT_SCALE,
    "conv1Bias": model.conv1.bias.detach().numpy().astype(float).tolist(),
    "conv2": {
        "weights": quantize(model.conv2.weight.reshape(16, 150).T, WEIGHT_SCALE),
        "bias": quantize(model.conv2.bias, WEIGHT_SCALE**2),
    },
    "fc1": linear(model.fc1),
    "fc2": linear(model.fc2),
    "fc3": linear(model.fc3),
}
out = ROOT / "dataseal_lenet_chain_weights_20261115.json"
out.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
print(json.dumps({"output": str(out), "bytes": out.stat().st_size,
                  "modelSha256": result["sourceModelSha256"]}, indent=2))
