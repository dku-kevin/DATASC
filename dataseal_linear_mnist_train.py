"""Independent one-layer MNIST classifier for a complete DataSeal/BGV inference witness."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mnist"
SEED = 20261115
Q = 65537
INPUT_SCALE = 32
WEIGHT_SCALE = 16
ROWS = 64
PIXEL_PAIR = (80, 110)
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(min(4, os.cpu_count() or 1))


class LinearClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(196, 10)

    def forward(self, x):
        return self.fc(F.avg_pool2d(x, 2).flatten(1))


def centered(x):
    return (x + Q // 2) % Q - Q // 2


def run():
    train = datasets.MNIST(DATA, train=True, transform=transforms.ToTensor(), download=True)
    test = datasets.MNIST(DATA, train=False, transform=transforms.ToTensor(), download=True)
    g = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(train), generator=g)[:20000].tolist()
    loader = DataLoader(Subset(train, indices), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), num_workers=0)
    model = LinearClassifier()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = []
    for epoch in range(3):
        model.train()
        total = 0.0
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(y)
        losses.append(total / len(indices))
    model.eval()

    inputs = torch.stack([test[i][0] for i in range(ROWS)])
    labels = np.asarray([int(test[i][1]) for i in range(ROWS)], dtype=np.int64)
    pooled = F.avg_pool2d(inputs, 2).flatten(1)
    A = np.rint(pooled.numpy() * INPUT_SCALE).astype(np.int64)
    A = np.column_stack([A, np.ones(ROWS, dtype=np.int64)])
    B = np.rint(model.fc.weight.detach().numpy().T * WEIGHT_SCALE).astype(np.int64)
    bias = np.rint(model.fc.bias.detach().numpy() * INPUT_SCALE * WEIGHT_SCALE).astype(np.int64)
    B = np.vstack([B, bias])
    raw = A @ B
    assert np.abs(raw).max() < Q // 2
    C = raw % Q
    rng = np.random.default_rng(SEED)
    k = rng.integers(0, Q, size=ROWS, dtype=np.int64)
    alpha = 7
    tags = k @ A % Q
    a, b = PIXEL_PAIR
    d = (int(tags[b]) * A[:, a] - int(tags[a]) * A[:, b]) % Q
    assert np.count_nonzero(d) > 0
    Cf = C.copy()
    Cf[:, 0] = (Cf[:, 0] + d) % Q
    assert np.array_equal(k @ Cf % Q, k @ C % Q)
    with torch.no_grad():
        float_pred = model(inputs).argmax(1).numpy().astype(np.int64)
    honest_pred = np.argmax(centered(C), axis=1)
    forged_pred = np.argmax(centered(Cf), axis=1)
    correct = honest_pred == labels
    changed = honest_pred != forged_pred
    report = {
        "scope": "complete independent one-layer MNIST inference: full BGV matrix multiplication and final DataSeal checks",
        "authorCode": False, "authorModel": False,
        "trainSamples": len(indices), "epochs": 3, "losses": losses,
        "batchRows": ROWS, "inputFeatures": 196, "outputClasses": 10,
        "publicPreprocessing": "2x2 average pooling from 28x28 to 14x14 before encryption",
        "field": Q, "inputScale": INPUT_SCALE, "weightScale": WEIGHT_SCALE,
        "pixelPair": list(PIXEL_PAIR), "attackedOutputClass": 0,
        "floatCorrect": int(np.count_nonzero(float_pred == labels)),
        "quantizedCorrect": int(np.count_nonzero(correct)),
        "floatQuantizedAgreement": int(np.count_nonzero(float_pred == honest_pred)),
        "changedAmongEligible": int(np.count_nonzero(changed & correct)),
        "changedAmongAll": int(np.count_nonzero(changed)),
        "changedLogitRows": int(np.count_nonzero(d)),
        "maxAbsoluteHonestLogit": int(np.abs(raw).max()),
    }
    transcript = {
        "field": Q, "rows": ROWS, "inner": A.shape[1], "columns": 10,
        "alpha": alpha, "A": A.tolist(), "B": B.tolist(), "k": k.tolist(),
        "pixelPair": list(PIXEL_PAIR), "attackedOutputClass": 0,
        "labels": labels.tolist(), "honestPredictions": honest_pred.tolist(),
        "forgedPredictions": forged_pred.tolist(),
        "firstInputTags": [int(tags[a]), int(tags[b])],
    }
    torch.save(model.state_dict(), ROOT / "dataseal_linear_mnist_proxy_20261115.pt")
    (ROOT / "dataseal_linear_mnist_training_20261115.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    (ROOT / "dataseal_linear_mnist_transcript_20261115.json").write_text(
        json.dumps(transcript), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
