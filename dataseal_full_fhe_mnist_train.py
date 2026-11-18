"""Train and export a two-layer quadratic MNIST proxy for an end-to-end BGV run.

The polynomial classifier is independent of the DataSeal authors' LeNet model.
All linear and square operations after encryption will be evaluated in BGV;
only final logits and the returned intermediate verifier rows are decrypted.
"""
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
Q = 2013265921
INPUT_SCALE = 32
W1_SCALE = 16
W2_SCALE = 16
FIRST_SCALE = INPUT_SCALE * W1_SCALE
SECOND_SCALE = FIRST_SCALE * FIRST_SCALE * W2_SCALE
N_TEST = 64
HIDDEN = 32
PIXEL_PAIR = (80, 110)  # fixed public 14x14 feature positions, independent of test images

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(min(4, os.cpu_count() or 1))


class QuadraticNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(196, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, 10)

    def forward(self, x):
        x = F.avg_pool2d(x, 2).flatten(1)
        return self.fc2(self.fc1(x).square())


def centered(x):
    return (x + Q // 2) % Q - Q // 2


def dot_mod(left, right):
    return sum(int(a) * int(b) for a, b in zip(left, right)) % Q


def run():
    train = datasets.MNIST(DATA, train=True, transform=transforms.ToTensor(), download=True)
    test = datasets.MNIST(DATA, train=False, transform=transforms.ToTensor(), download=True)
    g = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(train), generator=g)[:20000].tolist()
    loader = DataLoader(Subset(train, indices), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), num_workers=0)
    model = QuadraticNet()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = []
    for epoch in range(3):
        model.train()
        total = 0.0
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            total += float(loss.detach()) * len(y)
        losses.append(total / len(indices))
        print(f"epoch {epoch + 1}: loss {losses[-1]:.4f}", flush=True)
    model.eval()

    inputs = torch.stack([test[i][0] for i in range(N_TEST)])
    labels = np.asarray([int(test[i][1]) for i in range(N_TEST)], dtype=np.int64)
    pooled = F.avg_pool2d(inputs, 2).flatten(1)
    A = np.rint(pooled.numpy() * INPUT_SCALE).astype(np.int64)
    A = np.column_stack([A, np.ones(N_TEST, dtype=np.int64)])
    B1 = np.rint(model.fc1.weight.detach().numpy().T * W1_SCALE).astype(np.int64)
    bias1 = np.rint(model.fc1.bias.detach().numpy() * FIRST_SCALE).astype(np.int64)
    B1 = np.vstack([B1, bias1])
    B2 = np.rint(model.fc2.weight.detach().numpy().T * W2_SCALE).astype(np.int64)
    bias2 = np.rint(model.fc2.bias.detach().numpy() * SECOND_SCALE).astype(np.int64)

    raw_h = A @ B1
    raw_logits = raw_h**2 @ B2 + bias2
    assert max(np.abs(raw_h).max(), np.abs(raw_logits).max()) < Q // 2
    C1 = raw_h % Q
    honest_logits = raw_logits % Q
    rng = np.random.default_rng(SEED)
    k = rng.integers(0, Q, size=N_TEST, dtype=np.int64)
    alpha = 7
    tags = np.asarray([dot_mod(k, A[:, i]) for i in range(A.shape[1])], dtype=np.int64)
    a, b = PIXEL_PAIR
    d = (int(tags[b]) * A[:, a] - int(tags[a]) * A[:, b]) % Q
    assert np.count_nonzero(d) > 0
    forged_h = C1.copy()
    forged_h[:, 0] = (forged_h[:, 0] + d) % Q
    assert all(dot_mod(k, C1[:, j]) == dot_mod(k, forged_h[:, j])
               for j in range(HIDDEN))

    # Python integers avoid int64 overflow from squaring a forged field element.
    forged_logits = np.asarray([
        [(sum(int(forged_h[i, j]) ** 2 * int(B2[j, o]) for j in range(HIDDEN))
          + int(bias2[o])) % Q for o in range(10)]
        for i in range(N_TEST)
    ], dtype=np.int64)
    with torch.no_grad():
        float_pred = model(inputs).argmax(1).numpy().astype(np.int64)
    honest_pred = np.argmax(centered(honest_logits), axis=1)
    forged_pred = np.argmax(centered(forged_logits), axis=1)
    eligible = honest_pred == labels
    changed = forged_pred != honest_pred
    result = {
        "scope": "full encrypted candidate: independent two-layer quadratic MNIST classifier",
        "authorCode": False, "authorModel": False,
        "trainSamples": 20000, "epochs": 3, "losses": losses,
        "batchSize": N_TEST, "inputFeatures": 196,
        "publicPreprocessing": "2x2 average pooling from 28x28 MNIST images to 14x14",
        "hiddenWidth": HIDDEN, "field": Q,
        "inputScale": INPUT_SCALE, "weightScales": [W1_SCALE, W2_SCALE],
        "pixelPair": list(PIXEL_PAIR), "attackedHiddenChannel": 0,
        "floatCorrect": int(np.count_nonzero(float_pred == labels)),
        "quantizedCorrect": int(np.count_nonzero(eligible)),
        "floatQuantizedAgreement": int(np.count_nonzero(float_pred == honest_pred)),
        "eligibleCorrect": int(np.count_nonzero(eligible)),
        "changedAmongEligible": int(np.count_nonzero(changed & eligible)),
        "changedAmongAll": int(np.count_nonzero(changed)),
        "nonzeroKernelRows": int(np.count_nonzero(d)),
        "maxAbsoluteHonestHidden": int(np.abs(raw_h).max()),
        "maxAbsoluteHonestLogit": int(np.abs(raw_logits).max()),
    }
    transcript = {
        "scope": "public MNIST batch and independently trained quadratic model",
        "field": Q, "rows": N_TEST, "inner": A.shape[1],
        "hidden": HIDDEN, "output": 10, "alpha": alpha,
        "pixelPair": list(PIXEL_PAIR), "attackedHiddenChannel": 0,
        "A": A.tolist(), "B1": B1.tolist(), "B2": B2.tolist(),
        "bias2": bias2.tolist(), "k": k.tolist(), "labels": labels.tolist(),
        "honestPredictions": honest_pred.tolist(),
        "forgedPredictions": forged_pred.tolist(),
        "firstInputTags": [int(tags[a]), int(tags[b])],
    }
    torch.save(model.state_dict(), ROOT / "dataseal_full_fhe_mnist_proxy_20261115.pt")
    (ROOT / "dataseal_full_fhe_mnist_training_20261115.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    (ROOT / "dataseal_full_fhe_mnist_transcript_20261115.json").write_text(
        json.dumps(transcript), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    run()
