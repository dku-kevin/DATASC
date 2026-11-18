"""Independent MNIST/LeNet-like application impact of the DataSeal kernel forgery.

This is a plaintext downstream inference proxy, not author DataSeal code or an
encrypted full-network run. The first convolution is exact modular matrix
multiplication after explicit input/weight quantization. Its forgery is checked
against DataSeal's strongest combined printed matrix predicates. One exported
sample can be replayed by the companion BGV first-layer witness script.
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
Q = 65537
SCALE_W = 16
SEED = 20261115
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(min(4, os.cpu_count() or 1))


class LeNetProxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def from_conv1(self, y):
        x = F.avg_pool2d(y.square(), 2)
        x = F.avg_pool2d(self.conv2(x).square(), 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def forward(self, x):
        return self.from_conv1(self.conv1(x))


def centered(x):
    return ((x + Q // 2) % Q) - Q // 2


def run():
    train = datasets.MNIST(DATA, train=True, transform=transforms.ToTensor(), download=True)
    test = datasets.MNIST(DATA, train=False, transform=transforms.ToTensor(), download=True)
    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(train), generator=generator)[:20000].tolist()
    loader = DataLoader(Subset(train, indices), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), num_workers=0)
    model = LeNetProxy()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    epoch_losses = []
    for epoch in range(2):
        model.train()
        total_loss = 0.0
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss) * len(y)
        epoch_losses.append(total_loss / len(indices))
        print(f"epoch {epoch + 1}: loss {epoch_losses[-1]:.4f}", flush=True)
    model.eval()

    def logits_after_quantized_first_conv(c):
        y = torch.from_numpy(c.T.reshape(1, 6, 24, 24).astype(np.float32))
        y = y / (255 * SCALE_W) + model.conv1.bias.detach().view(1, 6, 1, 1)
        with torch.no_grad():
            return model.from_conv1(y).squeeze(0).numpy()

    B = np.rint(model.conv1.weight.detach().numpy().reshape(6, 25).T * SCALE_W).astype(np.int64)
    rng = np.random.default_rng(SEED)
    counters = {str(beta): {"eligible": 0, "label_changed": 0, "wrong_accepted": 0}
                for beta in (1, 2, 4, 8)}
    raw_correct = quant_correct = raw_quant_agree = 0
    tested = 0
    wraps = 0
    transcript = None
    for idx in range(300):
        x, true_y = test[idx]
        x = x.unsqueeze(0)
        A = np.rint(F.unfold(x, kernel_size=5).squeeze(0).T.numpy() * 255).astype(np.int64)
        raw = A @ B
        wraps += int(np.any(np.abs(raw) > Q // 2))
        C = raw % Q
        k = rng.integers(0, Q, size=576, dtype=np.int64)
        alpha = int(rng.integers(1, Q))
        tags = k @ A % Q
        z0, z1 = int(tags[0]), int(tags[1])
        d = (z1 * A[:, 0] - z0 * A[:, 1]) % Q
        if not np.any(d):
            continue
        h = k @ C % Q
        g = alpha * h % Q
        with torch.no_grad():
            raw_pred = int(model(x).argmax(1).item())
        quant_pred = int(np.argmax(logits_after_quantized_first_conv(centered(C))))
        true_y = int(true_y)
        tested += 1
        raw_correct += raw_pred == true_y
        quant_correct += quant_pred == true_y
        raw_quant_agree += raw_pred == quant_pred
        if quant_pred != true_y:
            continue
        for beta in (1, 2, 4, 8):
            Cf = C.copy()
            Cf[:, 0] = (Cf[:, 0] + beta * d) % Q
            hf = k @ Cf % Q
            assert np.array_equal(hf, h)
            assert np.array_equal(alpha * hf % Q, g)
            assert np.any(Cf != C)
            attacked_pred = int(np.argmax(logits_after_quantized_first_conv(centered(Cf))))
            row = counters[str(beta)]
            row["eligible"] += 1
            row["wrong_accepted"] += 1
            row["label_changed"] += attacked_pred != quant_pred
            if transcript is None and beta == 1 and attacked_pred != quant_pred:
                transcript = {
                    "dataset": "MNIST test", "sample_index": idx, "true_label": true_y,
                    "float_prediction": raw_pred, "quantized_prediction": quant_pred,
                    "forged_prediction": attacked_pred, "field": Q, "weight_scale": SCALE_W,
                    "rows": 576, "inner": 25, "columns": 6, "alpha": alpha,
                    "A": A.tolist(), "B": B.tolist(), "k": k.tolist(),
                    "first_two_tags": [z0, z1], "changed_entries": int(np.count_nonzero(d)),
                    "first_filter_truth_minmax": [int(raw[:, 0].min()), int(raw[:, 0].max())],
                }
    report = {
        "scope": "independently trained plaintext LeNet-like MNIST downstream proxy; first convolution modular DataSeal checks",
        "not_author_code": True, "not_full_fhe_inference": True,
        "architecture": "conv5x5(1,6)-square-avgpool-conv5x5(6,16)-square-avgpool-fc120-ReLU-fc84-ReLU-fc10",
        "train_samples": len(indices), "train_epochs": 2, "losses": epoch_losses,
        "test_prefix": 300, "tested_nonzero_kernel": tested,
        "float_correct": raw_correct, "quantized_correct": quant_correct,
        "float_quantized_prediction_agreement": raw_quant_agree,
        "first_conv_centered_wrap_samples": wraps,
        "field": Q, "input_scale": 255, "weight_scale": SCALE_W,
        "fixed_public_attack_scalars": list(map(int, (1, 2, 4, 8))),
        "outcomes": counters,
        "transcript_saved": transcript is not None,
    }
    torch.save(model.state_dict(), ROOT / "dataseal_lenet_proxy_mnist_20261115.pt")
    (ROOT / "dataseal_lenet_mnist_impact_20261115.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    if transcript is not None:
        (ROOT / "dataseal_lenet_mnist_bgv_transcript_20261115.json").write_text(
            json.dumps(transcript), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    run()
