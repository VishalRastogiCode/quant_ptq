
import argparse, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.ao.quantization import (
    get_default_qconfig,
    prepare,
    convert,
    quantize_dynamic,
)

def supported_engine():
    engines = getattr(torch.backends.quantized, "supported_engines", [])
    print(f"[info] supported quantized engines: {engines}")
    for e in ("fbgemm", "qnnpack"):
        if e in engines:
            torch.backends.quantized.engine = e
            print(f"[info] using quantized engine: {e}")
            return e
    print("[warn] No static int8 engine found; will use Dynamic Quantization fallback.")
    return "none"

class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 2)
    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(8, 2)
    def forward(self, x):
        x = self.relu(self.conv(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

def synthetic_loader(kind="mlp", batches=20, batch_size=32):
    for _ in range(batches):
        if kind == "mlp":
            x = torch.randn(batch_size, 32)
        else:
            x = torch.randn(batch_size, 1, 16, 16)
        y = torch.randint(0, 2, (batch_size,))
        yield x, y

def evaluate(model, kind="mlp", batches=5):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in synthetic_loader(kind, batches=batches):
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / max(1,total)

def sizeof_mb(model: nn.Module):
    total_bytes = 0
    for k, v in model.state_dict().items():
        if torch.is_tensor(v):
            total_bytes += v.numel() * v.element_size()
        elif isinstance(v, (list, tuple)):
            for t in v:
                if torch.is_tensor(t):
                    total_bytes += t.numel() * t.element_size()
    return total_bytes / (1024 * 1024)

def train_fp32(model, kind, epochs=3):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    for epoch in range(epochs):
        total_loss = 0.0
        for x, y in synthetic_loader(kind, batches=20):
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        acc = evaluate(model, kind)
        print(f"[epoch {epoch+1}] (FP32) loss={total_loss/20:.4f} acc≈{acc:.3f}")
    return model

def ptq_static(model_fp32, kind):
    print("[flow] Static PTQ: prepare → calibrate → convert")
    model_fp32.eval()
    model_fp32.qconfig = get_default_qconfig(torch.backends.quantized.engine)
    prepared = prepare(model_fp32)
    # Calibration: run a few batches through the prepared model
    with torch.no_grad():
        for _ in range(10):
            if kind == "mlp":
                x = torch.randn(32, 32)
            else:
                x = torch.randn(32, 1, 16, 16)
            prepared(x)
    model_int8 = convert(prepared)
    return model_int8

def ptq_dynamic(model_fp32):
    print("[flow] Dynamic Quantization: Linear layers → int8 at inference")
    return quantize_dynamic(model_fp32.eval(), {nn.Linear}, dtype=torch.qint8)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp","tiny_cnn"], default="mlp")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    engine = supported_engine()

    model = TinyMLP() if args.model == "mlp" else TinyCNN()
    kind = "mlp" if args.model == "mlp" else "tiny_cnn"

    print(f"[info] FP32 baseline size ≈ {sizeof_mb(model):.3f} MB")
    model = train_fp32(model, kind, epochs=args.epochs)

    if engine == "none":
        model_int8 = ptq_dynamic(model)
        save_name = "model_int8_dynamic.pt"
    else:
        model_int8 = ptq_static(model, kind)
        save_name = "model_int8_static_ptq.pt"

    print(f"[info] FP32 size ≈ {sizeof_mb(model):.3f} MB")
    print(f"[info] INT8 size ≈ {sizeof_mb(model_int8):.3f} MB")

    acc_fp32 = evaluate(model, kind)
    acc_int8 = evaluate(model_int8, kind)
    print(f"[result] FP32(acc≈proxy): {acc_fp32:.3f} | INT8(acc≈proxy): {acc_int8:.3f}")

    torch.save(model_int8.state_dict(), save_name)
    print(f"[info] Saved quantized model → {save_name}")
    print("[done] PTQ complete.")

if __name__ == "__main__":
    main()
