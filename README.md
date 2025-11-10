# PTQ (Post-Training Quantization) — v2 (CPU-only) with Safe Fallback

This package performs **Post-Training Quantization** on a tiny demo model.
It will use **static int8 PTQ** when a quantized engine is available, and **auto‑fallback to Dynamic Quantization** otherwise.
Works on Windows/macOS/Linux *without a GPU*.

## 0) Prereqs
- Python 3.10 or 3.11 (python.org build recommended; avoid MS Store Python 3.13)
- VS Code (Python extension)
- Optional: enable Win32 long paths on Windows

## 1) Create & activate a virtual env
### Windows (PowerShell)
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
### macOS / Linux
```
python3 -m venv .venv
source .venv/bin/activate
```

## 2) Install CPU-only PyTorch
```
pip install --upgrade pip
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
```

## 3) Run (choose a model)
```
python main.py --model mlp --epochs 3
# or
python main.py --model tiny_cnn --epochs 3
```

## What you’ll see
- Trains a small FP32 model briefly (to have a baseline).
- If `fbgemm/qnnpack` is available: runs **static PTQ** (prepare → calibrate → convert).
- Otherwise: runs **dynamic quantization** on Linear layers.
- Prints **FP32 vs INT8** model size and a simple **accuracy proxy**.
- Saves the quantized model as a `.pt` file.

## Notes
- Deprecation warnings for torch.ao.quantization are expected; demo is fine.
- Apple Silicon: use an **arm64 Python** (not Rosetta).
- If install fails on Windows due to path length, use a short path like `C:\v` for both venv and project.
