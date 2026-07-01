# Student Guide — TinyNAS + TinyEngine-Style Experiment on Orin NX Super

This guide walks you through the **complete experimental procedure** from NAS search on Google Colab to TensorRT deployment on the Orin NX Super.

---

## What you will learn

1. **TinyNAS-style two-stage NAS** — cheap proxy search, then full fine-tune
2. **Hardware-aware deployment** — why ONNX is exported on Colab but TensorRT engines are built on Orin
3. **Edge inference benchmarking** — accuracy and latency on real hardware

---

## Prerequisites

| Component | Requirement |
|-----------|-------------|
| Google account | Colab Free (T4 GPU) |
| Google Drive | **Required** for checkpoint resume |
| Orin NX Super | JetPack 6.x, conda installed |
| USB drive | FAT32 or exFAT, ≥500 MB free |
| Your computer | To download `artifacts.zip` from Colab |

**Nothing is required on the Orin before starting Colab.**

---

## Part A — Colab: NAS, training, export

### A1. Open the notebook

1. Upload `orin_tinynas_colab.ipynb` to Google Colab (or open from GitHub).
2. **Runtime → Change runtime type → T4 GPU → Save.**

### A2. Run sections in order

| Step | Section | Action |
|------|---------|--------|
| 1 | §0 | Read concepts (5 min) |
| 2 | §1 | Run all cells — **authorize Google Drive when prompted** |
| 3 | §2 | Run inline library cell |
| 4 | §3 | Load CIFAR-10, verify sample images |
| 5 | §4 | Stage 1 NAS (~1–2 h on Free tier) |
| 6 | §5 | Stage 2 fine-tune top-3 (~1–2 h) |
| 7 | §6 | Export ONNX + calibration cache |
| 8 | §7 | Download `artifacts.zip` |
| 9 | §8 | Review summary table |

### A3. Configuration (optional)

In §1, edit the `CONFIG` cell:

```python
CONFIG = {
    "TIER": "free",  # change to "pro" for larger search (Colab Pro recommended)
    ...
}
```

| Setting | Free tier | Pro tier |
|---------|-----------|----------|
| Population | 20 | 50 |
| Generations | 8 | 20 |
| Proxy epochs | 5 | 10 |
| Fine-tune top-k | 3 | 10 |
| Target epochs | 100 | 200 |

### A4. If Colab disconnects (common on Free tier)

1. Reconnect runtime → **T4 GPU**.
2. Re-run **§1** (pip install, CONFIG, **Drive mount**, GPU check).
3. Re-run **§2** (inline library).
4. Re-run **§3** (CIFAR-10 loaders).
5. In **§4**, ensure `RESUME_NAS = True` and run the NAS cell — it loads `search_state.json` from Drive.

Progress is saved to: `My Drive/orin-tinynas/`

### A5. Pass criteria (Colab phase)

- [ ] GPU detected (not CPU-only)
- [ ] Drive mounted
- [ ] Stage 1 completes with best proxy `val_acc > 0.30`
- [ ] `artifacts.zip` downloaded (~50–200 MB)

---

## Part B — USB transfer

### B1. Files to copy to USB

Copy **both**:

1. `artifacts.zip` (from Colab download)
2. The entire `orin-tinynas/` repo folder (contains Orin scripts)

### B2. Copy to Orin

Plug USB into Orin NX Super.

```bash
# Find USB device
lsblk

# Example mount (adjust user and label)
ls /media/$USER/

# Copy to home
mkdir -p ~/orin-tinynas
cp /media/$USER/<USB_LABEL>/artifacts.zip ~/orin-tinynas/
cp -r /media/$USER/<USB_LABEL>/orin-tinynas/* ~/orin-tinynas/
cd ~/orin-tinynas
unzip -o artifacts.zip
```

After unzip, you should have:

```
~/orin-tinynas/
├── artifacts/
│   ├── onnx/subnet_best.onnx
│   ├── calibration/calib_cache.npy
│   └── deploy_orin.json
├── deploy/
├── scripts/orin/
└── environment-orin.yml
```

---

## Part C — Orin: conda setup, TensorRT build, benchmark

### C1. Create conda environment (one-time)

```bash
cd ~/orin-tinynas
conda env create -f environment-orin.yml
conda activate orin-tinynas
```

### C2. Verify TensorRT

```bash
bash scripts/orin/00_verify_env.sh
```

**Expected output:** `TensorRT OK: 10.x.x` and `CUDA devices: 1`

If import fails, see **Appendix A** below.

### C3. Build TensorRT engines

```bash
bash scripts/orin/01_build_engines.sh
```

This creates:

```
engines/
├── subnet_best_fp16.plan
├── subnet_best_int8.plan
├── mobilenetv2_baseline_fp16.plan
└── mobilenetv2_baseline_int8.plan
```

**Why not build on Colab?** TensorRT engines are compiled for a specific GPU. Colab's T4 (x86) engines cannot run on Orin (ARM Jetson GPU).

### C4. Benchmark

```bash
bash scripts/orin/02_benchmark.sh
```

First run downloads CIFAR-10 test set on Orin (~170 MB).

Results: `results/benchmark.json`

Example output:

```
subnet_best_int8.plan: acc=0.91xx latency=0.xx ms fps=xxxx
```

---

## Part D — Lab report

Include in your write-up:

### D1. Architecture

- Best genome JSON (from `artifacts/best_genome.json`)
- Parameter count
- Per-stage: blocks, expand ratio, channels

### D2. Accuracy table

| Model | PyTorch val acc (Colab) | TRT FP16 (Orin) | TRT INT8 (Orin) |
|-------|-------------------------|-----------------|-----------------|
| NAS subnet | from §8 summary | from benchmark.json | from benchmark.json |
| MobileNetV2-0.35 | from §8 summary | from benchmark.json | from benchmark.json |

### D3. Latency

- Mean inference time (ms) and FPS from `benchmark.json`

### D4. Concept paragraph

Explain:

- **TinyNAS:** two-stage search finds efficient architectures under constraints
- **TinyEngine (original):** generates int8 C code for microcontrollers
- **This project:** TensorRT on Orin plays the "engine" role — fusion, quantization, optimized kernels

---

## Appendix A — TensorRT not found in conda

JetPack 6 installs TensorRT for **system Python**, not conda. Fix:

```bash
conda activate orin-tinynas
export PYTHONPATH=/usr/lib/python3.10/dist-packages:$PYTHONPATH
python -c "import tensorrt; print(tensorrt.__version__)"
```

If that works, re-run:

```bash
bash scripts/orin/00_verify_env.sh
```

The verify script saves this path to `.orin_env/paths.sh` for later scripts.

If `tensorrt` folder is elsewhere:

```bash
find /usr -name "tensorrt" -type d 2>/dev/null
```

Use the parent `dist-packages` path in `PYTHONPATH`.

---

## Appendix B — FAQ

**Q: Do I need data from Orin before Colab?**  
A: No. CIFAR-10 downloads automatically in Colab and on Orin (benchmark only).

**Q: Can I skip Google Drive?**  
A: No on Free tier — you will lose hours of NAS progress on disconnect.

**Q: Colab says no GPU available.**  
A: Wait and retry, or use Colab Pro. CPU-only will not finish in reasonable time.

**Q: INT8 accuracy much lower than FP16?**  
A: Normal small drop. Report both. Try increasing `calib_images` in CONFIG (e.g. 512).

**Q: `pycuda` / `cuda.h: No such file` on Orin.**  
A: This project uses **`cuda-python`** instead of pycuda (no compile step). Re-copy the latest repo, then:

```bash
conda activate orin-tinynas
pip uninstall -y pycuda 2>/dev/null || true
pip install "cuda-python>=12.0" onnx
export PYTHONPATH=/usr/lib/python3.10/dist-packages:$PYTHONPATH
bash scripts/orin/00_verify_env.sh
```

If `cuda-python` still fails, ensure JetPack CUDA is visible: `ls /usr/local/cuda/include/cuda.h`

**Q: USB not visible on Orin?**  
A: Run `lsblk`, `dmesg | tail`. Try another port or FAT32 format.

---

## Appendix C — Concept mapping (TinyNAS / TinyEngine)

| Step | TinyNAS / TinyEngine paper | This experiment |
|------|---------------------------|-----------------|
| Search space | MBConv-like blocks | Same (TRT-friendly ops) |
| Stage 1 | Proxy training on subset | 5-epoch proxy per genome |
| Stage 2 | Full training of top models | 100-epoch fine-tune top-3 |
| Engine | TinyEngine C codegen | TensorRT `.plan` on Orin |
| Quantization | int8 weights in SRAM | TRT INT8 + calibration cache |
| Target hardware | STM32 / Cortex-M | Orin NX Super GPU |

---

## Time budget (typical)

| Phase | Free tier | Notes |
|-------|-----------|-------|
| Colab NAS + train | 2–4 h | May need 2 sessions |
| USB copy | 10 min | |
| Orin setup (first time) | 20–30 min | conda + TRT verify |
| Engine build | 5–15 min | |
| Benchmark | 10–20 min | CIFAR-10 download first time |

---

## Quick reference commands

```bash
# Colab: set in notebook
CONFIG["TIER"] = "free"
RESUME_NAS = True

# Orin one-liner sequence
cd ~/orin-tinynas && conda activate orin-tinynas
bash scripts/orin/00_verify_env.sh
bash scripts/orin/01_build_engines.sh
bash scripts/orin/02_benchmark.sh
cat results/benchmark.json
```
