# Orin TinyNAS Experiment

Educational **TinyNAS-inspired** NAS on CIFAR-10 (Linux/ Colab) + **TensorRT** deployment on Nvidia Orin NX Super (JetPack 6).

> **Start here:** [STUDENT_GUIDE.md](STUDENT_GUIDE.md) — full step-by-step reproduction procedure.

## Results at a glance

End-to-end pipeline: **proxy NAS → fine-tune → ONNX export → TensorRT on Orin → benchmark**.


| Stage                 | Metric                         | Result                              |
| --------------------- | ------------------------------ | ----------------------------------- |
| NAS (proxy, rank #1)  | Validation accuracy            | **85.98%**                          |
| NAS (proxy, rank #1)  | Parameters                     | **111,538** (~112K)                 |
| Fine-tune (80 epochs) | Validation accuracy            | **92.05%**                          |
| Orin TRT **FP16**     | Top-1 accuracy / latency / FPS | **92.03%** / **1.00 ms** / **1003** |
| Orin TRT **INT8**     | Top-1 accuracy / latency / FPS | **91.86%** / **0.96 ms** / **1041** |


*Measured on real Orin NX Super hardware with local CIFAR-10; see [results/benchmark.json](results/benchmark.json).*

**Discovered architecture (rank #1):** 4-stage MBConv subnet, `width_mult=0.75` — compact enough for edge deployment while reaching ~92% on CIFAR-10.

## Why this approach


| Advantage                            | What it means                                                                                                                                                   |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Search + deploy on real hardware** | NAS runs on cloud GPU; TensorRT engines are built **on the Orin** so binaries match the actual edge device.                                                     |
| **Tiny but accurate**                | Evolutionary search under a param budget (~0.1–2.5M) yields a ~**112K** model at ~**92%** after fine-tuning — far smaller than typical ResNet-style baselines. |
| **INT8 with minimal loss**           | Calibration cache from training enables INT8 TRT with only ~**0.17%** accuracy drop vs FP16, plus slightly lower latency.                                       |
| **Sub-millisecond inference**        | `<1 ms` per image and `>1000 FPS` (batch-1) on Orin for 32×32 CIFAR inputs — suitable for real-time edge vision.                                            |
| **Reproducible two-stage NAS**       | Short **proxy epochs** screen hundreds of candidates; full fine-tune only the best subnet — same idea as MIT TinyNAS, adapted for GPU edge.                     |
| **Jetson-friendly deploy**           | No pycuda compile: `deploy/cuda_runtime.py` uses JetPack `libcudart.so`; system TensorRT + conda `orin-tinynas` env.                                            |
| **Offline-friendly**                 | CIFAR-10 and `artifacts.zip` can be transferred manually — no internet required on Orin for benchmark.                                                          |




## Quick overview

```
Linux / Colab (training)            Transfer              Orin NX (deploy)
────────────────────────             ────────              ─────────────────
train.py / notebook    →      artifacts.zip    →    scripts/orin/*.sh
  Proxy NAS (evolutionary)           SCP / USB              TensorRT FP16/INT8
  Fine-tune rank #1                                         Benchmark
  Export ONNX + INT8 calib
```



## Files


| File                       | Purpose                                                   |
| -------------------------- | --------------------------------------------------------- |
| `train.py`                 | Stage 1 NAS + Stage 2 fine-tune                           |
| `train_stage2_fast.py`     | Fast path: fine-tune rank #1 only, export `artifacts.zip` |
| `orin_tinynas_colab.ipynb` | Self-contained Colab notebook                             |
| `STUDENT_GUIDE.md`         | Complete lab procedure for students                       |
| `environment-orin.yml`     | Conda env for Orin                                        |
| `scripts/orin/`            | Verify, build engines, benchmark                          |
| `deploy/`                  | TensorRT build + `OrinEngine` inference                   |
| `results/benchmark.json`   | FP16/INT8 accuracy, latency, FPS on Orin                  |
| `search_state.json`        | NAS result after 20-generation pro-tier search            |




## Orin quick start

```bash
cd ~/orin-tinynas
conda env create -f environment-orin.yml
conda activate orin-tinynas
unzip -o artifacts.zip
bash scripts/orin/00_verify_env.sh
bash scripts/orin/01_build_engines.sh
bash scripts/orin/02_benchmark.sh
```



## Important

- **TensorRT** `.plan` **files must be built on Orin** — not on the training GPU (engines are hardware-specific).
- **NAS checkpoint resume:** `search_state.json` is saved each generation on disk; Colab users should use Google Drive.
- System `python3` on Orin may not have TensorRT — use **conda** (`orin-tinynas` env).



## Concept mapping


| MIT TinyNAS / TinyEngine | This project                                           |
| ------------------------ | ------------------------------------------------------ |
| Two-stage NAS            | Evolutionary proxy search → fine-tune (Linux / Colab)  |
| TinyEngine MCU codegen   | TensorRT FP16/INT8 on Orin GPU                         |
| INT8 inference           | TRT INT8 + calibration cache from training             |
| Sub-100KB MCU models     | ~**112K params**, ~**92%** CIFAR-10, `<1 ms` on Orin |




## License

Educational use. CIFAR-10 by Toronto; PyTorch/TensorRT per their licenses.