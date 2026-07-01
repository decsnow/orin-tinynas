# Orin TinyNAS Experiment

Educational **TinyNAS-inspired** NAS on CIFAR-10 (Google Colab) + **TensorRT** deployment on Nvidia Orin NX Super (JetPack 6).

> **Start here:** [STUDENT_GUIDE.md](STUDENT_GUIDE.md) — full step-by-step reproduction procedure.  

## Quick overview

```
Colab (T4)                         Orin NX (conda)
─────────────                      ─────────────────
orin_tinynas_colab.ipynb    →      scripts/orin/*.sh
  NAS search                         TensorRT build
  Fine-tune                          Benchmark
  Export ONNX + calib
  Download artifacts.zip  →  USB  →  unzip + run
```



## Files


| File                       | Purpose                                               |
| -------------------------- | ----------------------------------------------------- |
| `orin_tinynas_colab.ipynb` | **Self-contained** Colab notebook (all code + config) |
| `STUDENT_GUIDE.md`         | Complete lab procedure for students                   |
| `environment-orin.yml`     | Conda env for Orin                                    |
| `scripts/orin/`            | Verify, build engines, benchmark                      |
| `deploy/`                  | TensorRT build + `OrinEngine` inference               |
| `search_state.json`        | NAS result (ready to be finetuned) after 20hr+ search |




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

- **TensorRT** `.plan` **files must be built on Orin** — not on Colab.
- **Google Drive is mandatory** on Colab Free for NAS checkpoint resume.
- System `python3` on Orin may not have TensorRT — use **conda** (`orin-tinynas` env).



## Concept mapping


| MIT TinyNAS / TinyEngine | This project                            |
| ------------------------ | --------------------------------------- |
| Two-stage NAS            | Evolutionary proxy → fine-tune (Colab)  |
| TinyEngine MCU codegen   | TensorRT on Orin GPU                    |
| INT8 inference           | TRT INT8 + calibration cache from Colab |




## License

Educational use. CIFAR-10 by Toronto; PyTorch/TensorRT per their licenses.