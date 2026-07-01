#!/usr/bin/env python3
"""Build TensorRT engines from ONNX on Orin (JetPack 6)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import tensorrt as trt
except ImportError as exc:
    raise SystemExit(
        "TensorRT not found. Run: bash scripts/orin/00_verify_env.sh\n"
        "See STUDENT_GUIDE.md — JetPack TensorRT + conda setup."
    ) from exc

from deploy.cuda_runtime import CudaRuntime

LOGGER = trt.Logger(trt.Logger.WARNING)


class Calibrator(trt.IInt8EntropyCalibrator2):
  def __init__(self, cache_path: Path, calib_data: np.ndarray):
    super().__init__()
    self.cache_path = str(cache_path)
    self.data = np.ascontiguousarray(calib_data.astype(np.float32))
    self.batch_size = self.data.shape[0]
    self.current = 0
    self.cuda = CudaRuntime()
    self.d_input = self.cuda.malloc(self.data[0].nbytes)

  def get_batch_size(self):
    return 1

  def get_batch(self, names):
    if self.current >= self.batch_size:
      return None
    batch = self.data[self.current : self.current + 1]
    self.cuda.memcpy_htod(self.d_input, batch)
    self.current += 1
    return [self.d_input]

  def read_calibration_cache(self):
    p = Path(self.cache_path)
    if p.exists():
      return p.read_bytes()
    return None

  def write_calibration_cache(self, cache):
    Path(self.cache_path).write_bytes(cache)


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    calib_npy: Path | None,
    workspace_gb: float = 1.0,
) -> None:
  builder = trt.Builder(LOGGER)
  network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
  network = builder.create_network(network_flags)
  parser = trt.OnnxParser(network, LOGGER)

  onnx_bytes = onnx_path.read_bytes()
  if not parser.parse(onnx_bytes):
    for i in range(parser.num_errors):
      print(parser.get_error(i), file=sys.stderr)
    raise RuntimeError(f"Failed to parse ONNX: {onnx_path}")

  config = builder.create_builder_config()
  config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))

  if precision == "fp16":
    if builder.platform_has_fast_fp16:
      config.set_flag(trt.BuilderFlag.FP16)
  elif precision == "int8":
    if not builder.platform_has_fast_int8:
      raise RuntimeError("INT8 not supported on this platform")
    config.set_flag(trt.BuilderFlag.INT8)
    if calib_npy is None or not calib_npy.exists():
      raise FileNotFoundError(f"INT8 requires calibration cache: {calib_npy}")
    calib = np.load(calib_npy)
    cache_path = engine_path.with_suffix(".calib")
    config.int8_calibrator = Calibrator(cache_path, calib)
  elif precision != "fp32":
    raise ValueError(f"Unknown precision: {precision}")

  serialized = builder.build_serialized_network(network, config)
  if serialized is None:
    raise RuntimeError(f"Engine build failed: {onnx_path} ({precision})")

  engine_path.parent.mkdir(parents=True, exist_ok=True)
  engine_path.write_bytes(serialized)
  print(f"Wrote {engine_path} ({precision})")


def main() -> None:
  parser = argparse.ArgumentParser(description="Build TensorRT engine from ONNX")
  parser.add_argument("--onnx", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp16")
  parser.add_argument("--calib", type=Path, default=None, help="calib_cache.npy for INT8")
  parser.add_argument("--deploy-config", type=Path, default=None)
  args = parser.parse_args()

  if args.deploy_config and args.deploy_config.exists():
    cfg = json.loads(args.deploy_config.read_text())
    print(f"Deploy config: input={cfg.get('input_size')}, classes={cfg.get('num_classes')}")

  build_engine(args.onnx, args.output, args.precision, args.calib)


if __name__ == "__main__":
  main()
