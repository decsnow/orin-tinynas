#!/usr/bin/env python3
"""Profile TensorRT engine latency on Orin."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from deploy.infer_trt import OrinEngine


def profile(engine_path: Path, input_shape: tuple, warmup: int = 100, runs: int = 1000) -> dict:
  engine = OrinEngine(engine_path)
  dummy = np.random.randn(*input_shape).astype(np.float32)

  for _ in range(warmup):
    engine.forward(dummy)

  times_ms = []
  for _ in range(runs):
    t0 = time.perf_counter()
    engine.forward(dummy)
    times_ms.append((time.perf_counter() - t0) * 1000.0)

  arr = np.array(times_ms)
  return {
    "engine": str(engine_path),
    "warmup": warmup,
    "runs": runs,
    "mean_ms": float(arr.mean()),
    "std_ms": float(arr.std()),
    "p50_ms": float(np.percentile(arr, 50)),
    "p99_ms": float(np.percentile(arr, 99)),
    "fps": float(1000.0 / arr.mean()),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--engine", type=Path, required=True)
  parser.add_argument("--input-size", type=int, default=32)
  parser.add_argument("--warmup", type=int, default=100)
  parser.add_argument("--runs", type=int, default=1000)
  parser.add_argument("--output", type=Path, default=None)
  args = parser.parse_args()

  shape = (1, 3, args.input_size, args.input_size)
  result = profile(args.engine, shape, args.warmup, args.runs)
  print(json.dumps(result, indent=2))
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
