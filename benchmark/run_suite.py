#!/usr/bin/env python3
"""Benchmark TRT engines: CIFAR-10 val accuracy + latency."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Allow running from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from deploy.infer_trt import OrinEngine


CIFAR10_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR10_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def cifar_ready(data_dir: Path) -> bool:
  return (data_dir / "cifar-10-batches-py").is_dir()


def load_cifar10_test(data_dir: Path, max_samples: int | None = None):
  try:
    import torch
    import torchvision
    from torchvision import transforms
  except ImportError as exc:
    raise SystemExit("Install torch/torchvision in conda env for accuracy eval") from exc

  do_download = not cifar_ready(data_dir)
  if do_download:
    print(f"CIFAR-10 not found at {data_dir}/cifar-10-batches-py — downloading...")
  else:
    print(f"Using local CIFAR-10 at {data_dir}/cifar-10-batches-py")

  transform = transforms.Compose([
      transforms.ToTensor(),
      transforms.Normalize(tuple(CIFAR10_MEAN), tuple(CIFAR10_STD)),
  ])
  ds = torchvision.datasets.CIFAR10(
      root=str(data_dir), train=False, download=do_download, transform=transform
  )
  if max_samples:
    ds = torch.utils.data.Subset(ds, range(min(max_samples, len(ds))))

  loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
  return loader


def evaluate_accuracy(engine: OrinEngine, loader) -> float:
  correct = 0
  total = 0
  for images, labels in loader:
    x = images.numpy().astype(np.float32)
    logits = engine.forward(x)
    pred = int(np.argmax(logits))
    correct += int(pred == labels.item())
    total += 1
  return correct / max(total, 1)


def benchmark_engine(
    engine_path: Path,
    data_dir: Path,
    input_size: int = 32,
    max_samples: int | None = None,
    profile_runs: int = 200,
) -> dict:
  engine = OrinEngine(engine_path)
  loader = load_cifar10_test(data_dir, max_samples)
  acc = evaluate_accuracy(engine, loader)

  dummy = np.random.randn(1, 3, input_size, input_size).astype(np.float32)
  for _ in range(50):
    engine.forward(dummy)
  times = []
  for _ in range(profile_runs):
    t0 = time.perf_counter()
    engine.forward(dummy)
    times.append((time.perf_counter() - t0) * 1000.0)
  mean_ms = float(np.mean(times))

  return {
    "engine": engine_path.name,
    "top1_accuracy": acc,
    "mean_latency_ms": mean_ms,
    "fps": 1000.0 / mean_ms,
    "engine_size_bytes": engine_path.stat().st_size,
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
  parser.add_argument("--engines", type=Path, default=ROOT / "engines")
  parser.add_argument("--output", type=Path, default=ROOT / "results" / "benchmark.json")
  parser.add_argument("--max-samples", type=int, default=None, help="Limit val set for quick test")
  args = parser.parse_args()

  deploy_cfg = json.loads((args.artifacts / "deploy_orin.json").read_text())
  input_size = deploy_cfg.get("input_size", 32)
  data_dir = ROOT / "data" / "cifar10"

  results = []
  for plan in sorted(args.engines.glob("*.plan")):
    print(f"Benchmarking {plan.name}...")
    results.append(benchmark_engine(plan, data_dir, input_size, args.max_samples))

  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(results, indent=2))
  print(f"\nWrote {args.output}")
  for r in results:
    print(
        f"  {r['engine']}: acc={r['top1_accuracy']:.4f} "
        f"latency={r['mean_latency_ms']:.2f}ms fps={r['fps']:.1f}"
    )


if __name__ == "__main__":
  main()
