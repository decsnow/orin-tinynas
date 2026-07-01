#!/usr/bin/env python3
"""
TinyNAS-style training for any Linux GPU server.
NAS + fine-tune + ONNX export + artifacts.zip (no Colab / Drive dependencies).

Usage:
  pip install onnx onnxsim tqdm
  python train.py --tier pro --work-dir /root/orin-tinynas
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TIER_PRESETS = {
    "free": {
        "pop_size": 20,
        "num_generations": 8,
        "proxy_epochs": 5,
        "top_k": 3,
        "target_epochs": 100,
    },
    "pro": {
        "pop_size": 50,
        "num_generations": 20,
        "proxy_epochs": 10,
        "top_k": 10,
        "target_epochs": 200,
    },
}

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]

BLOCK_CHOICES = [1, 2, 3]
EXPAND_CHOICES = [3, 4, 6]
CHANNEL_CHOICES = [16, 24, 32, 48, 64]
WIDTH_CHOICES = [0.5, 0.75, 1.0]
NUM_STAGES = 4


def build_config(tier: str, work_dir: Path, data_dir: Path, resume: bool) -> Dict[str, Any]:
    cfg = {
        "TIER": tier,
        "seed": 42,
        "num_classes": 10,
        "input_size": 32,
        "data_dir": str(data_dir),
        "work_dir": str(work_dir),
        "min_params": 100_000,
        "max_params": 2_500_000,
        "mutation_rate": 0.15,
        "calib_images": 256,
        "onnx_opset": 17,
        "resume": resume,
    }
    cfg.update(TIER_PRESETS[tier])
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _make_divisible(v: int, divisor: int = 8) -> int:
    return max(divisor, int(v + divisor / 2) // divisor * divisor)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class MBConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, expand: int, stride: int = 1):
        super().__init__()
        hidden = in_ch * expand
        self.use_residual = stride == 1 and in_ch == out_ch
        layers: List[nn.Module] = []
        if expand != 1:
            layers += [
                nn.Conv2d(in_ch, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
            ]
        else:
            hidden = in_ch
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return out + x if self.use_residual else out


class SubNet(nn.Module):
    def __init__(self, genome: Dict, num_classes: int = 10):
        super().__init__()
        wm = genome["width_mult"]
        layers: List[nn.Module] = []
        in_ch = _make_divisible(int(32 * wm))
        layers += [
            nn.Conv2d(3, in_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
        ]
        for i, st in enumerate(genome["stages"]):
            out_ch = _make_divisible(int(st["channels"] * wm))
            stride = 2 if i > 0 else 1
            for b in range(st["blocks"]):
                s = stride if b == 0 else 1
                layers.append(MBConv(in_ch, out_ch, st["expand"], stride=s))
                in_ch = out_ch
                stride = 1
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(self.pool(x).flatten(1))


class MobileNetV2Baseline(nn.Module):
    def __init__(self, num_classes: int = 10, width_mult: float = 0.35):
        super().__init__()
        cfg = [
            [1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2],
            [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1],
        ]
        layers: List[nn.Module] = []
        in_ch = _make_divisible(int(32 * width_mult))
        layers += [
            nn.Conv2d(3, in_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
        ]
        for t, c, n, s in cfg:
            out_ch = _make_divisible(int(c * width_mult))
            for i in range(n):
                layers.append(MBConv(in_ch, out_ch, t, stride=s if i == 0 else 1))
                in_ch = out_ch
        self.features = nn.Sequential(*layers)
        out_ch = _make_divisible(int(1280 * width_mult))
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(out_ch, num_classes)

    def forward(self, x):
        x = self.conv(self.features(x))
        return self.classifier(self.pool(x).flatten(1))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# NAS helpers
# ---------------------------------------------------------------------------
def random_genome() -> Dict[str, Any]:
    return {
        "stages": [
            {
                "blocks": random.choice(BLOCK_CHOICES),
                "expand": random.choice(EXPAND_CHOICES),
                "channels": random.choice(CHANNEL_CHOICES),
            }
            for _ in range(NUM_STAGES)
        ],
        "width_mult": random.choice(WIDTH_CHOICES),
    }


def mutate_genome(genome: Dict, rate: float) -> Dict:
    g = copy.deepcopy(genome)
    if random.random() < rate:
        g["width_mult"] = random.choice(WIDTH_CHOICES)
    for s in g["stages"]:
        if random.random() < rate:
            s["blocks"] = random.choice(BLOCK_CHOICES)
        if random.random() < rate:
            s["expand"] = random.choice(EXPAND_CHOICES)
        if random.random() < rate:
            s["channels"] = random.choice(CHANNEL_CHOICES)
    return g


def crossover(a: Dict, b: Dict) -> Dict:
    child = {"stages": [], "width_mult": random.choice([a["width_mult"], b["width_mult"]])}
    for i in range(NUM_STAGES):
        src = a if random.random() < 0.5 else b
        child["stages"].append(copy.deepcopy(src["stages"][i]))
    return child


def genome_valid(genome: Dict, cfg: Dict) -> Tuple[bool, int]:
    try:
        n = count_params(SubNet(genome, cfg["num_classes"]))
        return cfg["min_params"] <= n <= cfg["max_params"], n
    except Exception:
        return False, 0


def cifar_ready(data_dir: Path) -> bool:
    """True if CIFAR-10 is already extracted (manual upload or prior download)."""
    return (Path(data_dir) / "cifar-10-batches-py").is_dir()


def get_dataloaders(cfg: Dict, batch_size: int = 128):
    data_dir = Path(cfg["data_dir"])
    do_download = not cifar_ready(data_dir)
    if do_download:
        print(f"CIFAR-10 not found under {data_dir}/cifar-10-batches-py — will download.")
    else:
        print(f"Using existing CIFAR-10 at {data_dir}/cifar-10-batches-py (no download).")

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    train_ds = torchvision.datasets.CIFAR10(
        str(data_dir), train=True, download=do_download, transform=train_tf
    )
    val_ds = torchvision.datasets.CIFAR10(
        str(data_dir), train=False, download=do_download, transform=val_tf
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader, train_ds


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float = 0.05,
    tag: str = "model",
) -> Tuple[float, Dict]:
    model = model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_acc, best_state = 0.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        sched.step()
        acc = evaluate(model, val_loader, device)
        if acc > best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())
        if ep == epochs or ep % max(1, epochs // 5) == 0:
            print(f"  [{tag}] epoch {ep}/{epochs} val_acc={acc:.4f} best={best_acc:.4f}")
    model.load_state_dict(best_state)
    return best_acc, best_state


def fitness(genome, train_loader, val_loader, device, cfg):
    ok, n_params = genome_valid(genome, cfg)
    if not ok:
        return {"genome": genome, "val_acc": 0.0, "params": n_params, "fitness": -1.0}
    model = SubNet(genome, cfg["num_classes"])
    acc, _ = train_model(
        model, train_loader, val_loader, device,
        epochs=cfg["proxy_epochs"], tag="proxy",
    )
    fit = acc - 0.1 * np.log10(max(n_params, 1))
    return {"genome": genome, "val_acc": acc, "params": n_params, "fitness": float(fit)}


def tournament_select(pop: List[Dict], k: int = 3) -> Dict:
    return max(random.sample(pop, min(k, len(pop))), key=lambda x: x["fitness"])


def save_search_state(path: Path, population, generation, all_candidates, cfg):
    path.write_text(json.dumps({
        "generation": generation,
        "population": population,
        "all_candidates": all_candidates,
        "config": cfg,
    }, indent=2))


def load_search_state(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    return None


def run_evolution(train_loader, val_loader, device, cfg, state_path: Path):
    all_candidates: List[Dict] = []
    start_gen = 0
    population: List[Dict] = []

    if cfg["resume"]:
        saved = load_search_state(state_path)
        if saved:
            population = saved["population"]
            all_candidates = saved["all_candidates"]
            start_gen = saved["generation"] + 1
            print(f"Resuming from generation {start_gen} ({len(all_candidates)} candidates)")

    if not population:
        print("Initializing population...")
        while len(population) < cfg["pop_size"]:
            g = random_genome()
            if genome_valid(g, cfg)[0]:
                population.append(g)

    for gen in range(start_gen, cfg["num_generations"]):
        print(f"\n=== Generation {gen + 1}/{cfg['num_generations']} ===")
        scored = []
        for i, g in enumerate(population):
            key = json.dumps(g, sort_keys=True)
            prev = next((c for c in all_candidates if json.dumps(c["genome"], sort_keys=True) == key), None)
            if prev:
                entry = prev
                print(f"  cached {i+1}: acc={entry['val_acc']:.4f}")
            else:
                print(f"  evaluating {i+1}/{len(population)}...")
                entry = fitness(g, train_loader, val_loader, device, cfg)
                all_candidates.append(entry)
            scored.append(entry)

        scored.sort(key=lambda x: x["fitness"], reverse=True)
        population = [s["genome"] for s in scored[: cfg["pop_size"]]]
        save_search_state(state_path, population, gen, all_candidates, cfg)
        print(f"  best: acc={scored[0]['val_acc']:.4f} params={scored[0]['params']}")

        next_pop = [scored[i]["genome"] for i in range(min(4, len(scored)))]
        while len(next_pop) < cfg["pop_size"]:
            p1, p2 = tournament_select(scored), tournament_select(scored)
            child = mutate_genome(crossover(p1["genome"], p2["genome"]), cfg["mutation_rate"])
            if genome_valid(child, cfg)[0]:
                next_pop.append(child)
        population = next_pop

    return sorted(all_candidates, key=lambda x: x["fitness"], reverse=True)


def export_onnx(model: nn.Module, path: Path, input_size: int, opset: int):
    import onnx
    from onnxsim import simplify

    model.eval().cpu()
    dummy = torch.randn(1, 3, input_size, input_size)
    tmp = path.with_suffix(".tmp.onnx")
    torch.onnx.export(model, dummy, str(tmp), opset_version=opset,
                      input_names=["input"], output_names=["output"])
    m = onnx.load(str(tmp))
    m_simp, ok = simplify(m)
    onnx.save(m_simp if ok else m, str(path))
    tmp.unlink(missing_ok=True)
    print(f"ONNX: {path} ({path.stat().st_size // 1024} KB)")


def package_artifacts(artifacts: Path, zip_path: Path):
    manifest = ["Orin TinyNAS artifacts", ""]
    for f in sorted(artifacts.rglob("*")):
        if f.is_file():
            h = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
            manifest.append(f"{f.relative_to(artifacts)}\t{f.stat().st_size}\t{h}")
    (artifacts / "STUDENT_MANIFEST.txt").write_text("\n".join(manifest))

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in artifacts.rglob("*"):
            if f.is_file():
                zf.write(f, arcname=f"artifacts/{f.relative_to(artifacts)}")
    print(f"Package: {zip_path} ({zip_path.stat().st_size // 1024} KB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["free", "pro"], default="pro")
    parser.add_argument("--work-dir", type=Path, default=Path("/root/orin-tinynas"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    work_dir = args.work_dir
    data_dir = args.data_dir or (work_dir / "data" / "cifar10")
    ckpt_dir = work_dir / "checkpoints"
    artifacts = work_dir / "artifacts"
    state_path = work_dir / "search_state.json"

    for d in [work_dir, ckpt_dir, artifacts, data_dir,
              artifacts / "onnx", artifacts / "checkpoints", artifacts / "calibration"]:
        d.mkdir(parents=True, exist_ok=True)

    cfg = build_config(args.tier, work_dir, data_dir, resume=not args.no_resume)
    set_seed(cfg["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | tier={args.tier}")
    print(json.dumps(cfg, indent=2))

    train_loader, val_loader, train_ds = get_dataloaders(cfg)

    ranked = run_evolution(train_loader, val_loader, device, cfg, state_path)
    (artifacts / "nas_candidates.json").write_text(json.dumps(ranked, indent=2))

    top_k = cfg["top_k"]
    subnet_results = []
    subnet_ckpts: Dict[int, Path] = {}

    for i, cand in enumerate(ranked[:top_k]):
        print(f"\n=== Fine-tune subnet {i} ===")
        model = SubNet(cand["genome"], cfg["num_classes"])
        acc, state = train_model(
            model, train_loader, val_loader, device,
            epochs=cfg["target_epochs"], tag=f"subnet_{i}",
        )
        p = ckpt_dir / f"subnet_{i}.pt"
        torch.save({"state_dict": state, "genome": cand["genome"], "val_acc": acc}, p)
        subnet_ckpts[i] = p
        subnet_results.append({
            "id": i, "genome": cand["genome"], "params": cand["params"],
            "proxy_acc": cand["val_acc"], "target_acc": acc,
        })

    print("\n=== Fine-tune MobileNetV2 baseline ===")
    baseline = MobileNetV2Baseline(cfg["num_classes"])
    b_acc, b_state = train_model(
        baseline, train_loader, val_loader, device,
        epochs=cfg["target_epochs"], tag="mobilenetv2",
    )
    baseline_path = ckpt_dir / "mobilenetv2_baseline.pt"
    torch.save({"state_dict": b_state, "val_acc": b_acc}, baseline_path)

    best_idx = max(range(len(subnet_results)), key=lambda j: subnet_results[j]["target_acc"])
    best = subnet_results[best_idx]
    best_ckpt = torch.load(subnet_ckpts[best_idx], map_location="cpu")

    best_model = SubNet(best_ckpt["genome"], cfg["num_classes"])
    best_model.load_state_dict(best_ckpt["state_dict"])
    export_onnx(best_model, artifacts / "onnx" / "subnet_best.onnx", cfg["input_size"], cfg["onnx_opset"])

    baseline_model = MobileNetV2Baseline(cfg["num_classes"])
    baseline_model.load_state_dict(torch.load(baseline_path, map_location="cpu")["state_dict"])
    export_onnx(baseline_model, artifacts / "onnx" / "mobilenetv2_baseline.onnx", cfg["input_size"], cfg["onnx_opset"])

    for i, p in subnet_ckpts.items():
        shutil.copy(p, artifacts / "checkpoints" / f"subnet_{i}.pt")
    shutil.copy(baseline_path, artifacts / "checkpoints" / "mobilenetv2_baseline.pt")

    calib_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    calib_raw = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=False, transform=calib_tf)
    idxs = random.sample(range(len(calib_raw)), cfg["calib_images"])
    calib = np.stack([calib_raw[j][0].numpy() for j in idxs]).astype(np.float32)
    np.save(artifacts / "calibration" / "calib_cache.npy", calib)

    deploy = {
        "input_size": cfg["input_size"],
        "num_classes": cfg["num_classes"],
        "mean": CIFAR10_MEAN,
        "std": CIFAR10_STD,
        "best_subnet_id": best_idx,
        "best_genome": best_ckpt["genome"],
        "best_val_acc": best["target_acc"],
    }
    (artifacts / "deploy_orin.json").write_text(json.dumps(deploy, indent=2))
    (artifacts / "best_genome.json").write_text(json.dumps(best_ckpt["genome"], indent=2))
    if state_path.exists():
        shutil.copy(state_path, artifacts / "search_state.json")

    zip_path = work_dir / "artifacts.zip"
    package_artifacts(artifacts, zip_path)

    print("\n=== DONE ===")
    print(f"Best subnet {best_idx}: acc={best['target_acc']:.4f}")
    print(f"Artifacts: {artifacts}")
    print(f"Zip: {zip_path}")
    for r in subnet_results:
        print(f"  subnet_{r['id']}: target_acc={r['target_acc']:.4f} params={r['params']}")


if __name__ == "__main__":
    main()
