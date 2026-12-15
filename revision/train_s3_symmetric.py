#!/usr/bin/env python3
"""Train one S3 symmetric-randomness sensitivity run (Baseline or +P2).

Single-GPU S3 implementation (rank == -1); distributed multi-GPU execution is not validated.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import distributed
import ultralytics
from ultralytics import YOLO
from ultralytics.data.build import ContiguousDistributedSampler, InfiniteDataLoader
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import torch_distributed_zero_first

CONFIG_FILES = {
    "baseline": None,
    "p2": "configs/yolov8s-P2P3P4P5.yaml",
}
PRETRAINED = {
    "baseline": "yolov8s.pt",
    "p2": "yolov8s.pt",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def symmetric_seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


class SymmetricDetectionTrainer(DetectionTrainer):
    """Single-GPU DetectionTrainer that seeds train DataLoader generator & workers from args.seed."""

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)
        if int(rank) != -1:
            raise RuntimeError("SymmetricDetectionTrainer is validated for single-GPU execution only (rank == -1).")

        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)

        shuffle = True
        if getattr(dataset, "rect", False) and not np.all(dataset.batch_shapes == dataset.batch_shapes[0]):
            LOGGER.warning("'rect=True' is incompatible with DataLoader shuffle, setting shuffle=False")
            shuffle = False

        dataset_len = len(dataset)
        batch = min(batch_size, dataset_len)
        sampler = (
            None
            if rank == -1
            else distributed.DistributedSampler(dataset, shuffle=shuffle)
            if shuffle
            else ContiguousDistributedSampler(dataset)
        )
        samples = len(sampler) if sampler is not None else dataset_len
        drop_last = bool(self.args.compile) and bool(batch) and dataset_len % batch != 0
        batches = (samples // batch if drop_last else math.ceil(samples / batch)) if batch else 0
        nd = torch.cuda.device_count()
        nw = min(os.cpu_count() // max(nd, 1), self.args.workers, 0 if batches <= 1 else batches)

        generator = torch.Generator()
        generator.manual_seed(int(self.args.seed) + max(int(rank), 0))

        return InfiniteDataLoader(
            dataset=dataset,
            batch_size=batch,
            shuffle=shuffle and sampler is None,
            num_workers=nw,
            sampler=sampler,
            prefetch_factor=4 if nw > 0 else None,
            pin_memory=nd > 0,
            collate_fn=getattr(dataset, "collate_fn", None),
            worker_init_fn=symmetric_seed_worker,
            generator=generator,
            drop_last=drop_last,
        )


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/root/autodl-tmp/paper3/polyp-detection-reproducibility-protocol")
    ap.add_argument("--config", choices=["baseline", "p2"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", default="/root/autodl-tmp/paper3/data/ldpolyp/data.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default="/root/autodl-tmp/paper3/runs_s3_symmetric")
    ap.add_argument("--name", default=None)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def git_value(repo, *args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    args = parse_args()
    repo = Path(args.repo).resolve()
    project = Path(args.project).resolve()
    data_path = Path(args.data).resolve()
    os.chdir(repo)

    name = args.name or f"{args.config}_sym_seed{args.seed}"
    run_dir = project / name
    if run_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Run directory already exists (refusing to mix outputs): {run_dir}")
        shutil.rmtree(run_dir)

    set_global_seed(args.seed)

    cfg = CONFIG_FILES[args.config]
    cfg_path = (repo / cfg) if cfg else None
    weights_path = repo / PRETRAINED[args.config]
    if cfg_path:
        if not cfg_path.exists():
            raise FileNotFoundError(cfg_path)
        model = YOLO(str(cfg_path))
        model.load(str(weights_path))
    else:
        model = YOLO(str(weights_path))

    run_dir.mkdir(parents=True, exist_ok=False)
    meta_path = run_dir / "recovery_metadata.json"
    metadata = {
        "status": "started",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "code_commit": git_value(repo, "rev-parse", "HEAD"),
        "code_dirty": bool(git_value(repo, "status", "--porcelain")),
        "this_script_sha256": sha256_file(Path(__file__).resolve()),
        "pretrained_weights": str(weights_path),
        "pretrained_weights_sha256": sha256_file(weights_path),
        "config_yaml": str(cfg_path) if cfg_path else None,
        "config_yaml_sha256": sha256_file(cfg_path) if cfg_path else None,
        "data_yaml": str(data_path),
        "data_yaml_sha256": sha256_file(data_path),
        "settings": {
            "config": args.config,
            "seed": args.seed,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "patience": args.patience,
            "workers": args.workers,
            "device": args.device,
            "deterministic": True,
            "single_gpu_only": True,
            "pre_model_seeding": True,
            "dataloader_generator_seed": args.seed,
            "worker_init_fn": "torch.initial_seed() % 2**32",
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    try:
        model.train(
            trainer=SymmetricDetectionTrainer,
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            workers=args.workers,
            device=args.device,
            seed=args.seed,
            deterministic=True,
            cache="disk",
            val=True,
            plots=True,
            save_period=-1,
            name=name,
            project=str(project),
            exist_ok=True,
        )
        best_path = run_dir / "weights" / "best.pt"
        if not best_path.exists():
            raise FileNotFoundError(f"Training ended without {best_path}")
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        metadata["interrupted_at_utc"] = datetime.now(timezone.utc).isoformat()
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        raise
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["failed_at_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["error_type"] = type(exc).__name__
        metadata["error_message"] = str(exc)
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        raise

    metadata["status"] = "completed"
    metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["checkpoint"] = str(best_path)
    metadata["checkpoint_sha256"] = sha256_file(best_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Checkpoint ready: {best_path}")


if __name__ == "__main__":
    main()
