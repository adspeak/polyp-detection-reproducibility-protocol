#!/usr/bin/env python3
"""Smoke test for S3 SymmetricDetectionTrainer via the real YOLO.train() setup path (GPU, 8 workers)."""

import hashlib
import os
import shutil
from pathlib import Path

from ultralytics import YOLO
from train_s3_symmetric import SymmetricDetectionTrainer, set_global_seed

REPO = Path("/root/autodl-tmp/paper3/polyp-detection-reproducibility-protocol")
DATA = "/root/autodl-tmp/paper3/data/ldpolyp/data.yaml"
TMP = Path("/tmp/s3_smoke")
N_BATCHES = 30


class _StopSmoke(Exception):
    pass


def probe(seed: int, run_idx: int, n_batches: int = N_BATCHES):
    os.chdir(REPO)
    run_dir = TMP / f"s{seed}_r{run_idx}"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    set_global_seed(seed)
    model = YOLO("yolov8s.pt")
    out = {}

    def on_train_start(trainer):
        loader = trainer.train_loader
        sample_paths, joint_hashes = [], []
        try:
            for i, batch in enumerate(loader):
                if i >= n_batches:
                    break
                sample_paths.extend([str(p) for p in batch["im_file"]])
                joint_hashes.append(
                    hashlib.sha256(batch["img"].contiguous().cpu().numpy().tobytes()).hexdigest()
                )
            out["num_workers"] = loader.num_workers
            out["batch_size"] = loader.batch_size
            out["sample_paths"] = sample_paths
            out["joint_hashes"] = joint_hashes
        finally:
            for name in ("train_loader", "test_loader"):
                dl = getattr(trainer, name, None)
                if dl is not None and hasattr(dl, "close"):
                    dl.close()
        raise _StopSmoke()

    model.add_callback("on_train_start", on_train_start)
    try:
        model.train(
            trainer=SymmetricDetectionTrainer,
            data=DATA,
            epochs=1,
            imgsz=1280,
            batch=16,
            workers=8,
            device="0",
            seed=seed,
            deterministic=True,
            cache="disk",
            val=False,
            plots=False,
            project=str(TMP),
            name=f"s{seed}_r{run_idx}",
            exist_ok=True,
            verbose=False,
        )
    except _StopSmoke:
        pass
    return out


def main():
    r42_1 = probe(42, 1)
    r42_2 = probe(42, 2)
    r43_1 = probe(43, 1)
    r43_2 = probe(43, 2)
    runs = [r42_1, r42_2, r43_1, r43_2]

    assert all(r["num_workers"] == 8 for r in runs), f"Expected 8 workers, got {[r['num_workers'] for r in runs]}"
    assert all(len(r["joint_hashes"]) == N_BATCHES for r in runs), (
        f"Expected {N_BATCHES} batches, got {[len(r['joint_hashes']) for r in runs]}"
    )

    checks = [
        r42_1["sample_paths"] == r42_2["sample_paths"],
        r42_1["joint_hashes"] == r42_2["joint_hashes"],
        r43_1["sample_paths"] == r43_2["sample_paths"],
        r43_1["joint_hashes"] == r43_2["joint_hashes"],
        r42_1["sample_paths"] != r43_1["sample_paths"],
        r42_1["joint_hashes"] != r43_1["joint_hashes"],
    ]
    print("num_workers:", r42_1["num_workers"], "batch_size:", r42_1["batch_size"])
    print("checks (42_order, 42_joint, 43_order, 43_joint, diff_order, diff_joint):", checks)
    assert all(checks), f"S3 smoke test failed: {checks}"
    print("ALL SIX CHECKS PASSED")


if __name__ == "__main__":
    main()
