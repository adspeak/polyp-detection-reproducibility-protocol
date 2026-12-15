import hashlib
import json
import shutil
import tarfile
from pathlib import Path

ROOT = Path("/root/autodl-tmp/paper3")
OUT = ROOT / "release_v1.2.0"
CACHE = ROOT / "evaluation/cache/ldpolyp"
ANALYSIS = ROOT / "evaluation/analysis"

SEEDS = range(42, 50)

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

require(not OUT.exists(),
        "Release directory already exists; refusing to overwrite")

s2 = [
    ROOT / "runs_s2_320" / f"baseline320_seed{s}"
    for s in SEEDS
]

s3 = [
    ROOT / "runs_s3_symmetric" / f"{cfg}_sym_seed{s}"
    for cfg in ("baseline", "p2")
    for s in SEEDS
]

weights_s2 = [r / "weights/best.pt" for r in s2]
weights_s3 = [r / "weights/best.pt" for r in s3]

cache_files = []
records = []
audit = []

for run in s2 + s3:
    weight = run / "weights/best.pt"
    require(weight.is_file(), f"Missing: {weight}")

    weight_sha = sha256(weight)
    tag = run.parent.name + "__" + run.name

    for name in (
        "args.yaml",
        "results.csv",
        "recovery_metadata.json"
    ):
        path = run / name
        require(path.is_file(), f"Missing: {path}")
        records.append(path)

    for split in ("test", "val"):
        jp = CACHE / split / (tag + ".json")
        zp = CACHE / split / (tag + ".npz")

        require(jp.is_file(), f"Missing: {jp}")
        require(zp.is_file(), f"Missing: {zp}")

        meta = json.loads(jp.read_text())

        require(meta["tag"] == tag,
                f"Tag mismatch: {jp}")

        require(meta["split"] == split,
                f"Split mismatch: {jp}")

        require(meta["checkpoint_sha256"] == weight_sha,
                f"Weight hash mismatch: {jp}")

        cache_sha = sha256(zp)

        require(meta["npz_sha256"] == cache_sha,
                f"NPZ hash mismatch: {zp}")

        cache_files.extend([jp, zp])

        audit.append({
            "tag": tag,
            "split": split,
            "weight": str(weight.relative_to(ROOT)),
            "weight_sha256": weight_sha,
            "npz": str(zp.relative_to(ROOT)),
            "npz_sha256": cache_sha
        })

require(len(weights_s2) == 8, "Incorrect S2 count")
require(len(weights_s3) == 16, "Incorrect S3 count")
require(len(cache_files) == 96, "Incorrect cache count")
require(len(audit) == 48, "Incorrect audit count")

analysis_names = [
    "ap_cost_s2_20261215",
    "ap_cost_s3_20261215",
    "pairing_check_s2_320_1280_20261215",
    "pairing_check_s2_320_640_20261215",
    "s2_1280_vs_320_20261215",
    "s2_640_vs_320_20261215",
    "s3_regression_check_20261215",
    "s3_symmetric_20261215"
]

analysis_files = []

for name in analysis_names:
    d = ANALYSIS / name
    require(d.is_dir(), f"Missing: {d}")
    analysis_files.extend(
        p for p in sorted(d.rglob("*")) if p.is_file()
    )

code_names = [
    "analysis_ap_cost.py",
    "analysis_replication.py",
    "analysis_s2_640vs320.py",
    "analysis_s3_reuse.py",
    "cache_predictions.py",
    "check_init_g7.py",
    "check_public_vs_cache.py",
    "run_s2_320.sh",
    "run_s3_symmetric.sh",
    "smoke_test_s3.py",
    "train_paper3.py",
    "train_s3_symmetric.py",
    "package_release_v120.py"
]

code = [ROOT / "tools" / n for n in code_names]

code.extend([
    ROOT / "data/size_thresholds.npy",
    ROOT / "data/ldpolyp/data.yaml",
    ROOT / "polyp-detection-reproducibility-protocol"
           / "evaluation/multiseed_eval.py",
    ROOT / "polyp-detection-reproducibility-protocol"
           / "evaluation/crossover_fp_analysis.py"
])

# Include model YAML configurations from the original repository.
repo = ROOT / "polyp-detection-reproducibility-protocol"

code.extend(
    p for p in sorted(repo.rglob("*.yaml"))
    if ".git" not in p.parts
)

for path in code:
    require(path.is_file(), f"Missing: {path}")

evidence = []

for pattern in (
    "S2*.txt",
    "S3*.txt",
    "S3_statistics_verification_20261215.tar.gz",
    "s2_320_20261215.log",
    "s3_symmetric_20261215.log",
    "release_v1.2.0_inventory.txt"
):
    evidence.extend(
        p for p in ROOT.glob(pattern) if p.is_file()
    )

all_inputs = sorted(set(
    weights_s2 + weights_s3 +
    cache_files + records +
    analysis_files + code + evidence
))

input_bytes = sum(p.stat().st_size for p in all_inputs)

free = shutil.disk_usage(ROOT).free

print("Input size (GiB):", input_bytes / 1024**3)
print("Free space (GiB):", free / 1024**3)

require(
    free > input_bytes + 512 * 1024**2,
    "Insufficient free space for safe packaging"
)

OUT.mkdir()

audit_path = OUT / "release_integrity_audit.json"

audit_path.write_text(json.dumps({
    "s2_checkpoints": 8,
    "s3_checkpoints": 16,
    "verified_npz": 48,
    "cache_records": audit
}, indent=2))

def make_archive(name, paths, mode):
    target = OUT / name

    paths = sorted(set(paths))

    with tarfile.open(target, mode) as tf:
        for p in paths:
            tf.add(
                p,
                arcname=str(p.relative_to(ROOT)),
                recursive=False
            )

    with tarfile.open(target, "r:*") as tf:
        actual = {
            m.name for m in tf.getmembers()
            if m.isfile()
        }

        expected = {
            str(p.relative_to(ROOT))
            for p in paths
        }

        require(actual == expected,
                f"Archive member mismatch: {name}")

    require(
        target.stat().st_size < 2 * 1024**3,
        f"Archive exceeds GitHub single-file limit: {name}"
    )

    print(
        "PASS:", name,
        "files:", len(paths),
        "size MiB:",
        round(target.stat().st_size / 1024**2, 2)
    )

    return target

archives = [
    make_archive(
        "weights_runs_s2_320.tar",
        weights_s2,
        "w"
    ),

    make_archive(
        "weights_runs_s3_symmetric.tar",
        weights_s3,
        "w"
    ),

    make_archive(
        "cache_and_analysis_s2_s3.tar.gz",
        cache_files + records + analysis_files +
        evidence + [audit_path],
        "w:gz"
    ),

    make_archive(
        "code_s2_s3.tar.gz",
        code,
        "w:gz"
    )
]

sums = OUT / "SHA256SUMS_v1.2.0.txt"

sums.write_text("".join(
    sha256(p) + "  " + p.name + "\n"
    for p in archives
))

print()
print(sums.read_text())
print("RELEASE PACKAGING PASSED")
print("Output:", OUT)
