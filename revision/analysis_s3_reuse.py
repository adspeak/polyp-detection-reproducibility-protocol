"""S3 evaluation using the original Paper3 evaluation code.

Modes:
  regression: reproduce the original retrained +P2 comparison.
  s3: evaluate the symmetric-randomness sensitivity experiment.

No training or GPU inference is performed.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import scipy


ROOT = Path("/root/autodl-tmp/paper3")
TOOLS = ROOT / "tools"
REPO = ROOT / "polyp-detection-reproducibility-protocol"
CACHE = ROOT / "evaluation/cache/ldpolyp"
DATA = ROOT / "data/ldpolyp"
THR = ROOT / "data/size_thresholds.npy"
ANALYSIS = ROOT / "evaluation/analysis"

G1 = ROOT / "evaluation/public_check/20261105_135026"
OLD_STATS = (
    ANALYSIS / "replication_20261105/replication_analysis.json"
)

SEEDS = list(range(42, 50))
STRATA = ("small", "medium", "large")
S3_DOI = "10.6084/m9.figshare.35320576"

EXPECTED = {
    REPO / "evaluation/multiseed_eval.py":
        "3cac5bf9bcbcf37844547bdc0430060ff13fc767940cd139a4bda99abab43559",
    TOOLS / "analysis_replication.py":
        "422cc35eb639096d6b5ecb5accdf8005a3c08c8574dbeb4b3cdfc2ab03496993",
    TOOLS / "check_public_vs_cache.py":
        "a0614fe9c7447830fda0255568d8d3484a8e0b7ff4396f9f22b03a997537f883",
    THR:
        "bbc0d35632dc2b0c394ce12a3818e820eede1cd08588d9634aebf6d21ef038ee",
}


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(
        name, str(path)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=["regression", "s3"]
    )
    args = ap.parse_args()

    mode = args.mode

    if mode == "regression":
        project = "runs"
        pattern = "{cfg}_seed{seed}"
        out = ANALYSIS / "s3_regression_check_20261215"
    else:
        project = "runs_s3_symmetric"
        pattern = "{cfg}_sym_seed{seed}"
        out = ANALYSIS / "s3_symmetric_20261215"

    require(
        not out.exists(),
        "Output directory already exists: " + str(out)
    )

    # 1. Verify the original evaluation code.

    source_hashes = {}

    for path, expected in EXPECTED.items():
        actual = sha256_file(path)

        require(
            actual == expected,
            "Source hash mismatch: " + str(path)
        )

        source_hashes[str(path)] = actual
        print("PASS source:", path.name)

    # 2. Check the historical real-inference/cache replay.

    g1_check = load_json(G1 / "replay/check_record.json")
    g1_real = load_json(G1 / "multiseed_p2.json")
    g1_replay = load_json(G1 / "replay/multiseed_p2.json")

    require(
        g1_check.get("all_identical") is True,
        "Historical G1 replay check was not successful"
    )

    require(
        g1_real["per_seed"] == g1_replay["per_seed"],
        "Historical real/replayed recall differs"
    )

    if mode == "s3":
        reg_path = (
            ANALYSIS /
            "s3_regression_check_20261215/result.json"
        )

        reg = load_json(reg_path)

        require(
            reg.get("regression_passed") is True,
            "Run and pass regression mode first"
        )

        require(
            reg["source_hashes"] == source_hashes,
            "Source changed after regression"
        )

        require(
            reg["driver_sha256"] == sha256_file(__file__),
            "Driver changed after regression"
        )

    # 3. Reuse the original CPU-only cache reader.

    cpc = load_module(
        TOOLS / "check_public_vs_cache.py", "cpc"
    )

    rep = load_module(
        TOOLS / "analysis_replication.py", "rep"
    )

    stand_in = types.ModuleType("ultralytics")
    stand_in.YOLO = cpc.CachedYOLO
    sys.modules["ultralytics"] = stand_in

    ms = load_module(
        REPO / "evaluation/multiseed_eval.py",
        "public_multiseed"
    )

    require(
        "torch" not in sys.modules,
        "Unexpected torch import"
    )

    # 4. Select exactly the intended checkpoints and caches.

    index = {}
    plans = {"baseline": [], "p2": []}
    audit = []
    signatures = {}

    historical_meta = load_json(
        CACHE / "test/runs__baseline_seed42.json"
    )

    for cfg in ("baseline", "p2"):
        for seed in SEEDS:

            run = pattern.format(cfg=cfg, seed=seed)
            tag = project + "__" + run

            relative = (
                project + "/" + run + "/weights/best.pt"
            )

            ckpt = ROOT / relative
            ckpt_sha = sha256_file(ckpt)

            splits = (
                ("test", "val")
                if mode == "s3" else ("test",)
            )

            for split in splits:

                jp = CACHE / split / (tag + ".json")
                zp = CACHE / split / (tag + ".npz")

                r = load_json(jp)

                require(r["tag"] == tag, tag + ": wrong tag")
                require(r["split"] == split, tag + ": wrong split")

                require(
                    r["checkpoint_sha256"] == ckpt_sha,
                    tag + ": checkpoint hash mismatch"
                )

                require(
                    r["npz_sha256"] == sha256_file(zp),
                    tag + ": cache hash mismatch"
                )

                require(
                    int(r["train_args"]["seed"]) == seed,
                    tag + ": wrong seed"
                )

                require(
                    r["train_args"]["imgsz"] == 1280,
                    tag + ": wrong training resolution"
                )

                require(
                    Path(r["dataset"]).resolve() == DATA.resolve(),
                    tag + ": wrong dataset"
                )

                expected_n = 1570 if split == "test" else 402

                require(
                    r["n_images"] == expected_n,
                    tag + ": wrong image count"
                )

                expected_settings = {
                    "imgsz": 1280,
                    "conf": 0.001,
                    "iou": 0.7,
                    "max_det": 300,
                    "half": False,
                    "batch": 1
                }

                for k, v in expected_settings.items():
                    require(
                        r["settings"].get(k) == v,
                        tag + ": setting mismatch " + k
                    )

                if mode == "s3":
                    require(
                        r["addendum_doi"] == S3_DOI,
                        tag + ": wrong registration DOI"
                    )

                sig = (
                    r["image_list_sha256"],
                    r["labels_sha256"]
                )

                if split not in signatures:
                    signatures[split] = sig

                require(
                    sig == signatures[split],
                    tag + ": inconsistent image/label hashes"
                )

                if split == "test":
                    require(
                        sig == (
                            historical_meta["image_list_sha256"],
                            historical_meta["labels_sha256"]
                        ),
                        tag + ": test data differs from original"
                    )

                r["_npz"] = str(zp)

                audit.append({
                    "tag": tag,
                    "split": split,
                    "checkpoint_sha256": ckpt_sha,
                    "npz_sha256": r["npz_sha256"],
                    "metadata_sha256": sha256_file(jp),
                    "n_images": r["n_images"],
                    "images_at_max_det":
                        r.get("images_at_max_det"),
                    "boxes_with_conf_exactly_0.25":
                        r.get("boxes_with_conf_exactly_0.25")
                })

                if split == "test":
                    require(
                        ckpt_sha not in index,
                        "Duplicate checkpoint SHA256"
                    )

                    index[ckpt_sha] = r

                    plans[cfg].append({
                        "seed": seed,
                        "tag": tag,
                        "checkpoint": relative,
                        "checkpoint_sha256": ckpt_sha,
                        "npz_sha256": r["npz_sha256"]
                    })

    require(len(index) == 16, "Expected 16 test models")

    require(
        len(audit) == (32 if mode == "s3" else 16),
        "Unexpected cache record count"
    )

    # Verify actual image ordering and dimensions.

    names0 = None
    hw0 = None

    for r in index.values():
        with np.load(r["_npz"]) as z:
            names = list(z["names"])
            hw = z["orig_hw"].copy()

            require(
                len(names) == 1570,
                "Invalid test NPZ image count"
            )

            if names0 is None:
                names0, hw0 = names, hw
            else:
                require(names == names0, "Image order mismatch")

                require(
                    np.array_equal(hw, hw0),
                    "Image dimensions mismatch"
                )

    disk_names = sorted(
        p.name for p in (DATA / "images/test").glob("*.jpg")
    )

    require(
        list(map(str, names0)) == disk_names,
        "Current test image names differ from cache"
    )

    print("PASS checkpoints:", len(index))
    print("PASS cache records:", len(audit))

    # 5. Invoke the unchanged public evaluation script.

    cpc.CachedYOLO.index = index
    cpc.CachedYOLO.split = "test"
    cpc.CachedYOLO.dataset = str(DATA.resolve())
    cpc.CachedYOLO.used = {}

    out.mkdir(parents=True)

    ms_out = out / "multiseed.json"

    argv = [
        str(REPO / "evaluation/multiseed_eval.py"),
        "--dataset", str(DATA),
        "--weights-dir", str(ROOT),
        "--thresholds", str(THR),
        "--imgsz", "1280",
        "--conf", "0.25",
        "--iou-match", "0.5",
        "--baseline",
    ] + [
        p["checkpoint"] for p in plans["baseline"]
    ] + [
        "--candidate"
    ] + [
        p["checkpoint"] for p in plans["p2"]
    ] + [
        "--seeds"
    ] + [
        str(s) for s in SEEDS
    ] + [
        "--out", str(ms_out)
    ]

    old_argv = sys.argv

    try:
        sys.argv = argv

        with open(out / "multiseed.log", "w") as f:
            with contextlib.redirect_stdout(f):
                ms.main()

    finally:
        sys.argv = old_argv

    pm = load_json(ms_out)

    require(
        list(map(int, pm["seeds"])) == SEEDS,
        "Unexpected seed order"
    )

    # 6. Reuse the original statistical comparison function.

    comparisons = {}
    per_seed_pp = {}

    for k in STRATA:

        B = np.asarray(
            pm["per_seed"]["baseline"][k],
            dtype=float
        ) * 100

        C = np.asarray(
            pm["per_seed"]["candidate"][k],
            dtype=float
        ) * 100

        require(len(B) == len(C) == 8, "Wrong sample size")
        require(np.isfinite(B).all(), "Invalid baseline recall")
        require(np.isfinite(C).all(), "Invalid candidate recall")

        require(
            ((B >= 0) & (B <= 100)).all(),
            "Invalid baseline recall range"
        )

        require(
            ((C >= 0) & (C <= 100)).all(),
            "Invalid candidate recall range"
        )

        comparisons[k] = rep.compare(B, C)

        per_seed_pp[k] = {
            "baseline": B.tolist(),
            "p2": C.tolist()
        }

    # 7. Exact regression against historical per-seed recall
    #    and numerical regression against historical statistics.

    regression_passed = False

    if mode == "regression":

        require(
            pm["per_seed"] == g1_replay["per_seed"],
            "Regression failed: per-seed recall differs"
        )

        historical = load_json(OLD_STATS)
        expected = historical["comparisons"]["replication"]

        for k in STRATA:
            a = comparisons[k]
            b = expected[k]

            for field in (
                "mean_reference", "mean_candidate",
                "sd_reference", "sd_candidate",
                "sd_pooled"
            ):
                require(
                    np.isclose(
                        a[field], b[field],
                        rtol=0, atol=1e-10
                    ),
                    k + ": regression mismatch " + field
                )

            for field in ("delta", "ci95"):
                require(
                    np.allclose(
                        a["welch"][field],
                        b["welch"][field],
                        rtol=0, atol=1e-10
                    ),
                    k + ": Welch mismatch " + field
                )

            require(
                a["verdict"] == b["verdict"],
                k + ": verdict mismatch"
            )

        regression_passed = True

        print("PASS: exact per-seed recall reproduction")
        print("PASS: original Welch statistics reproduced")
        print("PASS: original verdicts reproduced")

    # 8. Preserve full outputs and provenance.

    result = {
        "mode": mode,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "primary_outcome": "small-stratum coverage recall",
        "primary_interval": "Welch 95% CI",
        "units": "percentage points",
        "seeds": SEEDS,
        "source_hashes": source_hashes,
        "driver_sha256": sha256_file(__file__),
        "g1_check_sha256":
            sha256_file(G1 / "replay/check_record.json"),
        "g1_replay_sha256":
            sha256_file(G1 / "replay/multiseed_p2.json"),
        "historical_statistics_sha256":
            sha256_file(OLD_STATS),
        "regression_passed": regression_passed,
        "registration_doi":
            S3_DOI if mode == "s3" else None,
        "cache_audit": audit,
        "plan": plans,
        "public_argv": argv,
        "versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__
        },
        "per_seed_pp": per_seed_pp,
        "comparisons": comparisons,
        "multiseed_sha256": sha256_file(ms_out)
    }

    write_json(out / "result.json", result)

    lines = [
        "MODE: " + mode,
        "PRIMARY INTERVAL: Welch 95% CI",
        "CONTRAST: +P2 minus baseline",
        ""
    ]

    for k in STRATA:

        c = comparisons[k]
        w = c["welch"]

        lines += [
            k.upper(),
            "Baseline: %.4f (SD %.4f)" % (
                c["mean_reference"],
                c["sd_reference"]
            ),
            "+P2: %.4f (SD %.4f)" % (
                c["mean_candidate"],
                c["sd_candidate"]
            ),
            "Delta: %+.4f pp" % w["delta"],
            "Welch CI: [%+.4f, %+.4f]" % tuple(w["ci95"]),
            "SD pooled: %.4f" % c["sd_pooled"],
            "Verdict: " + c["verdict"],
            ""
        ]

    if regression_passed:
        lines.append("REGRESSION PASSED")

    text = "\n".join(lines) + "\n"

    (out / "result.txt").write_text(text)

    print(text)
    print("RESULT DIRECTORY:", out)


if __name__ == "__main__":
    main()
