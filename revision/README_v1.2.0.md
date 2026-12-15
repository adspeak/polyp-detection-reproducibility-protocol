# Revision v1.2.0: Additional sensitivity and calibration analyses

Manuscript: Assessing a Single-Run Gain in Polyp Detection
at the Small-Lesion Scale: A Multi-Seed, Size-Stratified
Replication Study.

PeerJ Computer Science submission: CS-2026:07:145772.

## 1. Scope

This update documents two additional analyses conducted
during the minor revision:

- Registration S2: input-resolution calibration at 320 pixels.
- Registration S3: symmetric-randomness sensitivity analysis.

Both analyses are exploratory at the study level. Neither
replaces the frozen primary comparison of +P2 versus baseline.

The original v1.1.0 release and its assets remain unchanged.
The v1.2.0 assets are incremental, rather than a replacement
for all earlier experimental resources.

## 2. Frozen analysis records

| Record | DOI |
| --- | --- |
| Analysis addendum | https://doi.org/10.6084/m9.figshare.34919340 |
| Registration S1 | https://doi.org/10.6084/m9.figshare.34933821 |
| Registration S2 | https://doi.org/10.6084/m9.figshare.35316211 |
| Registration S3 | https://doi.org/10.6084/m9.figshare.35320576 |

The original S2 and S3 registration documents are retained
unchanged in this directory:

- Registration_S2_320_calibration.md
- Registration_S3_symmetric_randomness.md

S2 was frozen before the new 320-pixel training runs.
The earlier 640- and 1280-pixel results were already known.

S3 was frozen after the smoke test and before its formal
training runs.

## 3. Registration S2

Eight baseline YOLOv8s models were trained at input
resolution 320 using seeds 42-49.

The existing 640- and 1280-pixel baseline runs from v1.1.0
were reused for comparison.

Initial-tensor identity was checked across all 355 tensors
for each seed in both resolution contrasts. Paired intervals
are the within-comparison primary intervals, with Welch
intervals reported alongside.

Small-stratum coverage recall:

| Resolution | Mean (%) | SD (pp) |
| --- | ---: | ---: |
| 320 | 30.00 | 4.42 |
| 640 | 32.79 | 4.32 |
| 1280 | 35.97 | 2.48 |

| Contrast | Role within S2 | Difference (pp) | Paired 95% CI (pp) |
| --- | --- | ---: | --- |
| 640 minus 320 | Primary | +2.79 | [-1.18, +6.75] |
| 1280 minus 320 | Secondary | +5.97 | [+2.10, +9.84] |

The primary calibration contrast did not establish a mean
difference. The wider secondary contrast yielded evidence
of mean improvement.

These results do not establish a fixed detection threshold
or validate sensitivity at the candidate effect scale.

Relevant manuscript locations: Section 5.4 and Table S5.

## 4. Registration S3

Sixteen models were trained at input resolution 1280:
eight baseline models and eight +P2 models, using seeds
42-49 for each configuration.

Global random generators were seeded before model
construction. DataLoader and worker random streams were
explicitly controlled using the run seed.

The frozen registration records six successful smoke-test
checks covering within-seed reproducibility and cross-seed
differences in sample order and joint batch tensors.

The original smoke-test execution log was not recovered
for this release. The registered smoke-test script and
the frozen registration are retained.

The six and 218 non-transferred state-dict tensors in
the baseline and +P2 configurations, respectively,
should not be interpreted as counts of independent
random parameters.

The original evaluation and statistical analysis code
was reused. Regression verification against the earlier
G1 results was performed before evaluating S3.

Small-stratum coverage recall:

| Configuration | Mean (%) | SD (pp) |
| --- | ---: | ---: |
| Baseline | 32.30 | 2.45 |
| +P2 | 32.56 | 7.72 |

Mean difference (+P2 minus baseline): +0.26 pp.

Primary Welch 95% CI: [-6.29, +6.81] pp.

Neither S3 nor the original primary analysis established
a mean difference in small-stratum recall.

The change in the point estimate does not establish an
interaction between the randomness-control procedure
and architecture.

Relevant manuscript locations: Section 6.2 and Table S6.

## 5. Scripts

| Script | Purpose |
| --- | --- |
| run_s2_320.sh | S2 training and prediction caching |
| analysis_s2_640vs320.py | S2 statistical comparisons |
| train_s3_symmetric.py | S3 training with explicit randomness control |
| smoke_test_s3.py | S3 randomness-control verification |
| run_s3_symmetric.sh | S3 training and prediction caching |
| analysis_s3_reuse.py | Regression verification and S3 evaluation |
| package_release_v120.py | Post-experiment release packaging and integrity checks |

The existing train_paper3.py, cache_predictions.py,
check_init_g7.py, check_public_vs_cache.py,
analysis_replication.py and analysis_ap_cost.py are reused.

The public evaluation scripts multiseed_eval.py and
crossover_fp_analysis.py are also retained unchanged.

## 6. Incremental release assets

| Asset | Contents |
| --- | --- |
| weights_runs_s2_320.tar | Eight S2 best.pt checkpoints |
| weights_runs_s3_symmetric.tar | Sixteen S3 best.pt checkpoints |
| cache_and_analysis_s2_s3.tar.gz | Test and validation caches, metadata, training records and analysis outputs |
| code_s2_s3.tar.gz | Archived scripts, configurations and size thresholds |
| SHA256SUMS_v1.2.0.txt | SHA-256 checksums of the four archives |
| release_integrity_audit.json | Checkpoint and prediction-cache integrity records |

The weight archives contain the best checkpoints.
Training arguments, per-epoch records and recovery
metadata are included in the cache and analysis archive.

The 24 checkpoints and 48 prediction NPZ files were
checked against their corresponding cache metadata
before packaging.

The four archives can be verified with:

    sha256sum -c SHA256SUMS_v1.2.0.txt

The v1.1.0 archives are additionally required for
analyses involving the original comparison arms and
the G1 regression reference.

The public datasets are not redistributed.

## 7. Environment and workspace

The study used Python 3.8.10, PyTorch 2.0.0+cu118,
Ultralytics 8.4.104 and cuDNN 8700 on RTX 4090 D GPUs.

The original execution scripts retain their historical
AutoDL workspace paths:

    /root/autodl-tmp/paper3/

The scripts expect the original workspace layout,
including:

    tools/
    polyp-detection-reproducibility-protocol/
    data/ldpolyp/
    data/size_thresholds.npy
    runs/
    runs_g3/
    runs_s2_320/
    runs_s3_symmetric/
    evaluation/cache/ldpolyp/
    evaluation/analysis/
    evaluation/public_check/

Extract the archives into a separate reproduction
workspace, reconstruct the dataset using the public
data-preparation scripts, and configure data paths
before executing the training or analysis scripts.

The archived scripts preserve their original paths
and settings. Running them on a different machine
may require workspace-path adjustments.

Do not execute training scripts in a workspace
containing the original released checkpoints.

## 8. Statistical interpretation and historical labels

The public multiseed_eval.py script retains the
three-condition rule of the original submission.

The revised manuscript uses the graded confidence-
interval verdict implemented in analysis_replication.py.

Historical output labels in the reused S2 scripts
and pairing-check records may refer to earlier
resolution comparisons. The actual configurations,
input sizes, recorded settings and registered contrasts
determine the interpretation of S2.

The defaults of analysis_s2_640vs320.py correspond
to the earlier 640-versus-1280 contrast. For S2,
the reference must explicitly identify the 320-pixel
runs, with the candidate identifying the 640- or
1280-pixel runs.

The registered primary and secondary contrasts
must not be interchanged.

The S3 result JSON is distinct from the regression
verification JSON. A regression_passed field of false
in the S3-mode output does not represent a failed
regression test.

The primary study analysis remains unchanged.


## 9. S3 regression and statistical replay

In a separate reproduction workspace configured to match
the historical paths, run:

    python tools/analysis_s3_reuse.py --mode regression
    python tools/analysis_s3_reuse.py --mode s3

Regression verification must precede S3 evaluation.

Both modes refuse to overwrite existing output directories.
Preserve the released records unchanged and perform replay
in a separate workspace.

Historical paths are embedded in the archived driver.
Path adaptation may be necessary on other systems.

These replay commands do not require retraining.
