# Registration S2: Post-Hoc Large-Effect Calibration Contrast (imgsz = 320)

- **Date Frozen**: 2026-12-14 (frozen prior to any imgsz=320 training or test-set evaluation)
- **Manuscript**: Assessing a Single-Run Gain in Polyp Detection at the Small-Lesion Scale: A Multi-Seed, Size-Stratified Replication Study (PeerJ CS: CS-2026:07:145772)
- **Purpose**: Post-hoc, deliberately handicapped large-effect calibration contrast within this single-detector-family (YOLOv8s), LDPolypVideo self-replication case study. This registration does not alter the frozen primary analysis (+P2 vs. Baseline) or the original 1280 vs. 640 positive control (and its S1 extension).

## 1. Experimental Configuration
- **Model**: Baseline YOLOv8s (`yolov8s.pt` pretrained backbone, identical architecture to the 640 and 1280 baseline runs)
- **Dataset & Split**: LDPolypVideo (identical train/val/test split to the primary analysis)
- **Input Resolution**: `imgsz = 320`
- **Seeds**: 8 independent seeds (`42, 43, 44, 45, 46, 47, 48, 49`)
- **Training & Evaluation Hyperparameters**: Identical to the primary baseline (`batch = 16`, `max epochs = 100`, `patience = 30`, checkpoint selected by default validation `mAP@0.5:0.95`; test-set evaluation at `conf > 0.25`, `IoU >= 0.5`, identical small-lesion stratum definition).

## 2. Pre-Specified Contrasts & Multiplicity Handling
- **Primary Calibration Contrast**: `imgsz=640` vs. `imgsz=320` (determines the calibration conclusion).
- **Secondary Contrast**: `imgsz=1280` vs. `imgsz=320` (reported alongside for completeness; does not govern the primary calibration verdict).
- No multiplicity adjustment will be applied because the `640 vs. 320` contrast is the sole primary calibration comparison; the `1280 vs. 320` contrast is secondary and descriptive, and will not determine the calibration verdict.

## 3. Pairing & Primary Interval Rule
Following Algorithm 1 (Step 4), initial-tensor identity across all 355 model tensors will be verified directly for each seed between the compared resolutions (`320 vs. 640` and `320 vs. 1280`). In addition, all non-resolution training and evaluation settings, data-order/augmentation settings, training code version, and test-set inference procedures will be checked for consistency before inference comparison:
- If all 355 initial tensors are verified bitwise identical per seed between the compared resolutions, **Paired 95% CI** will be reported as the within-comparison primary interval (with Welch 95% CI alongside).
- Otherwise, **Welch 95% CI** will be reported as the within-comparison primary interval (with Paired 95% CI as supplementary).
- Initial-tensor identity governs only the statistical pairing rule and does not imply identical subsequent training trajectories across resolutions.

## 4. Reporting & Transparency Status (Table S1 Log)
- **Prior test-set exposure**: Original & S1 test-set results (`640` and `1280`) were seen prior to S2 registration (`Yes`); `imgsz=320` training and test-set results have not been generated or seen (`No`).
- **Direction & Units**: Differences ($\Delta$) will be calculated using the same higher-minus-lower-resolution convention as in the main manuscript (`1280 − 640`) and reported in percentage points (pp): $\Delta = \text{Recall}_{640} - \text{Recall}_{320}$ for the primary calibration contrast, and $\Delta = \text{Recall}_{1280} - \text{Recall}_{320}$ for the secondary contrast (positive values indicate higher small-lesion recall at the higher resolution).
- **Outcome & Verdict**: Report per-seed small-stratum recall (`Mean ± SD`), $\Delta$, primary 95% CI, and graded verdict strictly as observed. If a mean improvement is observed, it is interpreted strictly as a large-effect calibration rather than a known-positive at the ~3 pp candidate scale; if not observed, the negative result is reported directly without modifying the primary study verdict.