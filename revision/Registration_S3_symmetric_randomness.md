# Registration S3: Post-Hoc Symmetric-Randomness Sensitivity Analysis

- **Date Frozen**: 2026-12-15 (frozen after smoke test passed and prior to running any S3 training)
- **Manuscript**: Assessing a Single-Run Gain in Polyp Detection at the Small-Lesion Scale: A Multi-Seed, Size-Stratified Replication Study (PeerJ CS: CS-2026:07:145772)
- **Purpose**: Post-hoc sensitivity analysis assessing whether the primary comparison (+P2 vs. Baseline on LDPolypVideo) is sensitive to unifying pre-model seeding and DataLoader/worker random streams across configurations. Even under symmetric seeding and DataLoader control, the structural difference in newly initialised parameters (6 tensors in Baseline vs. 218 in +P2) remains an intrinsic architectural property; this analysis is therefore framed strictly as a symmetric-randomness sensitivity check and does not alter the frozen primary verdict.

## 1. Experimental Configuration
- **Configurations**: Baseline YOLOv8s (`yolov8s.pt`) and `+P2` (`configs/yolov8s-P2P3P4P5.yaml` + `yolov8s.pt`)
- **Dataset & Split**: LDPolypVideo (identical train/val/test split to the primary analysis)
- **Seeds**: 8 independent seeds (`42, 43, 44, 45, 46, 47, 48, 49`) for each configuration (16 runs total)
- **Hyperparameters**: `imgsz = 1280`, `batch = 16`, `max epochs = 100`, `patience = 30`, `deterministic = True`, `workers = 8`, single-GPU (`rank == -1`), `save_period = -1` (saving `best.pt` and `last.pt`); test-set evaluation at `conf > 0.25`, `IoU >= 0.5`.

## 2. Randomness Control & Verification
- Global RNGs (`random`, `numpy`, `torch`, CUDA) are seeded prior to `YOLO()` model construction (`set_global_seed`).
- `SymmetricDetectionTrainer.get_dataloader()` injects `torch.Generator().manual_seed(seed)` and `worker_init_fn` (`torch.initial_seed() % 2**32`) before `InfiniteDataLoader` spawns persistent workers.
- **Pre-registration Smoke Verification**: `smoke_test_s3.py` passed all 6 checks (`num_workers = 8`, `batch_size = 16`, 30 batches) confirming intra-seed reproducibility and cross-seed divergence in sample order and joint batch tensors.
- **Script SHA-256**:
  - `train_s3_symmetric.py`: `9b6fc17c6cf7b86c9bcb56171f68aa2aee927baec2e7dd0a09a74e71b48563d5`
  - `smoke_test_s3.py`: `b7cf8b4bd30021b4275def1478047debee9c3f7c211f0d7dac06a71cfa79e1aa`

## 3. Statistical Reporting
- **Primary outcome**: Small-stratum coverage recall (pp), reported per configuration (`Mean ± SD`), `Δ = Recall_{+P2} - Recall_{Baseline}`, **Welch 95% CI** (primary, matching the main study's between-architecture rule), and Graded Verdict, reported in Supplementary Table S6 and summarised in Section 6.2.