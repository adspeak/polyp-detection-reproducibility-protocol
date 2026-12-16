# English-language codebook for historical AI disclosure records

Manuscript: Assessing a Single-Run Gain in Polyp Detection at the Small-Lesion Scale: A Multi-Seed, Size-Stratified Replication Study (CS-2026:07:145772).

Prepared 15 December 2026 in response to the PeerJ staff request of 25 November 2026. This codebook translates every line containing Chinese characters in the supplied historical AI disclosure directory. The original Python files, including comments, output strings, paths, and historical assessment rule, remain unmodified. The translations explain the source lines, including the meaning of output placeholders; they are not executable replacement code. Line numbers refer to the corresponding historical Python files in the `evaluation/` and `figures/` subdirectories of this directory. GT = ground truth; FP = false positive; IoU = intersection over union; pp = percentage points. Historical rules and table/section references describe the earlier study version, not necessarily the revised manuscript.

## `evaluation/crossover_fp_analysis_pre_ai.py`

### Line 37

```python
# 返回每个GT的(相对面积, 是否命中) + 总FP数（按尺度分）
```

English: Return each GT’s (relative area, whether matched), plus total FP counts by size stratum.

### Line 58

```python
        # FP统计：每个预测框，若与所有GT的IoU都<阈值，算FP，按其面积分档
```

English: FP counting: a predicted box is an FP if its IoU with every GT is below the threshold; bin it by its area.

### Line 89

```python
print("评估8种子的crossover和FP...\n")
```

English: Evaluating crossover and FP for eight seeds...

### Line 95

```python
    # 小尺度FP变化%
```

English: Percentage change in small-scale FPs.

### Line 98

```python
    cr_str = f"{cr:.2f}%" if cr else "无"
```

English: Format crossover to two decimal places as a percentage if present; otherwise “none”.

### Line 99

```python
    print(f"seed{s}: crossover={cr_str}  小FP变化={fp_chg:+.0f}%  (baseFP小={fpb[0]}, p2FP小={fpp[0]})")
```

English: For each seed, report crossover, percentage change in small FPs (signed, zero decimal places), baseline small-FP count and P2 small-FP count.

### Line 103

```python
print("Crossover（8种子）")
```

English: Crossover (eight seeds).

### Line 105

```python
print(f"  有效crossover数: {len(cr_valid)}/8")
```

English: Number of valid crossovers: len(cr_valid)/8.

### Line 107

```python
    print(f"  位置: {[f'{c:.2f}' for c in cr_valid]}")
```

English: Locations: valid crossover values formatted to two decimal places.

### Line 109

```python
print(f"\nFP变化（8种子）")
```

English: FP changes (eight seeds).

### Line 114

```python
# 存结果
```

English: Save results.

### Line 122

```python
print(f"\n已存: {BACKUP}/results/crossover_fp_8seeds.json")
```

English: Saved: {BACKUP}/results/crossover_fp_8seeds.json.

## `evaluation/multiseed_eval_pre_ai.py`

### Line 66

```python
print("开始评估8个种子...\n")
```

English: Starting evaluation of eight seeds...

### Line 71

```python
    print(f"seed{s}: base小={rb['small']*100:.1f}% p2小={rp['small']*100:.1f}% (差{(rp['small']-rb['small'])*100:+.1f})")
```

English: For each seed, report baseline small-stratum recall, P2 small-stratum recall (both as percentages to one decimal place), and their signed difference in percentage points.

### Line 82

```python
print(f"{'档':<8}{'baseline':<16}{'p2':<16}{'diff':<8}{'p':<8}")
```

English: Column heading: size stratum (other headings are already English: baseline, p2, diff, p).

### Line 90

```python
print("小息肉 Operational Assessment Rule（8种子）")
```

English: Small-polyp Operational Assessment Rule (eight seeds).

### Line 94

```python
print(f"  p值 = {pval:.4f}")
```

English: p-value = pval (four decimal places).

### Line 96

```python
print(f"\n  条件1 Delta>0:        {'满足' if diff>0 else '不满足'}")
```

English: Condition 1: Delta > 0; “met” if true, otherwise “not met”.

### Line 97

```python
print(f"  条件2 p<0.05:         {'满足' if pval<0.05 else '不满足'}")
```

English: Condition 2: p < 0.05; “met” if true, otherwise “not met”.

### Line 98

```python
print(f"  条件3 Delta>SD_seed:  {'满足' if diff>sd else '不满足'}")
```

English: Condition 3: Delta > SD_seed; “met” if true, otherwise “not met”.

### Line 99

```python
verdict = "可靠改进" if (diff>0 and pval<0.05 and diff>sd) else "不能判定为可靠改进"
```

English: Verdict: “reliable improvement” if all three conditions are met; otherwise “cannot conclude reliable improvement”.

### Line 100

```python
print(f"\n  → 判定: {verdict}")
```

English: Verdict: {verdict}.

### Line 112

```python
print(f"\n结果已存: {BACKUP}/results/multiseed_8seeds.json")
```

English: Results saved: {BACKUP}/results/multiseed_8seeds.json.

## `figures/make_fig2_dataset_distribution_pre_ai.py`

### Line 56

```python
print(f"LDPolypVideo: {len(ld_areas)} 个框, 中位数={np.median(ld_areas):.2f}%")
```

English: LDPolypVideo: number of boxes = len(ld_areas); median = np.median(ld_areas)%.

### Line 57

```python
print(f"Kvasir-SEG:   {len(kv_areas)} 个框, 中位数={np.median(kv_areas):.2f}%")
```

English: Kvasir-SEG: number of boxes = len(kv_areas); median = np.median(kv_areas)%.

### Line 59

```python
# ==== 画图（修正：留出顶部空间 + 文字位置下移） ====
```

English: Plotting (correction: leave space at the top and move the text downward).

### Line 72

```python
# 关键修正1：先扩大y轴上限，留出顶部空间
```

English: Key correction 1: first increase the upper y-axis limit to leave space at the top.

### Line 76

```python
# 关键修正2：文字位置系数从0.92改为0.80（相对新的更高的ymax）
```

English: Key correction 2: change the text-position coefficient from 0.92 to 0.80 (relative to the new, higher ymax).

### Line 95

```python
print("\n✅ Fig 2（修正版）已存云盘")
```

English: Fig. 2 (corrected version) saved to the cloud drive.

## `figures/make_fig3_singleseed_crossover_pre_ai.py`

### Line 68

```python
print(f"GT总数: baseline={len(base)}  p2={len(p2)}")
```

English: Total GT count: baseline = len(base); p2 = len(p2).

### Line 90

```python
print(f"\n★ 交叉点: {cross:.2f}%" if cross else "未找到")
```

English: Crossover: cross formatted to two decimal places as a percentage, or “not found” if no crossover.

### Line 92

```python
# ==== 画图（修正：统一图例字号12、marker/线宽与Fig1/2/4一致规范） ====
```

English: Plotting (correction: standardize legend font size at 12 and use marker and line widths consistent with Figs. 1, 2 and 4).

### Line 111

```python
# 关键修正：字号从10统一改为12（与Fig1/2/4一致），frameon保持一致
```

English: Key correction: change font size from 10 to 12 (consistent with Figs. 1, 2 and 4); keep frameon consistent.

### Line 124

```python
print("\n✅ Fig 3（图例字号统一版）已存云盘")
```

English: Fig. 3 (standardized legend font-size version) saved to the cloud drive.

## `figures/make_fig4_multiseed_stability_pre_ai.py`

### Line 19

```python
# ==== 期刊规范设置（与原Fig2/3统一）====
```

English: Journal formatting settings (consistent with the original Figs. 2 and 3).

### Line 26

```python
# ==== 8种子数据（来自 multiseed_8seeds.json）====
```

English: Eight-seed data (from multiseed_8seeds.json).

### Line 59

```python
# 保存到共享盘
```

English: Save to the shared drive.

### Line 66

```python
print("✅ Fig 4（8种子版）已存共享盘 figures/")
```

English: Fig. 4 (eight-seed version) saved to the shared-drive figures/ directory.

