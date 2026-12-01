# Published-model comparisons for the final report

This is the baseline comparison for the crop-only project. It uses the fixed method and the existing data partitions from the final methodology. [Final methodology and sequence validation](../23_final_crop/FINAL_METHODOLOGY.md)

## PolypDINO paper results

PolypDINO is a relevant **source-only domain-generalization** reference. Ali et al. train DINOv2 with LoRA and a Mask2Former head on Kvasir-SEG and evaluate on the six PolypGen still-frame centers. An active boundary loss (ABL) is included as a paper variant. The authors use an 80/10/10 Kvasir train/validation/test split and 512 × 512 crops. Their model reports 304.20M parameters, versus 22.59M for our inference graph. Their repository contained a README and no runnable code or checkpoint when checked on November 25, 2026. The numbers below come from **Table 1 of the paper**. [Published paper](https://doi.org/10.1007/978-3-031-98694-9_14) · [Author-uploaded full text with Table 1](https://www.researchgate.net/publication/393707743_PolypDINO_Adapting_DINOv2_for_Domain_Generalized_Polyp_Segmentation) · [Official repository](https://github.com/Mansoor-at/PolypDINO)

| PolypGen center | PolypDINO Dice, published | PolypDINO + ABL Dice, published | Our crop-only positive Dice, local five-seed run |
| --- | ---: | ---: | ---: |
| C1 | 88.58% | 91.00% | 75.43% |
| C2 | 79.88% | 79.22% | 76.28% |
| C3 | 88.21% | 90.34% | 82.06% |
| C4 | 62.25% | 65.56% | 54.03% |
| C5 | 79.89% | 82.04% | 59.89% |
| C6 | 79.62% | 82.20% | 77.00% |
| **Six-center mean** | **79.74%** | **81.73%** | **70.78%** |

The two published means were calculated by giving each of the six paper rows equal weight. The source split, prediction pipeline and access to target images differ. Our stage uses unlabeled fitting folds within each target center and 1,536 still frames in the local evaluation. Their paper describes evaluating the complete 1,537-frame release. We could not establish identical empty-mask handling from their paper. The higher paper Dice provides useful context with those qualifications. Table 1 does not supply PolypDINO results for ETIS, ColonDB or the video sequences. [PolypDINO Table 1 with mIoU and F2](polypdino_table1.csv) · [Our center scores](../22_novelty_benchmarks/students_by_center.csv)

## Released checkpoint runs on our reference masks

The author checkpoints are evaluated without local training or access to the test masks. All rows in the local tables use the same images and reference masks within each cohort, with the project's scoring at native resolution. For the still frames, each PolypGen center contributes equally to the aggregate. The project methods average five seeds. Each external row is one fixed released checkpoint. This is a comparison on the same evaluation data, with different training supervision and target-image access.

| Method | Training and target access | Checkpoint used locally |
| --- | --- | --- |
| Our source-only and crop-only | Both start with the same 800 labeled Kvasir frames. Crop-only adapts the decoder on unlabeled target fitting folds. Both score the held-out images. | Frozen DINOv2 ViT-S/14 and 448 decoder. [Method and splits](../23_final_crop/FINAL_METHODOLOGY.md) |
| EndoKED-SEG | This release uses pseudo-masks derived from private clinical records via EndoKED and SAM. It is the authors' zero-shot release. The exact private training inventory is unavailable. No local target fitting. | Released Polyp-PVT checkpoint `zero_shot_Sota_53PolypPVT.pth`. [Original article](https://doi.org/10.1038/s41551-025-01500-x) · [Official source](https://github.com/shuowang26/EndoKED) · [Weights](https://drive.google.com/file/d/1OEY6I5i-MxSjRyrtF1TIaCxyVkvdoWmV/view) |
| LiteMamba-Seg | Labeled PraNet development pool of 900 Kvasir-SEG and 550 CVC-ClinicDB frames, split into 1,305 training and 145 validation frames. No local target fitting. Omit our full ClinicDB cohort because it contains the development set. | Released ResNet-34 and Mamba checkpoint `best_model.pth`. [Original article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13652270/) · [Official source](https://github.com/chensi20/LiteMamba-Seg) · [Weights](https://doi.org/10.5281/zenodo.20798373) |

### Positive-frame Dice

| Method | PolypGen stills (1,536) | ETIS (196) | CVC-ClinicDB (612) | CVC-ColonDB (380) | PolypGen sequences (1,430) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Our source-only | 68.06% | 56.77% | 76.95% | 62.62% | 56.65% |
| Our crop-only | 70.78% | 64.39% | 78.22% | 65.11% | 56.68% |
| EndoKED-SEG | 78.55% | **81.85%** | **86.81%** | **80.64%** | 69.44% |
| LiteMamba-Seg | **78.75%** | 76.57% | Excluded | 78.44% | **73.16%** |

Both released models led on positive-frame Dice wherever they were evaluated. EndoKED's ETIS Dice agrees with the authors' posted zero-shot log to two decimal places. Its local ClinicDB score uses the full 612-frame cohort and should be cited as a local number. The alignment check matched frame IDs, native pixel counts and reference foreground areas to the project archives for all 4,154 EndoKED frames and all 3,542 LiteMamba frames. [Combined metrics CSV](local_comparison.csv) · [Cohort alignment](cohort_alignment.csv) · [EndoKED per-center scores](endoked/by_center.csv) · [LiteMamba per-center scores](litemamba/by_center.csv)

### Small polyps and empty frames

| Small-polyp Dice, mask area <1% of frame | Small frames | Our source-only | Our crop-only | EndoKED-SEG | LiteMamba-Seg |
| --- | ---: | ---: | ---: | ---: | ---: |
| PolypGen stills | 123 | 33.04% | 40.69% | **53.84%** | 53.19% |
| ETIS | 62 | 34.52% | 52.68% | **66.16%** | 56.97% |
| CVC-ClinicDB | 13 | 44.31% | 43.38% | **68.63%** | Excluded |
| CVC-ColonDB | 45 | 27.22% | 47.38% | **60.38%** | 58.68% |
| PolypGen sequences | 32 | 22.24% | 22.47% | 28.64% | **34.25%** |

| PolypGen sequence results | Positive-frame recall | F2 | Complete misses on positive frames ↓ | All-frame Dice | Empty-frame specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Our source-only | 62.23% | 58.28% | 15.48% | **48.61%** | **60.55%** |
| Our crop-only | 60.52% | 57.61% | 14.18% | 40.09% | 49.12% |
| EndoKED-SEG | 71.42% | 69.83% | 7.74% | 23.84% | 5.64% |
| EndoKED-SEG, fixed sigmoid threshold | 71.42% | 69.83% | 7.74% | 24.96% | 5.86% |
| LiteMamba-Seg | **75.60%** | **73.58%** | **6.92%** | 41.90% | 40.47% |

The sequence partition has 491 positive and 939 empty frames. Complete misses have zero overlap with the annotation. All-frame Dice includes empty frames and gives a perfect score on an empty frame when the prediction is also empty. Specificity counts an empty frame as correctly rejected when predicted foreground covers at most 0.5% of the image. With the author's scaling, EndoKED predicted at least one foreground pixel in 100% of empty sequence frames. The fixed sigmoid threshold reduced that figure to 98.30%. LiteMamba produced foreground in 74.44%. Among the methods in this table, the frozen source model achieved the best all-frame Dice and empty-frame specificity, and LiteMamba achieved the best Dice and recall on positive sequence frames. [Sequence project metrics](../23_final_crop/summary.csv) · [EndoKED empty-frame results](endoked/empty_frame_any_false.csv) · [LiteMamba empty-frame results](litemamba/empty_frame_any_false.csv)

## Reproduction

The [runner](../../scripts/run_published_polyp_baselines.py) loads the full author weights strictly and verifies their checksums. It uses the released model configurations and 352 × 352 RGB inputs, with each release's own normalization and postprocessing. For EndoKED, it sums the two logit maps, resizes to native resolution and applies sigmoid followed by per-image min–max scaling and a 0.50 threshold. Its fixed-threshold diagnostic uses the same logits and omits only the min–max step. LiteMamba uses ImageNet input normalization, FP16 inference, native-resolution logits and a 0.50 sigmoid threshold. The model wrappers use batching and the project's masks and metrics. These figures are local checkpoint evaluations. Differences from the papers' split or scoring rules can change the reported values. [EndoKED authors' zero-shot log](https://drive.google.com/file/d/16sU0U-O8rsopC5BT9MxE30yMlYVvkuTM/view) · [LiteMamba author evaluator](https://github.com/chensi20/LiteMamba-Seg/blob/13cbd14505a65cea75c59013333aca8568a6f2ae/test.py)

From the repository root on the project GPU VM, use the following commands. The vendor checkouts under `data/published_baselines/` are EndoKED `8153e53c67309a039305cb9d77b3ec882dd26056` and LiteMamba-Seg `13cbd14505a65cea75c59013333aca8568a6f2ae`. Save the weights as `endoked.pth` and `litemamba.pth` there. LiteMamba's Zenodo MD5 is `76ecbeeabc2b688e869b3919af1bd9e8`. Complete per-site CSVs are reused on resume. To run inference again, archive the existing output subdirectory for that model first. [EndoKED logs](logs/endoked.log) · [ClinicDB addition and EndoKED summary](logs/endoked_clinic_and_summary.log) · [LiteMamba log](logs/litemamba.log)

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  data/tell2adapt/.venv/bin/python -B -m scripts.run_published_polyp_baselines --model endoked

baseline_dir="$PWD/data/published_baselines"
library_dir="$baseline_dir/libc_runtime/lib/x86_64-linux-gnu"
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  PYTHONPATH="$baseline_dir/cuda_site:$PWD/data/tell2adapt/.venv/lib/python3.10/site-packages" \
  "$library_dir/ld-linux-x86-64.so.2" --library-path "$library_dir:/opt/conda/lib" \
  /opt/conda/bin/python -B -m scripts.run_published_polyp_baselines --model litemamba
```

The LiteMamba command uses the official CUDA wheels `mamba-ssm 2.3.2.post1` and `causal-conv1d 1.6.2.post1` in `cuda_site/`, a cached ResNet-34 initializer in `torchvision-cache/hub/checkpoints/` and a workspace-local glibc 2.36 loader extracted from Debian's `libc6` package. The loader addresses an incompatibility with the VM's glibc 2.31. On systems with a compatible runtime and those extensions installed, the runner can be invoked directly through Python as in the EndoKED command. [Mamba release](https://github.com/state-spaces/mamba/releases/tag/v2.3.2.post1) · [Causal convolution release](https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.6.2.post1) · [Debian package](https://packages.debian.org/bookworm/libc6)

## How to cite the comparisons

Use **paper-reported** for PolypDINO and **author checkpoint evaluated locally** for EndoKED and LiteMamba-Seg. Use the existing source-only and agreement controls and the historical RPANet-inspired loss port when discussing matched training access. The port approximates part of RPANet with the project's backbone and schedule. [Previous equal-access and external comparisons](../22_novelty_benchmarks/REPORT.md)

> With the same Kvasir source model, crop-based adaptation raised positive-frame Dice from 68.06% to 70.78% on PolypGen stills and from 56.77% to 64.39% on ETIS. Released EndoKED and LiteMamba-Seg checkpoints achieved higher positive-frame Dice on the same test images under different training regimes. On the separate PolypGen sequence partition, the adaptation gain did not replicate. The frozen source model had better all-frame Dice and empty-frame specificity than our crop-only model and the two released checkpoints. The results support a benefit on the still-image development cohorts under our source-free adaptation protocol and identify false positives on empty frames as a limitation.
