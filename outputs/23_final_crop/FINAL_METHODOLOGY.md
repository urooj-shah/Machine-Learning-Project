# Final methodology for cross-center polyp segmentation

**We select crop-only source-free self-training.** A frozen Kvasir-trained model predicts masks on nine overlapping crops. The crop predictions are stitched into a hard pseudo-mask that supervises the existing full-frame 448 decoder for 50 updates. The adapted model runs on one full frame at a time.

**The separate sequence validation did not confirm the development gains.** Crop-only raised positive-frame Dice from 56.65% to 56.68%, with a grouped 95% interval spanning zero, and worsened empty-frame specificity and Kvasir retention. Keep crop-only as the proposed research method, with the stronger development evidence and the negative sequence result presented together. The frozen source model remains the reference choice for the video-sequence setting when source retention is required. [Validation scores](summary.csv) · [Paired analysis](paired.csv)

## How the project works in plain English

The model takes a colonoscopy image and paints the pixels it thinks belong to a polyp. The **encoder** is pretrained DINOv2 ViT-S/14. It turns an image into a spatial grid of features. The **decoder** turns those features into a mask. We freeze the encoder and teach the decoder what polyps look like using 800 labeled Kvasir-SEG frames. Testing that model directly on images from other centers gives our **source-only baseline**. [Source model and deployment code](../../scripts/predict_global_local.py)

1. **Zoom in to build training targets.** A small polyp can occupy very few pixels when the whole frame is resized. We cut nine overlapping crops from the original frame and resize each crop to the model's usual input size. The frozen source model predicts each crop. We put the predictions back in their original positions and keep the highest polyp probability at each pixel. Thresholding the result gives a **pseudo-label**, which is the model's best guess at a full-frame mask.
2. **Teach the full-frame decoder using those guesses.** The **teacher** is the existing Kvasir model viewed through the crops. The **student** starts from its decoder weights and sees full images. Only the student's decoder updates for 50 steps. This is a form of self-training with a distillation-like transfer from zoomed views to the full frame. The target fitting stage uses unlabeled target frames and the source checkpoint. It needs neither Kvasir training images nor target masks, which is what **source-free adaptation** means here.
3. **Evaluate on held-out frames.** For each fold, the decoder fits on the other folds and is scored on the held-out images. Their reference masks are used for scoring. At inference the model sees one full frame and produces one mask. Cropping can reveal a lesion the whole-frame model missed, and the maximum rule can also preserve a mistaken crop prediction. The experiment tests how much of each effect transfers to the student. [Architecture diagram](architecture.svg) · [Implementation and equations](#architecture-and-learning-procedure)

**How to read the results.** Dice measures how much the predicted polyp mask overlaps the reference. Positive-frame Dice measures quality where there is a polyp. All-frame Dice also rewards a completely empty prediction on an empty frame. Recall asks how much true polyp area the model finds, and F2 gives recall more weight than precision. A complete miss is a positive frame with zero overlap. Empty-frame specificity measures how often a negative frame has at most 0.5% predicted foreground. Small-polyp rows use reference masks that cover less than 1% of the frame. [Metric code](../../scripts/recall_metrics.py)

## Why this method

This choice prioritizes an improvement across PolypGen centers, small-mask segmentation, false-positive behavior and a single-pass model. The same configuration is used on every cohort. The union of the crop and whole-frame masks remains the main ablation, and stable 672 repair plus Tversky remains the strongest prior single-pass comparison.

| Development cohort | Source-only Dice | Stable 672 repair + Tversky | Crop-only Dice | Crop + whole-frame union |
| --- | ---: | ---: | ---: | ---: |
| PolypGen | 68.06% | 68.83% | **70.78%** | 69.46% |
| ETIS | 56.77% | 58.31% | 64.39% | **65.03%** |
| CVC-ClinicDB | 76.95% | 77.59% | 78.22% | **78.36%** |
| CVC-ColonDB | 62.62% | 66.28% | 65.11% | **67.11%** |

Giving the four cohorts equal weight, crop-only averaged 69.62% overall Dice versus 69.99% for the union. The corresponding small-mask averages were 46.03% versus 42.80%. This is a descriptive comparison that weights all four cohorts equally, including the small ClinicDB subgroup.

- **Overall and cross-center.** Crop-only improved the point estimate over source-only on all four development cohorts and all six PolypGen centers. On PolypGen, it beat stable 672 repair plus Tversky by 1.95 Dice points (exploratory paired 95% interval +1.33 to +2.59). CVC-ColonDB is the main exception to its competitiveness against the stronger 672 baseline. The union improved overall ColonDB Dice by 2.00 points relative to crop-only. [Development Dice and intervals](../22_novelty_benchmarks/paired.csv)
- **Small masks, recall and misses.** Crop-only gave higher small-mask Dice than the union on all four cohorts. Its small-mask Dice reached 40.69% on PolypGen, 52.68% on ETIS and 47.38% on ColonDB. ClinicDB had 13 small frames, with 43.38% Dice for crop-only and 44.00% for whole-frame self-training. Overall recall, F2 and zero-overlap misses improved over source-only in all four cohorts. The union had higher overall recall and F2 and fewer overall misses than crop-only. Here a miss means zero overlap with the reference mask on a positive frame. [Size scores](../22_novelty_benchmarks/students_by_size.csv) · [All metrics](../22_novelty_benchmarks/students.csv)
- **False positives.** PolypGen empty-frame specificity at the fixed area cutoff was 62.39% for crops alone, 59.66% for the union and 61.43% for source-only. On C2, the union raised recall but reduced precision and Dice. The original two- and three-decoder methods offered useful empty-frame controls and smaller gains in overlap. [PolypGen center scores](../22_novelty_benchmarks/students_by_center.csv) · [Agreement study](../14_followup/REPORT.md)
- **Source retention.** Crop-only lost 1.31–3.63 Kvasir Dice points across the development cohorts. The union lost 0.92–1.49. Both exceeded the proposal's 0.50-point margin. The source-parameter blends recovered retention on some pilots at a small-polyp cost. [Retention experiments](../21_crop_extension/VERDICT.md)

The method extends an established idea to a specific setting. HRDA established overlapping detail crops to improve pseudo-labels for adaptation. RD-Net established training with complementary information and deploying a single RGB polyp segmenter. Our implementation uses one frozen source model, crop masks on unlabeled target fitting frames and the same decoder architecture at deployment. The contribution is the source-free adaptation procedure and the matched evidence on when transferring crop predictions helps small polyps and when whole-frame fusion or empty frames complicate that gain. Earlier comparisons include an RPANet-inspired loss port and official RPG-SAM inference under a local one-shot protocol. [Prior-art and benchmark audit](../22_novelty_benchmarks/REPORT.md) · [HRDA](https://arxiv.org/abs/2204.13132) · [RD-Net](https://openaccess.thecvf.com/content/CVPR2025/html/Li_Boost_the_Inference_with_Co-training_A_Depth-guided_Mutual_Learning_Framework_CVPR_2025_paper.html)

### Components left in the experiment history

| Component | Evidence behind its removal from the proposed method |
| --- | --- |
| Marginal alignment, AdaBN and offline Tent-style adaptation | Early alignment and normalization controls generally reduced cross-center overlap. [Alignment and controls](../../STATE.md) · [Normalization comparison](../14_followup/REPORT.md) |
| Agreement weighting, decoder voting and confidence quotas | Two decoders added 0.77 PolypGen Dice points over source-only. A third added 0.06 over two, with an interval crossing zero. The recall audit found correlated missed foreground, and strict confidence quotas removed useful coverage. [Voting](../13_resolution_aware/full_sweep/INTERPRETATION.md) · [Quota controls](../16_confidence_agreement/RESULTS.md) · [Recall study](../19_recall/VERDICT.md) |
| LoRA, separate 672 heads, Tversky and boundary terms | LoRA plus agreement improved overall PolypGen Dice with lower small-polyp recall. Stable 672 repair with Tversky improved recall and remains a comparator. Directional boundaries and related recall refinements had mixed downstream gains. [LoRA and resolution](../18_final/FINAL_RESULTS.md) · [Recall study](../19_recall/RESULTS.md) |
| Whole-frame teacher foreground, region verification and soft weighting | The hard union was valuable on ColonDB and increased recall. Its net value varied, and small-mask Dice favored crop-only on all four development cohorts. Region filtering increased teacher precision in places and commonly reduced student accuracy. Other weighting and prototype variants had limited or mixed gains. [Crop ablations](../20_global_local/RESULTS.md) · [Matched crop-only comparison](../22_novelty_benchmarks/REPORT.md#what-the-whole-frame-teacher-adds) |
| Crop-specific source retraining, source thresholds and parameter blends | Additional source retraining over-expanded masks. Recalibration sometimes improved teacher masks with little downstream transfer. Fixed blending traded away small-polyp performance while restoring some Kvasir performance. [Follow-up verdict](../21_crop_extension/VERDICT.md) |
| External biomedical teacher | BiomedParse gives an informative higher-supervision reference. Its documented supervised corpus includes PolypGen, and its exact image exposure is uncertain. It answers a different question about available supervision. [External teacher audit](../22_novelty_benchmarks/REPORT.md#4-benchmark-shortlist-and-evidence-levels) |

## Architecture and learning procedure

![Crop-only source-free adaptation and single-pass deployment](architecture.svg)

1. **Source model.** A fixed DINOv2 ViT-S/14 encoder consumes a 448 × 448 RGB image and returns a 32 × 32 grid of 384-dimensional patch tokens. Three decoder blocks apply a 3 × 3 convolution, BatchNorm, ReLU and 2× bilinear upsampling. The channels are 384 → 128 → 64 → 32, followed by a 1 × 1 convolution that produces a 256 × 256 binary logit map. The 535,233-parameter decoder is trained on 800 labeled Kvasir frames, and its checkpoint is selected on the separate 200-frame Kvasir validation split. The source fit uses 80 epochs of Adam with initial learning rate 0.001, cosine decay, batch size 32 and BCE plus Dice. This gives adaptation a trained polyp head. [Source training](../../scripts/ablation_multires.py) · [Decoder code](../../src/patch_decoder.py)
2. **Crop pseudo-labels.** Place a 3 × 3 grid of crops over the target frame. Each crop occupies half the original width and height, with top-left positions at 0, 0.25 and 0.50 along each axis. This gives adjacent tiles 50% overlap along the relevant axis. Crop from original pixels before resizing each tile to 448 × 448. The fixed source decoder predicts each tile. Project the tile probabilities into a 256 × 256 full-frame canvas, take the maximum at covered pixels and threshold at 0.50. Cropping magnifies small lesions and overlap allows a region clipped in one tile to appear more fully in another. Maximum aggregation preserves a strong foreground response from any covering tile. The source-stage choice of the grid and max stitch predates the final method selection. [Crop implementation](../../scripts/global_local_views.py) · [Geometry selection](../20_global_local/PROTOCOL.md)
3. **Target adaptation.** Copy the source decoder. Fit that copy to the hard crop mosaics using frozen encoder features from the complete 448 × 448 target frames. Run exactly 50 Adam updates at learning rate 0.001 with shuffled batches of 16. BCE gives pixel-level supervision and Dice accounts for the overlap of the relatively sparse foreground. Trainable weights and BatchNorm state are confined to the student decoder. The frozen teacher supplies fixed masks and only unlabeled target fitting images are needed for this stage. [Adaptation code](../../scripts/run_final_crop_validation.py) · [Loss and optimizer](../../scripts/ablation_multires.py)
4. **Inference.** Resize a new complete frame to 448 × 448, apply the frozen encoder once and run the adapted decoder. Resize the resulting probabilities bilinearly to the original image dimensions, then apply the 0.50 cutoff. The full-frame student sees the same input form during adaptation and deployment. [Inference command](../../scripts/predict_global_local.py)

### Mathematical formulation

Let \(F_\phi\) be the frozen encoder, \(D_\theta\) the decoder, \(T\) the 448-input preprocessing and \(\theta_s\) the Kvasir source decoder parameters. Let \(P_j\) bilinearly project the probability map of crop \(C_j(x)\) onto its region \(\Omega_j\) within the full-frame output grid \(\Omega\). The sigmoid is \(\sigma\).

$$
q_j(x) = \sigma\!\left[D_{\theta_s}\!\left(F_\phi(T(C_j(x)))\right)\right],
\qquad
\widehat y(x,u) =
\mathbf{1}\!\left[\max_{j:\,u\in\Omega_j}(P_j q_j)(u) \ge 0.50\right].
$$

For each fitted image \(x_i\), the student probability \(p_i=\sigma[D_\theta(F_\phi(T(x_i)))]\) uses the whole frame. For a mini-batch of \(B\) images, start from \(\theta_s\) and minimize

$$
\begin{aligned}
\mathcal{L}(\theta)
&= \frac{1}{B|\Omega|}\sum_{i=1}^{B}\sum_{u\in\Omega}
   \mathrm{BCE}\!\left(p_i(u),\widehat y_i(u)\right) \\
&\quad+\frac{1}{B}\sum_{i=1}^{B}
\left[
1-\frac{2\sum_{u\in\Omega}p_i(u)\widehat y_i(u)+1}
{\sum_{u\in\Omega}p_i(u)+\sum_{u\in\Omega}\widehat y_i(u)+1}
\right].
\end{aligned}
$$

At deployment, for bilinear resize operator \(R_x\) to the original frame size, the mask is \(\mathbf{1}[R_x(p)(u)\ge 0.50]\).

## Final sequence validation

The protocol fixed crop-only before scoring the sequence partition. Up to 32 evenly spaced frames per released sequence were sampled. The image-only overlap audit screened against 3,725 source and development images, excluded 18 near matches and merged two sequence groups. The final manifest contains **1,430 frames from 46 sequence folders in 45 groups**. Whole groups stay together across three folds of 462, 507 and 461 frames. The fit pool uses the other two folds, with folds pooled across the PolypGen sequence partition. This evaluates separate video frames from the same dataset release. Patient linkage to the earlier still frames remains unverified. [Locked protocol](VALIDATION_PROTOCOL.md) · [Fold manifest](folds.csv) · [Overlap audit](overlap_audit.csv) · [Dataset paper](https://www.nature.com/articles/s41597-023-01981-y)

### Results on the locked sequence folds

All **75 decoder fits** completed across five seeds and three folds. The six methods scored the same **491 positive and 939 empty frames**, for 42,900 frame-method-seed evaluations. There were 32 small-mask frames from 11 groups. The evaluation includes empty frames from annotated sequences as well as the negative-only folders. Empty-frame specificity uses the original 0.50%-of-frame cutoff. All-image Dice gives a score of 1 to a correctly empty mask. [Per-frame scores](per_image.csv) · [Summary](summary.csv)

| Method | Positive Dice | All-image Dice | Positive precision | Positive recall | Positive F2 | Zero-overlap misses | Empty-frame specificity | Kvasir Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen 448 source-only | 56.65% | 48.61% | 62.77% | 62.23% | 58.28% | 15.48% | 60.55% | 87.09% |
| Whole-frame self-training | 56.49% | 47.35% | 62.63% | 61.94% | 58.01% | 16.54% | 61.04% | 85.98% |
| Two-decoder agreement | 56.43% | 50.55% | 62.68% | 61.56% | 57.82% | 17.11% | 63.24% | 85.87% |
| Stable 672 repair + Tversky | 57.46% | 42.36% | 61.88% | 64.34% | 59.68% | 14.99% | 49.95% | 85.77% |
| **Crop-only** | **56.68%** | **40.09%** | **64.30%** | **60.52%** | **57.61%** | **14.18%** | **49.12%** | **84.97%** |
| Whole-frame + crop union | 58.00% | 37.37% | 61.09% | 66.86% | 61.08% | 12.06% | 42.66% | 85.63% |

| Locked positive-Dice comparison | Change, points | Grouped 95% interval | Holm-adjusted p |
| --- | ---: | ---: | ---: |
| Crop-only minus source-only | +0.03 | [−2.96, +2.83] | 1.00 |
| Crop-only minus stable 672 repair + Tversky | −0.78 | [−3.68, +1.69] | 1.00 |

- **Small masks and complete misses.** Crop-only small-mask Dice was 22.47% versus 22.24% for source-only, and small-mask F2 was 26.83% versus 25.71%. Overall zero-overlap misses fell from 15.48% to 14.18%, while small-mask misses increased from 54.38% to 58.13%. The paired intervals for all these changes include zero. [Small-mask scores](by_size.csv) · [Paired analysis](paired.csv)
- **False positives and source retention.** Crop-only specificity fell 11.44 points, with a grouped 95% interval from −15.73 to −6.96. The share of empty frames with any predicted foreground grew from 55.59% to 68.58%. The mean false-pixel area across all empty frames moved from 2.81% to 2.67%, with an interval spanning zero. Kvasir Dice fell **2.12 points**, above the 0.50-point retention margin. Every adaptation exceeded that margin in this run. [Paired analysis](paired.csv) · [Source retention by fold](cost_and_source_retention.csv)
- **Sensitivity checks.** Equal weighting across sequences gave 54.74% positive Dice for crop-only versus 56.15% for source-only. Removing the entire held-out groups implicated by the development overlap audit left 1,256 frames. Crop-only scored 51.96% and source-only scored 52.69%, with a paired effect of −0.73 points and a 95% interval from −4.60 to +2.96. These checks support reporting the gain on the earlier datasets as cohort-dependent. [Sequence-weighted estimates](equal_sequence_weight.csv) · [Overlap sensitivity](screened_groups_paired.csv)

On the L4 validation runs, the median 50-step crop-only decoder fit took **1.42 seconds** with cached tokens. The nine-tile extraction used **12,870 crop encoder passes** over all 1,430 images. The three feature workers took 44–52 seconds each for the crop views, including image loading and preprocessing. The deployed model still uses one encoder pass and one decoder evaluation per new frame. [Run logs](logs/) · [Source retention and fit timing](cost_and_source_retention.csv)

**Final claim.** Crop-only supervision improved spatial overlap on the development still-frame cohorts, particularly PolypGen and ETIS, while preserving the single-pass inference graph. The separate video-sequence experiment did not establish a positive-Dice benefit and exposed additional false positives on empty frames. The sequence sample deliberately includes many empty frames. Its composition and temporal grouping differ from the earlier still-frame evaluation, so the study does not isolate which aspect of the shift drove the result. The strongest course contribution is the simple method, its matched ablations and a direct test of where its gains fail to transfer.

## How we compare with published models

EndoKED and LiteMamba-Seg are released author checkpoints evaluated locally on the same test images and reference masks as our model. Their training regimes differ. EndoKED's zero-shot checkpoint used pseudo-masks derived from private clinical records. LiteMamba-Seg used a labeled development pool from Kvasir-SEG and ClinicDB, so we excluded it from our full ClinicDB evaluation. These rows provide external performance references. The frozen source-only row is the controlled comparison for measuring the effect of our adaptation. [Protocols, checkpoint links and full metrics](../24_published_baselines/RESULTS.md)

| Positive-frame Dice | PolypGen stills | ETIS | CVC-ClinicDB | CVC-ColonDB | PolypGen sequences |
| --- | ---: | ---: | ---: | ---: | ---: |
| Our frozen source model | 68.06% | 56.77% | 76.95% | 62.62% | 56.65% |
| Our crop-only adaptation | 70.78% | 64.39% | 78.22% | 65.11% | 56.68% |
| EndoKED | 78.55% | **81.85%** | **86.81%** | **80.64%** | 69.44% |
| LiteMamba-Seg | **78.75%** | 76.57% | Excluded | 78.44% | **73.16%** |

The released checkpoints had better overlap on frames containing polyps. Across the four rows above, our frozen source model had the highest sequence Dice when empty frames were included (48.61%, versus 41.90% for LiteMamba, 40.09% for crop-only and 23.84% for EndoKED). In the separate internal table, two-decoder agreement reached 50.55% on that same all-frame metric. [Combined checkpoint metrics](../24_published_baselines/local_comparison.csv) · [Internal sequence comparison](summary.csv)

**PolypDINO is a paper-reported reference.** Its six published PolypGen center scores average 79.74% Dice, or 81.73% with active boundary loss. The repository had no runnable code or weights when checked. The paper's source split and access to target images differ from ours, and exact empty-mask handling is unverified. Cite these figures as reported comparisons and use the local table for same-frame results. [PolypDINO paper, Tables 1 and 5](https://www.researchgate.net/publication/393707743_PolypDINO_Adapting_DINOv2_for_Domain_Generalized_Polyp_Segmentation) · [Official repository](https://github.com/Mansoor-at/PolypDINO) · [Per-center paper results](../24_published_baselines/polypdino_table1.csv)

## Model size, speed and adaptation cost

**PolypDINO has 304.20M total parameters and ours has 22.59M.** That is about **13.5 times as many parameters in PolypDINO**, or **92.6% fewer in ours**. PolypDINO uses DINOv2 ViT-L/14 with Mask2Former. Our model uses ViT-S/14 and a small convolutional decoder. Even when a backbone is frozen, its weights still count toward the deployed model. PolypDINO's reported 15.7 ms at 512 × 512 was measured on a V100, so use its parameter count for the direct size comparison. [PolypDINO Table 5](https://www.researchgate.net/figure/Table-showing-ablation-study-on-model-complexity-Inference-speed-is-re-ported-on-image_tbl3_393707743) · [Project parameter counts](../18_final/cost_profiles.csv)

| Single-frame inference on the same L4 | Total parameters | Median latency | Peak PyTorch GPU memory allocated |
| --- | ---: | ---: | ---: |
| Our crop-only model | **22.59M** | 28.4 ms | **75 MiB** |
| EndoKED | 25.11M | 28.7 ms | 160 MiB |
| LiteMamba-Seg | 26.81M | **20.6 ms** | 188 MiB |

The local benchmark used 24 preloaded images, eight each from PolypGen C1, ETIS and ColonDB, evenly spaced by row in the cohort reader. Each model ran two warm-up passes and four measured passes at batch size one. Timing covers the decoded RGB image through the native-size mask returned to the CPU and excludes disk I/O. Each used its evaluation pipeline and input size. Ours used FP16 encoder weights with an FP32 decoder, EndoKED used FP32 and LiteMamba used FP16 autocast. Our pipeline had the lowest measured allocation and a latency similar to EndoKED. LiteMamba was faster. The archived 16.24 ms mean used a different Kvasir image sample. Use the table above for the direct comparison. [Archived Kvasir profile](../18_final/cost_profiles.csv) · [Checkpoint runner](../../scripts/run_published_polyp_baselines.py)

Adaptation updates **535,233 decoder parameters**. The 1.42-second median fit used cached features. Preparing them requires nine crop encoder passes and one full-frame encoder pass per fitting image. At deployment, every new frame uses a single full-frame pass with the same graph as the source model. This supports a claim of a compact model and low deployment memory in the measured setup. Total adaptation cost includes crop processing. [Adaptation timing](cost_and_source_retention.csv) · [Feature-worker logs](logs/)

## Final ablation handoff

The selected method, locked sequence validation, two author-checkpoint evaluations and PolypDINO paper comparison are complete in the repository. The core ablation has also run. The remaining ablation deliverable is the team's final table and interpretation, plus any additional component tests the team has agreed to run. [Existing ablation results](../22_novelty_benchmarks/REPORT.md#what-the-whole-frame-teacher-adds) · [Per-cohort ablation data](../22_novelty_benchmarks/students.csv) · [Small-mask results](../22_novelty_benchmarks/students_by_size.csv)

The controlled comparison uses the same folds, source initialization within each seed, student architecture, loss and 50 updates. The three rows change which pseudo-masks supervise the student. The frozen source model is the reference for whether adaptation helps at all.

| Row for the ablation table | Question it answers |
| --- | --- |
| Frozen source-only | What happens if we skip target adaptation? |
| Whole-frame pseudo-labels only | How much can ordinary self-training do? |
| Crop pseudo-labels only | Do zoomed views provide better supervision? |
| Crop and whole-frame pseudo-labels combined | Does the whole-frame teacher add useful foreground to the crops? |

The current result to explain is that crop-only gave better small-polyp Dice than the union on all four development cohorts. The union recovered more foreground and had higher overall Dice on ColonDB. Use all-frame Dice and empty-frame specificity to show what happens on the locked sequences, alongside positive-frame Dice. The final report and slides should preserve these trade-offs and include the architecture diagram, equations, and references. [Ablation comparisons and intervals](../22_novelty_benchmarks/paired.csv) · [Sequence validation](#final-sequence-validation)


## Reproduce and use the model

Run from the repository root with the existing Kvasir checkpoints, DINOv2 weights and PolypGen release. The feature extraction can run on one GPU per fold, and the fit can run on one GPU per seed. Both stages reuse completed matching artifacts.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -B -m scripts.run_final_crop_validation prepare
for fold in 0 1 2; do
  python -B -m scripts.run_final_crop_validation encode --fold "$fold"
done
python -B -m scripts.run_final_crop_validation fit --seeds 42 43 44 45 46
python -B -m scripts.run_final_crop_validation score
python -B -m scripts.summarize_final_crop
```

The saved crop-only checkpoints represent distinct fold fits. One checkpoint drives one inference pass. To reproduce a prediction for a validation frame, use its held-out fold from the manifest and the checkpoint from the same seed. In a L4 smoke test, the direct command and the cached validation pipeline agreed on 99.99% mask Dice, with 41 differing pixels in a 1,440 × 1,064 frame. [Smoke-test record](inference_smoke.json)

```bash
python -B -m scripts.predict_global_local \
  --image path/to/heldout-frame.jpg \
  --checkpoint outputs/23_final_crop/seed42/crop_only_fold0.pt \
  --output path/to/predicted-mask.png
```

[Validation runner](../../scripts/run_final_crop_validation.py) · [Statistical summary code](../../scripts/summarize_final_crop.py) · [Run logs](logs/)
