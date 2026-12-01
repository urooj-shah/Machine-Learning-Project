# Study guide for cross-center polyp segmentation

**The question.** Can a small segmentation model trained on labeled images from one dataset adapt to another center using only unlabeled images, while keeping the same cost for each new prediction?

**What we built.** A frozen Kvasir-trained model predicts nine overlapping zoomed views of each unlabeled fitting frame. We stitch those predictions into a binary mask. A copy of the decoder learns to predict that mask from the whole frame. After adaptation, deployment uses the same single-frame architecture as the source model.

**What happened.** The crop-only method improved positive-frame Dice on all four still-image development cohorts and all six PolypGen centers. The gain did not replicate on the locked PolypGen sequence partition, where empty-frame errors increased. The method is an incremental contribution to source-free adaptation with a measured deployment trade-off. [Final methodology](FINAL_METHODOLOGY.md) · [Comparison results](../24_published_baselines/RESULTS.md)

1. [Problem and motivation](#1-problem-and-motivation)
2. [Technical foundations](#2-technical-foundations)
3. [Final pipeline](#3-final-pipeline)
4. [Why the approach changed](#4-why-the-approach-changed)
5. [Experimental design](#5-experimental-design)
6. [Results and contribution](#6-results-and-contribution)
7. [Limitations and implementation audit](#7-limitations-and-implementation-audit)
8. [Presentation and technical questions](#8-presentation-and-technical-questions)

## 1. Problem and motivation

**Segmentation** assigns a polyp or background label to every pixel in a colonoscopy image. The output should agree with the clinician's annotated region, including its extent and boundaries. **Cross-center transfer** asks how well those predictions carry over when the test images come from a different institution or acquisition setting. Lighting, scope hardware, color processing, magnification, lesion appearance and the frequency of empty frames can shift. A distant or flat lesion can occupy only a few tokens after resizing. Reflections and folds can resemble foreground. The proposal recorded preliminary differences in lesion size and empty-frame prevalence across the six PolypGen centers. [Original proposal, sections 1–2](../../ML_Project_Proposal.pdf) · [PolypGen dataset paper](https://www.nature.com/articles/s41597-023-01981-y)

The original proposal used agreement between two Kvasir-trained decoders as a measure of pseudo-label reliability. It aimed to improve at least three centers while retaining source performance and to compare against source-only, unweighted self-training, limited target supervision and existing methods. The project widened to ETIS, ClinicDB, ColonDB and a separate PolypGen sequence partition. The final question became whether **zoomed views can supply foreground that ordinary whole-frame self-training lacks**, and whether a decoder can learn enough from those views to keep deployment to one pass. [Original proposal, section 2.3](../../ML_Project_Proposal.pdf) · [Crop protocol](../20_global_local/PROTOCOL.md) · [Locked sequence protocol](VALIDATION_PROTOCOL.md)

The literature workbook helped identify three connected issues. PolypDINO and the Kvasir/PolypGen dataset entries motivate cross-center evaluation with foundation features. PolypMixNet and the small-object and multi-scale entries motivate examining pseudo-label quality and small-lesion overlap explicitly. The efficiency and benchmark entries motivate reporting latency and memory alongside Dice and documenting training access. Use the workbook to trace those ideas. Its own verification notes flag provisional results and metadata, so cite original papers for report claims. [Literature workbook](../../colorectal_polyp_segmentation_literature_review.xlsx) · [PolypDINO paper](https://www.researchgate.net/publication/393707743_PolypDINO_Adapting_DINOv2_for_Domain_Generalized_Polyp_Segmentation) · [PolypMixNet paper](https://www.sciencedirect.com/science/article/pii/S0010482524000908)

The practical constraint is that a hospital may have unlabeled local images and the source checkpoint but limited expert annotation time, training hardware and permission to reuse source images. Updating a small decoder on cached features lowers the amount of computation that needs gradients. Keeping the crop work offline avoids adding nine views to every new prediction. The approach still assumes access to representative local images and an adaptation environment. The recorded L4 measurements quantify one setup and the experiments evaluate retrospective masks. [Adaptation runner](../../scripts/run_final_crop_validation.py) · [Measured cost](#compute-and-model-size)

## 2. Technical foundations

| Concept | Meaning in this project |
| --- | --- |
| DINOv2 | A pretrained visual representation model. Its original self-supervised training used image-derived learning signals and a large curated image corpus. We load the released ViT-S/14 weights and use its spatial features. Our decoder learns to identify polyp pixels later from the Kvasir masks. |
| Vision transformer (ViT) | The image is a sequence of patch tokens with position information. Self-attention lets the feature at one position use information from other patches. For example, a small bright region can be interpreted together with nearby tissue rather than from its pixels in isolation. |
| Patch embedding | A learned projection maps each 14 × 14 RGB patch into a vector of length 384. A 448 × 448 input gives 32 × 32 patches. After the transformer, the 1,024 output patch vectors still correspond to positions in that grid. |
| Frozen feature extraction | DINOv2 runs in evaluation mode to calculate tokens. Its parameters take no optimizer steps and do not need gradients. We can reuse these tokens across seeds, folds and decoder fits. The forward passes are still a cost. |
| Convolutional decoder | A small spatial head reshapes tokens into a feature map, combines neighboring features with learned convolutions and enlarges the map through bilinear interpolation. Its last layer produces one foreground logit per output pixel. |
| Logit, sigmoid and probability cutoff | A logit is a real-valued score. The sigmoid maps it to a number between 0 and 1. A logit of 0 gives 0.50. We threshold resized probabilities at 0.50 during inference. High sigmoid scores are model outputs and may be poorly calibrated after a domain shift. |
| Pseudo-label and self-training | The fixed Kvasir model provides a guessed mask for each target fitting image. A copy of its decoder updates using those masks. The labels are fixed across the 50 updates in a fit. |
| Teacher, student and distillation | The teacher generates labels from nine views. The student learns from those labels using one whole view. This is cross-view self-training and can be described as hard-target distillation. The saved student has the same architecture as the teacher. The transfer concerns information from more views, and the objective uses binary targets with BCE and Dice. Classical distillation often uses temperature-scaled soft outputs. |
| Source-free domain adaptation | The fit starts from a source-trained checkpoint and uses unlabeled target data, with neither source images nor target annotations in the update batches. We separately use labeled source validation data to assess retention and target reference masks to score the experiments. |
| Domain generalization | The model is trained without using examples from the new test domain for adaptation. PolypDINO's Kvasir-to-PolypGen evaluation is a domain-generalization reference. The source-only row is our direct source-to-target test. |
| BCE and Dice loss | BCE penalizes a wrong score at each pixel and pushes the score toward its binary target. Soft Dice measures how well the predicted foreground mass overlaps the label. This gives a small foreground region a more direct role alongside the pixel-average BCE. |

The DINOv2 paper describes pretraining on a curated 142-million-image collection. The original training learns to match image-level representations across crops and predict representations for masked patches from visible teacher features. Those objectives produce useful generic image features. We start from the released weights. The teacher and student in our adaptation refer to polyp-mask prediction roles after that pretraining. [DINOv2 paper](https://arxiv.org/html/2304.07193) · [DINOv2 encoder code](https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py) · [Classical distillation](https://arxiv.org/abs/1503.02531) · [Project decoder and losses](../../scripts/ablation_multires.py) · [PolypDINO paper](https://www.researchgate.net/publication/393707743_PolypDINO_Adapting_DINOv2_for_Domain_Generalized_Polyp_Segmentation)

## 3. Final pipeline

![Final crop-only architecture showing source training, target adaptation and inference](architecture.svg)

### A. Build the source model

1. **Preprocess Kvasir RGB images.** Resize to a square 448 × 448, convert to a tensor and normalize each channel with means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]`. Resize ground-truth masks separately to 256 × 256 by nearest-neighbor interpolation to preserve discrete labels. Grayscale mask values of at least 128 count as foreground. [Image transform](../../scripts/extract_features.py) · [Source preparation](../../scripts/run_resolution_aware.py#L135) · [Mask loader](../../scripts/ablation_multires.py#L48)
2. **Extract features.** The released DINOv2 ViT-S/14 has a stride-14 patch projection, 12 transformer blocks and six attention heads. The segmentation path uses the final normalized patch tokens, `x_norm_patchtokens`. The class token participates inside DINOv2 and is omitted from the decoder input. Cached features are stored in FP16 and cast to FP32 for the decoder. [Backbone loader](../../scripts/cache_extension_features.py#L21) · [Feature extraction](../../scripts/extract_features.py#L90) · [Dataset reshape and decoder evaluation](../../scripts/ablation_multires.py#L66)
3. **Train the source decoder.** Use the fixed 800/200 Kvasir training/validation split. For each seed, train a randomly initialized head for 80 epochs with Adam, initial learning rate 0.001, cosine annealing and a batch size of **16 for the archived 448 checkpoints**. The source loss is BCE plus soft Dice. Keep the epoch with highest mean smoothed hard-mask Dice on the 256 × 256 validation grid. The validation images also support a separate native-size source-retention measurement later. [Fixed Kvasir split](../../data/splits/kvasir_train_val.json) · [Source checkpoint runner](../../scripts/run_resolution_aware.py#L156) · [Training objective and selection](../../scripts/ablation_multires.py#L91)

#### Shapes and parameter counts

| Operation | Tensor shape in batch notation | Parameters |
| --- | --- | ---: |
| RGB input | $[B,3,448,448]$ | — |
| DINOv2 output patch tokens | $[B,1024,384]$ | 22,056,576 |
| Restore the spatial feature map | $[B,384,32,32]$ | 0 |
| 3 × 3 convolution, BatchNorm, ReLU, 2× bilinear upsample | $[B,128,64,64]$ | 442,752 |
| Same block | $[B,64,128,128]$ | 73,920 |
| Same block | $[B,32,256,256]$ | 18,528 |
| 1 × 1 foreground head | $[B,1,256,256]$ | 33 |
| **Total deployed parameters** | | **22,591,809** |

For the first block, the convolution has $128 \times 384 \times 3 \times 3$ weights and 128 biases. BatchNorm adds 128 scales and 128 shifts. The three blocks pad the convolutions to keep their input grid size before each upsampling operation. Together with the final head, the decoder has **535,233** parameters. BatchNorm running means and variances are buffers, counted separately from parameters. The counts were cross-checked against the actual released backbone weights and the archived source and crop-only checkpoints. [PatchDecoder](../../src/patch_decoder.py) · [Archived deployment profile](../18_final/cost_profiles.csv) · [Example final checkpoint](seed42/crop_only_fold0.pt)

At 224 pixels, the same encoder and decoder architecture would produce a 16 × 16 token grid and 128 × 128 mask. The proposal's early resolution experiments favored 448. Doubling each side gives four times as many spatial tokens and can preserve more small-lesion detail. Keeping 448 fixed in the final ablations ensures they test the choice of pseudo-labels under a common deployment resolution. [Original proposal](../../ML_Project_Proposal.pdf) · [Grid constants](../../scripts/ablation_multires.py#L39) · [Crop ablation runner](../../scripts/run_novelty_benchmarks.py)

### B. Construct the crop pseudo-mask

On the 256 × 256 output canvas, the start coordinates in each axis are **0, 64 and 128**, with a side length of 128. Their Cartesian product yields nine boxes. Map each boundary to original pixel coordinates with `round(boundary × original_side / 256)`, cut the original RGB image, then resize each crop to 448 × 448. Adjacent boxes overlap by half a crop. Each canvas pixel is covered by one, two or four crops. [Crop coordinates and projection](../../scripts/global_local_views.py#L19)

**Example.** For a 1,920 × 1,080 frame, the crop is 960 × 540 before resizing. The horizontal starts are 0, 480 and 960 and the vertical starts are 0, 270 and 540. A 24-pixel-wide lesion projects to about $24 \times 448 / 1920 = 5.6$ input pixels from the whole frame, or $24 \times 448 / 960 = 11.2$ when it is fully visible in a crop. This gives the model more input pixels for the lesion and less surrounding context. Overlap increases the chance an edge-truncated lesion appears more completely in another view. [Crop feature extraction](../../scripts/global_local_views.py#L61)

The same fixed source decoder scores all nine crops. Apply sigmoid to the crop logits and bilinearly resize each 256 × 256 probability map to its 128 × 128 canvas region. Take the pixelwise maximum across covering crops. Threshold the stitched probabilities at **≥ 0.50**. The cached crop predictions use FP16 storage and the stitch accumulator uses FP32. The student sees the resulting binary mask. For instance, probabilities of 0.22, 0.41, 0.48 and 0.76 at one aligned location produce label 1, even if the full-frame source probability is 0.18. That same rule can propagate a confident mistake. The final crop-only pseudo-mask has no full-frame teacher term. [Prediction and stitch](../../scripts/global_local_views.py#L36) · [Crop-only selection](../../scripts/run_final_crop_validation.py#L206)

Let $F_\phi$ be the fixed encoder, $D_{\theta_s}$ the source decoder, $T$ the 448 preprocessing, $C_j$ the $j$-th crop and $P_j$ the bilinear projection of its probability map into canvas region $\Omega_j$.

$$
q_j=\sigma\left(D_{\theta_s}(F_\phi(T(C_j(x))))\right),\qquad
\hat{y}(u)=\mathbf 1\left[\max_{j:u\in\Omega_j}(P_j q_j)(u)\ge 0.50\right].
$$

### C. Fit the full-frame student

The student starts as a **deep copy** of the matching source decoder. The optimizer sees cached **whole-frame** target features and the already assembled binary pseudo-mask. The target training masks from the reference annotations are unused. The default branch passes an all-ones pixel weight array to the shared weighted loss helper, which is mathematically ordinary BCE plus soft Dice. No peer votes, confidence gates, Tversky weighting, LoRA or moving-average teacher are part of this arm. [Arm creation](../../scripts/run_final_crop_validation.py#L215) · [Shared fit dispatch](../../scripts/recall_training.py#L58) · [Optimization loop](../../scripts/ablation_multires.py#L220)

For batch size $B$, decoder-grid pixels $\Omega$, student logits $z_i(u)$ and probabilities $p_i(u)=\sigma(z_i(u))$, the loss is

$$
\begin{aligned}
\mathcal L_{\mathrm{BCE}}
&=-\frac{1}{B|\Omega|}\sum_{i,u}
\left[\hat y_i(u)\log p_i(u)+(1-\hat y_i(u))\log(1-p_i(u))\right],\\
\mathcal L_{\mathrm{Dice}}
&=1-\frac1B\sum_i
\frac{2\sum_u p_i(u)\hat y_i(u)+1}
{\sum_u p_i(u)+\sum_u\hat y_i(u)+1},\\
\mathcal L &=\mathcal L_{\mathrm{BCE}}+\mathcal L_{\mathrm{Dice}}.
\end{aligned}
$$

BCE is evaluated directly from logits with PyTorch's numerically stable routine. The soft Dice aggregates over the spatial pixels of each image and averages images. Its smoothing constant is 1. If two toy pixels have $p=(0.8,0.2)$ and $\hat y=(1,0)$, BCE is about 0.22 and soft Dice loss is about 0.13. Thresholding those two probabilities would give a perfect hard-mask score, while the training loss can still encourage more confident correct values. [Exact target loss code](../../scripts/ablation_multires.py#L220)

Each step selects a shuffled mini-batch of up to 16 images, runs the decoder in training mode, clears gradients, backpropagates and performs one Adam update at 0.001. It traverses the loader again if needed until there have been **exactly 50 optimizer updates**. For example, 200 fitting images give 13 batches per complete traversal, so 50 steps consume three full traversals and 11 more batches. The encoder and source teacher stay fixed. The student updates all decoder weights, including BatchNorm scale and shift, and BatchNorm running buffers update in training mode. The decoder then switches to evaluation mode. No target validation criterion picks a stopping step. [Adapter implementation](../../scripts/ablation_multires.py#L220) · [Fold isolation](../../scripts/run_final_crop_validation.py#L236)

### D. Predict on new frames

Load one adapted decoder for the relevant fit, put both modules into evaluation mode, and resize/normalize the complete input to 448 × 448. One DINOv2 forward pass supplies tokens and one decoder evaluation supplies logits. Apply sigmoid, bilinearly resize the **probability** map to the original width and height, and threshold at 0.50. This yields a native-size binary mask. Resize-before-threshold permits smooth boundaries at the final scale. The inference helper uses FP16 encoder inference on CUDA and casts tokens to FP32 for the head. [Inference entry point](../../scripts/predict_global_local.py) · [Native-resolution scorer](../../scripts/run_recall_study.py#L94)

```mermaid
flowchart LR
    X["Unlabeled target fitting frame"] --> C["9 overlapping crops"]
    C --> T["Frozen Kvasir teacher"]
    T --> M["Project, take max, threshold"]
    X --> F["One full-frame token grid"]
    F --> D["Student decoder"]
    M --> L["BCE + Dice loss"]
    D --> L
    L --> U["50 updates to decoder only"]
    U --> W["Save adapted decoder"]
    Y["New full frame"] --> A["One encoder pass"]
    A --> B["Adapted decoder"]
    W -. "load weights" .-> B
    B --> P["Native-resolution binary mask"]
```

## 4. Why the approach changed

| Stage | Evidence and decision |
| --- | --- |
| Normalization and alignment controls | Early CORAL aligned feature statistics. The local AdaBN control replaced decoder BatchNorm statistics, and offline Tent-style adaptation updated BatchNorm affine parameters to lower predictive entropy and estimated target moments on fitting frames. AdaBN and offline Tent scored 64.56% and 64.81% positive Dice on PolypGen versus 68.06% source-only. Matching distributions or making outputs more confident can preserve an incorrect segmentation. The observed drop establishes how these versions behaved here. [Early experiments](../../STATE.md) · [Normalization controls](../14_followup/REPORT.md) |
| Two-decoder agreement | The original implementation uses the anchor's hard mask as its label, with weight 1 where anchor and peer agree and 0.1 on disagreement. Two 448 decoders improved PolypGen positive Dice from 68.06% to 68.83%. A symmetric trio reached 68.89%, only +0.06 points over the pair, with a paired interval of −0.10 to +0.23. More votes produced little extra evidence of better overlap. [Agreement rule](../../scripts/run_resolution_aware.py#L35) · [Five-seed results](../13_resolution_aware/full_sweep/INTERPRETATION.md) |
| Recall audit | The two heads can agree on the wrong background label because they share the same encoder, training set and input information. For small PolypGen masks, both heads missed about 38.5% of annotated foreground pixels in the 256-grid audit, versus 18.9% expected under independent errors. Conservative confidence quotas can remove usable foreground. The supervised fitting-fold diagnostic with true masks raised seed-42 small-polyp Dice on ETIS from 35.39% to 64.12%, which shows headroom with the same features and decoder. [Pixel audit CSV](../19_recall/decoder_audit_summary.csv) · [Recall study verdict](../19_recall/VERDICT.md) |
| High-resolution repair | Stable 672 repair kept the 448 mask and added higher-resolution foreground supported by both the unflipped and flipped views. Tversky with weights 0.3 for false positives and 0.7 for false negatives favored recall. It improved recall and F2 over the same repair with Dice, with mixed overall and small-polyp Dice changes. Earlier LoRA plus agreement also raised PolypGen overlap while lowering small-polyp recall. Retain stable repair as an internal comparator. [Recall and Tversky results](../19_recall/VERDICT.md) · [Sequence comparator implementation](../../scripts/run_final_crop_validation.py#L215) |
| Crops and whole-frame fusion | A high-resolution full frame still covers the entire scene. A half-frame crop gives the stylized 2× enlargement described above while using the same 448 decoder input. The early global–local method **unioned** the source whole-frame mask with the stitched crop mask. Geometry and stitching were selected on Kvasir validation using the candidate union's F2, with added-pixel precision as tie-breaker. The initial union improved ETIS to 65.03%. Region verification could clean some teacher predictions but discarded useful foreground and lowered Dice in the matched soft-fusion tests. Crop-specific source heads and recalibrations had mixed downstream transfer. Parameter blending helped source retention on some pilots and cost small-polyp performance. [Geometry protocol](../20_global_local/PROTOCOL.md) · [Crop and verifier results](../20_global_local/VERDICT.md) · [Extensions and retention](../21_crop_extension/VERDICT.md) |

### Why the final method keeps crops alone

The matched ablation holds the student architecture, source initialization within seed, target folds and update budget fixed. The three self-training arms differ in their targets. **Whole-frame only** uses the source model's mask on the resized complete frame. **Crop-only** uses the max-stitched mosaic. **Union** takes the Boolean OR of those masks, so every crop positive survives in the union teacher. **Source-only** is the fourth reference with no adaptation. All three adapted students infer on full frames. [Matched ablation runner](../../scripts/run_novelty_benchmarks.py#L28)

| Development cohort | Source-only | Whole-frame masks | Crop masks | Union masks |
| --- | ---: | ---: | ---: | ---: |
| PolypGen stills | 68.06% | 68.66% | **70.78%** | 69.46% |
| ETIS | 56.77% | 58.29% | 64.39% | **65.03%** |
| CVC-ClinicDB | 76.95% | 77.11% | 78.22% | **78.36%** |
| CVC-ColonDB | 62.62% | 65.31% | 65.11% | **67.11%** |

Crop-only gave stronger small-polyp Dice than the union on **all four** cohorts and better overall Dice and empty-frame specificity on PolypGen. The union recovered more foreground and improved overall ColonDB Dice by 2.00 points. In the teacher-pixel audit, only **29.18%** of the whole-frame foreground added to crops on positive C2 frames was correct, versus **74.26%** on ColonDB. This helps explain why keeping every extra positive can help one cohort and hurt another. The final choice prioritizes a single fixed method, PolypGen performance and small-polyp overlap. Both crop methods have the same deployment graph. [Matched results](../22_novelty_benchmarks/students.csv) · [Teacher additions](../22_novelty_benchmarks/teacher_added_pixels.csv) · [Selection recorded before sequence scoring](VALIDATION_PROTOCOL.md)

## 5. Experimental design

### Datasets and folds

| Dataset | Role and scored frames | How we formed the splits |
| --- | --- | --- |
| Kvasir-SEG | Labeled source, 1,000 annotated images | Fixed 800 to train each source decoder, 200 to select its epoch and evaluate source retention. Those 200 are source validation images. |
| PolypGen stills | Six target centers, 1,536 frames of which 1,411 have foreground | Three folds **within each center**. Exact file duplicates are kept in the same group. The archived fold CSVs are identical across all five seeds. |
| ETIS | External development cohort, 196 positive frames | 148 groups formed by exact decoded RGB or DCT perceptual hash distance ≤4. Three folds of 66, 65 and 65 frames. |
| CVC-ClinicDB | External development cohort for the crop method, 612 positive frames | 29 supplied sequences combined into 28 groups after the similarity checks. Three folds of 206, 206 and 200 frames. The archive was prospective for an earlier protocol. The later crop selection examined these results. |
| CVC-ColonDB | External development cohort, 380 positive frames | 282 similarity groups in three folds of 127, 127 and 126. No sequence IDs were supplied in the local archive. |
| PolypGen sequences | Locked later validation, 1,430 frames of which 491 are positive and 939 empty | Sample up to 32 evenly spaced frames per released sequence. Screen against source and development images, then keep sequence groups together across three folds. Sequence groups are pooled for fitting across the partition. |

[Kvasir split](../../data/splits/kvasir_train_val.json) · [PolypGen stills manifest](../13_resolution_aware/full_sweep/seed42/folds.csv) · [ETIS provenance](../14_followup/etis_provenance.json) · [CVC provenance](../18_final/confirmation/provenance.json) · [Sequence provenance](provenance.json)

For each held-out fold, the student fits on the other two folds and is then scored on the held-out frames. Rotate through all three folds. The grouping controls certain forms of near-duplicate or temporal leakage. Patient linkage is unverified. A new hospital is the target domain in the still-image setting, and we adapt with some unlabeled images from that hospital before evaluating the remaining images. This is within-target held-out evaluation after adaptation. [Crop-control fold loop](../../scripts/run_novelty_benchmarks.py#L54) · [Fold and overlap audit](../18_final/FOLD_AUDIT.md)

Use seeds **42, 43, 44, 45 and 46**. They repeat source initialization and target shuffling under the same partitions. Five scores for the same frame are repeated model measurements of that frame, and averaging them stabilizes the estimate. They do not create five independent clinical samples. The main still-crop control contributed **405 decoder fits** across nine sites, five seeds, three folds and three adapted arms. The sequence study used **75 decoder fits**, including 15 crop-only fits, across five adapted arms, five seeds and three folds. The frozen source arm is scored without a fit. [Crop-control audit](../22_novelty_benchmarks/REPORT.md#what-the-whole-frame-teacher-adds) · [Sequence run logs](logs/) · [Example completion marker](seed42/complete.json)

### What we score and why

Let $TP$ be predicted foreground pixels inside the reference, $FP$ predictions outside it and $FN$ labeled pixels that were missed. All reported target scores compare binary masks at the original image resolution.

| Measure | Interpretation |
| --- | --- |
| Dice $2TP/(2TP+FP+FN)$ and IoU $TP/(TP+FP+FN)$ | Mask overlap. Dice is reported on positive frames for the headline result. All-frame Dice includes empty references and assigns 1 when both masks are empty. |
| Recall $TP/(TP+FN)$, precision $TP/(TP+FP)$ | How much true foreground was found and how much predicted foreground was correct. These can move in opposite directions. |
| $F_2=5TP/(5TP+FP+4FN)$ | A pixel overlap score that emphasizes recall. It is computed per image before averaging. |
| Zero-overlap miss | On a positive frame, $TP=0$. Different from a low score while still touching a lesion. |
| Small-polyp scores | Restrict to positive references covering strictly less than 1% of that frame. This is an image-area definition and carries no physical polyp diameter interpretation. |
| Empty-frame specificity | Fraction of negative frames with predicted area **≤0.5%** of the frame. We also track any positive pixel and false foreground area. |
| Kvasir retention | Native-size mean source-validation Dice before and after fitting to target. The proposal aimed for no degradation. The later analyses use a tolerance of 0.50 percentage points. |

**Example.** If $TP=60$, $FP=30$, and $FN=40$, precision is 66.7%, recall is 60.0%, Dice is 63.2% and $F_2$ is 61.2%. On an empty frame with 0.3% predicted foreground, the decision counts as specific under the 0.5% area rule. That frame still has a false foreground pixel and its all-frame Dice is 0. This explains why specificity and all-frame Dice can tell different stories. [Scoring code](../../scripts/recall_metrics.py#L31) · [Area threshold](../18_final/detection_threshold.json)

### Aggregation and statistical comparisons

Average repeats per frame, then average eligible frames within each center. PolypGen stills give each of the six center means equal weight. A paired contrast subtracts methods on the same seed, fold and frame, then averages seed differences before resampling groups. The development comparisons draw 20,000 bootstrap samples within each site. The locked sequence code resamples groups within the release strata and computes a frame-weighted mean. A supplementary readout gives each sequence equal weight. A 95% interval spanning zero leaves the direction uncertain for that comparison. Holm adjustment controls the family-wise error rate for the specified comparison family. The eight development tests were the four cohort comparisons of the union against each single-view arm. Other development contrasts, including crop-only versus source-only, are exploratory. In the locked validation, Holm covers the two predefined positive-Dice comparisons against source-only and stable repair. [Development resampling](../../scripts/summarize_novelty_benchmarks.py) · [Bootstrap and Holm implementation](../../scripts/make_final_tables.py#L96) · [Locked analysis](../../scripts/summarize_final_crop.py)

## 6. Results and contribution

### What changed on the development cohorts

| Cohort | Positive Dice, source → crop | Dice difference | Paired 95% interval, points | Pixel recall, source → crop | Complete misses, source → crop |
| --- | ---: | ---: | ---: | ---: | ---: |
| PolypGen stills | 68.06% → 70.78% | +2.72 pp | +2.04 to +3.43 | 76.06% → 76.49% | 8.27% → 6.01% |
| ETIS | 56.77% → 64.39% | +7.62 pp | +3.97 to +11.44 | 59.03% → 67.67% | 24.29% → 12.76% |
| CVC-ClinicDB | 76.95% → 78.22% | +1.27 pp | −0.04 to +2.93 | 76.99% → 77.01% | 4.67% → 2.61% |
| CVC-ColonDB | 62.62% → 65.11% | +2.48 pp | +0.48 to +4.55 | 60.64% → 65.33% | 11.11% → 5.63% |

All four point estimates improved, with the clearest absolute gain on ETIS. ClinicDB's overall interval spans zero. A difference of 7.62 points means subtracting the two percentage-form Dice scores. It is distinct from relative improvement. These are repeated **development** estimates after method exploration. Relative to stable 672 repair plus Tversky, crop-only gained **1.95 points on PolypGen** (95% interval +1.33 to +2.59) and **6.07 on ETIS** (+2.83 to +9.61). ColonDB was 1.17 points lower than stable repair, with an interval spanning zero. [Source results](../19_recall/archived_summary.csv) · [Crop results](../22_novelty_benchmarks/students.csv) · [Paired effects](../22_novelty_benchmarks/paired.csv)

| PolypGen center | Total / positive frames | Source-only Dice | Crop-only Dice |
| --- | ---: | ---: | ---: |
| C1 | 256 / 251 | 73.32% | 75.43% |
| C2 | 301 / 270 | 73.43% | 76.28% |
| C3 | 456 / 455 | 80.71% | 82.06% |
| C4 | 227 / 146 | 47.96% | 54.03% |
| C5 | 208 / 206 | 57.02% | 59.89% |
| C6 | 88 / 83 | 75.91% | 77.00% |

Every center's Dice point estimate improved. C4 had the largest change and still had the lowest absolute score. The number of empty frames varies from one at C3 to 81 at C4. Dataset-level specificity gives centers equal weight, so small empty subsets matter. On PolypGen stills, source-only and crop-only specificity were **61.43% and 62.39%**, with all-frame Dice **66.02% and 68.23%**. The union's scores were 59.66% and 66.46%. The other three still-image cohorts supply only positive masks, so their empty-frame specificity is undefined. [Source scores by center](../19_recall/archived_per_center.csv) · [Crop scores by center](../22_novelty_benchmarks/students_by_center.csv)

| Small-polyp subgroup | Frames | Dice, source → crop | Recall, source → crop | Misses, source → crop |
| --- | ---: | ---: | ---: | ---: |
| PolypGen stills | 123 | 33.04% → 40.69% | 48.79% → 56.29% | 33.91% → 23.86% |
| ETIS | 62 | 34.52% → 52.68% | 38.49% → 62.72% | 49.35% → 19.35% |
| CVC-ClinicDB | 13 | 44.31% → 43.38% | 57.58% → 64.77% | 38.46% → 23.08% |
| CVC-ColonDB | 45 | 27.22% → 47.38% | 28.65% → 54.21% | 44.89% → 16.89% |

Small-polyp recall improved in all four cohorts, with Dice gains in three. The 13 ClinicDB frames illustrate how touching more of the lesion can coexist with lower Dice if the prediction includes extra background. That subgroup is small. Crop-only also improved overall F2 on the four still cohorts, including **57.52% to 65.28% on ETIS**. [Source small-mask scores](../19_recall/archived_by_size.csv) · [Crop small-mask scores](../22_novelty_benchmarks/students_by_size.csv) · [Overall F2](../22_novelty_benchmarks/students.csv)

### Published-model comparisons

| Positive-frame Dice | PolypGen stills | ETIS | CVC-ClinicDB | CVC-ColonDB | PolypGen sequences |
| --- | ---: | ---: | ---: | ---: | ---: |
| Our crop-only student | 70.78% | 64.39% | 78.22% | 65.11% | 56.68% |
| EndoKED-SEG author checkpoint | 78.55% | 81.85% | 86.81% | 80.64% | 69.44% |
| LiteMamba-Seg author checkpoint | 78.75% | 76.57% | Excluded | 78.44% | 73.16% |

We scored released weights on the same local frames and masks using their own preprocessing and decision rules. EndoKED's zero-shot release was trained with pseudo-masks from a private clinical corpus. LiteMamba used a labeled development pool of 900 Kvasir and 550 ClinicDB frames. We excluded its ClinicDB test row to avoid overlap with development. Both released models scored higher on positive-frame Dice in every available comparison. Their training data budgets differ from ours. Source-only and the matched crop ablations answer what our adaptation changed with the same training budget. [Local scores and protocols](../24_published_baselines/RESULTS.md) · [Cohort alignment](../24_published_baselines/cohort_alignment.csv) · [EndoKED paper](https://doi.org/10.1038/s41551-025-01500-x) · [LiteMamba paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13652270/)

**PolypDINO is paper-reported.** The six Table 1 center rows average **79.74%** for PolypDINO and **81.73%** with active boundary loss. The authors use labeled Kvasir training with an 80/10/10 split, DINOv2 ViT-L/14 with LoRA, Mask2Former and evaluation on PolypGen stills without target fitting. Its reported still-frame set and source split differ from ours, and identical empty-mask handling is unverified. The author's repository exposed a README without a runnable checkpoint when checked. [Original PolypDINO paper](https://www.researchgate.net/publication/393707743_PolypDINO_Adapting_DINOv2_for_Domain_Generalized_Polyp_Segmentation) · [Table 1 transcription](../24_published_baselines/polypdino_table1.csv) · [Author repository](https://github.com/Mansoor-at/PolypDINO)

The project also includes a matched-budget **RPANet-inspired partial port**, a short-budget **RepMatters** retraining from author components and **RPG-SAM** author inference under a local one-shot support protocol. The **Tell2Adapt-inspired RGB run** substitutes our student and uses BiomedParse, whose documented supervised corpus includes PolypGen. These are different evidence levels from an official trained checkpoint. The detailed audit documents what was reused. [Benchmark inventory and results](../22_novelty_benchmarks/REPORT.md#4-benchmark-shortlist-and-evidence-levels) · [Tell2Adapt port status](../15_tell2adapt/STATUS.md)

### Compute and model size

| Same NVIDIA L4, batch size one | Deployed parameters | Median decoded-image-to-mask time | Peak PyTorch GPU allocation |
| --- | ---: | ---: | ---: |
| Our crop-only student | **22.59M** | 28.4 ms | **75 MiB** |
| EndoKED-SEG | 25.11M | 28.7 ms | 160 MiB |
| LiteMamba-Seg | 26.81M | **20.6 ms** | 188 MiB |

The same-L4 profile used 24 preloaded images, four measured passes per model after warm-up, each pipeline's normal size and numeric precision, and a native-size CPU mask. It excludes disk I/O and uses PyTorch allocation as the memory measure. Our deployed pipeline used less memory, had latency similar to EndoKED and was slower than LiteMamba. The earlier 16.24 ms number is an archived **mean** on 12 Kvasir frames. The 24-image median comes from the later one-off comparison, recorded in the methodology document. These values depend on the sample and pipeline. [Same-L4 benchmark protocol](FINAL_METHODOLOGY.md#model-size-speed-and-adaptation-cost) · [Archived profile](../18_final/cost_profiles.csv)

The **535,233** trainable decoder parameters are about **2.37%** of the 22.59M total. The median 50-step decoder fit was **1.42 seconds** on the sequence experiment after caching. This timer starts after crop label construction. The three workers took **44.32–52.18 seconds each** to encode the nine crop views, for **12,870 crop evaluations** across 1,430 frames. Full-frame feature extraction and mask generation are additional offline work. The validation scripts also encoded 672 and flipped views for comparators. A crop-only deployment needs neither of those views, and its offline fit requires only the nine crops and full-frame features. [Fit timing](cost_and_source_retention.csv) · [Feature-run logs](logs/) · [Cache implementation](../../scripts/run_final_crop_validation.py#L162)

**PolypDINO has 304.20M parameters, about 13.5 times our model's count.** Our model has 92.6% fewer deployed parameters. The paper reports 2.53M trainable during its fine-tuning and 15.7 ms per 512 × 512 image on a V100. Its parameter count supports a size comparison. The distinct GPU, image size and timing procedure leave relative latency unresolved. The design achievement is that crop adaptation preserves the **same** single-pass architecture as our frozen source model. [PolypDINO Table 5](https://www.researchgate.net/figure/Table-showing-ablation-study-on-model-complexity-Inference-speed-is-re-ported-on-image_tbl3_393707743)

### What the literature already did and what we contribute

| Closest precedent | What carries over and where our experiment differs |
| --- | --- |
| HRDA | Uses overlapping high-resolution crops and contextual fusion to make target pseudo-labels in urban adaptation. Appendix F already distills those labels into a faster **single-scale DeepLabV2**. Our project uses one fixed, source-trained teacher with a simple crop-only maximum projection and decoder-only adaptation on unlabeled colonoscopy frames. The general idea of using expensive high-resolution supervision for a cheaper single-scale model predates us. [HRDA, section 4.3 and Appendix F](https://arxiv.org/html/2204.13132) |
| RPANet and Tell2Adapt | RPANet already adapts polyps without source data using foreground contrasts and prediction fusion. Tell2Adapt uses an external promptable teacher to guide a smaller segmenter in source-free medical adaptation, including polyps. Here the views come from the existing Kvasir model and a fixed RGB crop grid. [RPANet](https://arxiv.org/html/2308.06665v1) · [Tell2Adapt](https://arxiv.org/html/2603.05012v1) |
| CoTwin and RD-Net | CoTwin combines shifted crop pseudo-labels in semi-supervised medical segmentation. RD-Net uses complementary depth and RGB training signals for a polyp model with RGB-only inference. Our fitting stage uses no labeled target subset or auxiliary imaging modality. [CoTwin](https://openaccess.thecvf.com/content/CVPR2025W/WiCV/papers/Kumari_Leveraging_Fixed_and_Dynamic_Pseudo-Labels_in_Cross-Supervision_Framework_for_Semi-Supervised_CVPRW_2025_paper.pdf) · [RD-Net](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Boost_the_Inference_with_Co-training_A_Depth-guided_Mutual_Learning_Framework_CVPR_2025_paper.pdf) |
| PolypDINO and Polyp-DiFoM | PolypDINO establishes DINOv2-based generalization for Kvasir-to-PolypGen. Polyp-DiFoM transfers foundation-model features into compact polyp segmenters using labeled training data. Our supervision is from hard masks across views of one source model. [PolypDINO](https://www.researchgate.net/publication/393707743_PolypDINO_Adapting_DINOv2_for_Domain_Generalized_Polyp_Segmentation) · [Polyp-DiFoM](https://arxiv.org/html/2512.09307v1) |

**Defensible contribution.** We tested a compact instance of crop-to-full-frame self-training for source-free cross-center polyp segmentation. Matched experiments isolate the supervision views, quantify correlated misses and show when crop-derived foreground helps small polyps. Separate sequence validation shows where those gains fail to carry over. The evidence supports an incremental method and analysis under explicit access and deployment constraints. It does not establish a new state of the art or the first use of multi-view pseudo-labeling. [Prior-art assessment](../22_novelty_benchmarks/REPORT.md)

## 7. Limitations and implementation audit

### The locked sequence experiment

The validation rule was written before training or scoring this partition. The image-only overlap screen examined 3,725 source/development frames and removed 18 sampled matches. It left **1,430 frames in 46 released folders and 45 groups**, with folds of 462, 507 and 461 frames. An annotated sequence may contain empty frames. There were 736 frames from negative-only folders and another 203 empty frames in annotated sequences, for 939 total empty frames. This is a separate sample from the same PolypGen release. Patient independence from the still frames is unverified. [Validation protocol](VALIDATION_PROTOCOL.md) · [Provenance](provenance.json) · [Overlap audit](overlap_audit.csv) · [Scoring data](summary.csv)

| Sequence metric | Frozen source | Crop-only | Interpretation |
| --- | ---: | ---: | --- |
| Positive Dice | 56.65% | 56.68% | +0.03 points, with a grouped 95% interval of −2.96 to +2.83 and Holm-adjusted $p=1.00$. |
| All-frame Dice | 48.61% | 40.09% | Empty frames change the conclusion about overall usefulness. The internal two-decoder agreement row scored 50.55%. |
| Recall / F2 on positive frames | 62.23% / 58.28% | 60.52% / 57.61% | The recall and F2 gains from the still-image studies did not repeat. |
| Complete misses on positive frames | 15.48% | 14.18% | A lower point estimate, with paired uncertainty spanning zero. |
| Small-polyp Dice, 32 frames | 22.24% | 22.47% | Near-flat Dice. Small-polyp zero-overlap misses increased from about 54.4% to 58.1%. |
| Empty-frame specificity | 60.55% | 49.12% | −11.44 points, with a grouped 95% interval of −15.73 to −6.96. |
| Empty frames with any foreground | 55.59% | 68.58% | More empty frames contained some false foreground. |
| Native Kvasir validation Dice | 87.09% | 84.97% | The 2.12-point drop exceeds the 0.50-point tolerance. |

Crop-only also failed to show an advantage over stable 672 repair for the second locked positive-Dice contrast. The point estimate was −0.78 points, interval −3.68 to +1.69 and adjusted $p=1.00$. Giving each sequence equal weight gave 54.74% crop-only versus 56.15% source-only. Excluding whole held-out groups implicated in the overlap screen left 1,256 frames, with 51.96% versus 52.69%. These checks reinforce that the still-image gains were cohort-dependent. A $p$-value of 1 here provides no evidence of an improvement. The interval shows that both modest gains and losses remain compatible with this sample. [Locked contrasts](paired.csv) · [Equal-sequence-weight scores](equal_sequence_weight.csv) · [Overlap sensitivity](screened_groups_summary.csv)

### What might explain the limits

- **Pseudo-label feedback.** Max stitching can preserve a true region seen in only one view and can also give a reflection, fold or other spurious region a positive label. Cropping can remove surrounding context. The student may inherit these errors. This mechanism is plausible and agrees with the observed empty-frame problem. The experiment does not isolate which image properties caused the change.
- **Source retention.** The decoder is adapting to pseudo-labels from the target pool. BatchNorm and trainable head weights can shift toward that pool, even with constant encoder weights. Across the four development cohorts, Kvasir Dice fell by **1.31–3.63 points**. The combined proposal objective was only partly achieved. Six PolypGen center point estimates improved, and source retention missed the target. [Development retention](../22_novelty_benchmarks/students.csv) · [Locked retention](cost_and_source_retention.csv)
- **Dataset structure and selection.** Still-image outcomes informed method selection. The sequence sample contains temporal neighbors, many empty frames and only 32 small masks from 11 groups. A fixed method failing to improve on this partition is evidence against a general gain. It does not tell us whether temporal correlation, sampling, acquisition or another distribution change drove the result. Similarity and sequence grouping reduce some overlap risk. We lack the patient IDs for a patient-level guarantee. [Development audit](../18_final/FOLD_AUDIT.md) · [Locked protocol and split](VALIDATION_PROTOCOL.md)
- **External and deployment scope.** External checkpoints differ in supervision and preprocessing. EndoKED's per-frame min–max rule may mark pixels even when all raw probabilities are weak. Its fixed-sigmoid diagnostic still predicted some foreground on 98.30% of empty sequence frames. LiteMamba's labeled data exposure rules out our ClinicDB row. The L4 measurements cover a small software benchmark. They do not establish clinical accuracy, continuous-video throughput, energy use, latency on hospital hardware or a universal speed ranking. [External protocols and empty-frame results](../24_published_baselines/RESULTS.md)

### What to correct or label carefully in earlier material

| Earlier wording or artifact | What the implementation or outputs establish |
| --- | --- |
| The previous methodology states source batch size 32. | The source trainer's default is 32, but the actual archived runner supplies **16 for the 448 source checkpoint** and 32 for 224. The archived settings record the same SHA-256 as the current runner. The final adapter also uses batches of up to 16, for 50 steps. [Earlier methodology](FINAL_METHODOLOGY.md#architecture-and-learning-procedure) · [Actual source override](../../scripts/run_resolution_aware.py#L31) · [Checkpoint call](../../scripts/run_resolution_aware.py#L156) |
| The source checkpoint metadata and its log call epoch-selection Dice `source_val_native_dice`. | That checkpoint value comes from thresholded predictions on the **256 × 256 decoder grid**, with smoothing 1. Native-size Dice is recomputed from the original-resolution masks for retention. The source training loop evaluates `model(x)` separately for BCE and Dice while in training mode. The adaptation loop computes the logits once per batch. [Source training and validation](../../scripts/ablation_multires.py#L99) · [Checkpoint metadata](../../scripts/run_resolution_aware.py#L156) · [Native retention metric](../../scripts/recall_training.py#L480) |
| The decoder docstring gives 16 × 16 in and 128 × 128 out. | Those sizes describe the 224-input configuration. The layers are spatially flexible. The final 448 input gives 32 × 32 tokens and 256 × 256 logits. [Decoder](../../src/patch_decoder.py) · [Grid constants](../../scripts/ablation_multires.py#L39) |
| Some earlier reports refer to “hard crop” or “global–local crop” as the best method. | Those earlier numbers refer to the **whole-frame OR crop** union. The selected final arm is **crop-only supervision** with a whole-frame student. On ETIS, 65.03% is the union and 64.39% is crop-only. On PolypGen, 69.46% is the union and 70.78% is crop-only. [Earlier verdict](../20_global_local/VERDICT.md) · [Matched arm code](../../scripts/run_novelty_benchmarks.py#L28) · [Final control scores](../22_novelty_benchmarks/students.csv) |
| 1,537 in the PolypGen paper comparison versus 1,536 scored stills locally. | C3 has 457 raw images and 456 scored. The raw `C3_EndoCV2021_00489].jpg` has no mask at the path produced by the configured pairing rule, which only exports images with matching masks. The local manifest documents the evaluated set. [Pairing code](../../scripts/extract_features.py#L34) · [Dataset configuration](../../configs/datasets.yaml) · [Local manifest](../13_resolution_aware/full_sweep/seed42/folds.csv) |
| “Target masks are only for scoring” applied to the entire project history. | This describes how held-out labels are used in the locked sequence validation and how masks are excluded from crop-only optimizer batches. The general extraction utility also reads masks to record patch-label diagnostics, and development analyses used labels for diagnostics and choosing among variants. Neither feeds target reference labels into the final adaptation loss. A separate supervised diagnostic deliberately uses true fitting-fold masks and has a different budget. [Generic cache export](../../scripts/extract_features.py#L71) · [Crop-only fit](../../scripts/run_final_crop_validation.py#L236) · [Supervised diagnostic](../19_recall/VERDICT.md) |
| Older reports use “empty false positives” alongside specificity. | Some earlier tables count **any** predicted foreground pixel. The final specificity measure treats a negative frame as correctly rejected when prediction area is **≤0.5%**. Report the metric and cutoff together. The small-polyp area denominator is the whole original image. [Earlier counts](../13_resolution_aware/full_sweep/INTERPRETATION.md) · [Final scoring formulas](../../scripts/recall_metrics.py#L31) |
| The frozen source model led on sequence all-frame Dice. | This is true in the table with the two released baselines and our two main variants. The broader internal study has a higher two-decoder agreement score of 50.55%. Keep the scope attached to the ranking. [External table](../24_published_baselines/RESULTS.md) · [All internal sequence arms](summary.csv) |
| 16.24 ms, 28.4 ms and 1.42 seconds appear in the reports. | They refer to the archived Kvasir inference mean, the later same-L4 inference median, and decoder fitting with already cached inputs, respectively. Crop encoding is timed separately. [Archived inference](../18_final/profiles/deploy_448.csv) · [L4 comparison details](FINAL_METHODOLOGY.md#model-size-speed-and-adaptation-cost) · [Fit timing](cost_and_source_retention.csv) |

## 8. Presentation and technical questions

### Explain it to someone new to the project

“We taught a small model to outline polyps using labeled images from one dataset. At another center, we let the model zoom into nine overlapping parts of each unlabeled training image. Those views sometimes reveal a polyp the whole image makes hard to see. We combine the guesses into a mask and teach a copy of the model to predict that mask from the whole image. It can then process new images in a single pass. This helped on our four still-image datasets, especially ETIS. It did not help on the separate video sample, where the adapted model raised more false alarms on empty frames.”

### Explain it to a graduate ML audience

“We use source-free self-training with a frozen 448-input DINOv2 ViT-S/14 and a 535K-parameter convolutional decoder trained on Kvasir-SEG. On unlabeled target fitting frames, the fixed source decoder labels nine overlapping half-frame tiles. We bilinearly project the tile probabilities to a common 256-grid, aggregate by pixelwise maximum and threshold at 0.5. A source-initialized student minimizes unweighted BCE plus soft Dice on these hard labels for 50 Adam updates, using frozen whole-frame tokens. The model serves a native-resolution mask from one 448-input pass. Matched grouped-fold ablations isolate the label views, and the locked sequence evaluation tests whether the development gains transfer.”

### Three contributions to put on a slide

- **A compact adaptation procedure.** Crop supervision uses only unlabeled target images and the existing model. Only 2.37% of its parameters train during adaptation, and deployment retains one full-frame pass.
- **A measured change to supervision.** PolypGen Dice rose from 68.06% to 70.78% and ETIS from 56.77% to 64.39%. Small ETIS masks scored 34.52% to 52.68%. The matched union control shows where adding more foreground helps and where it introduces errors.
- **An explicit boundary on the claim.** The locked sequence result was 56.65% to 56.68% positive Dice with worse specificity and Kvasir retention. Published models scored higher on positive-frame Dice under their own training regimes. The contribution is the adaptation design and the evidence about its trade-offs.

### Questions to practice

**1. Why use DINOv2 and freeze it?** The pretrained patch representation already contains useful spatial features, and freezing allows us to cache those features and backpropagate through only a small head. It restricts the ability to fix errors in the representation. The labeled fitting-fold diagnostic suggests target-label quality mattered substantially with these frozen features.

**2. What is the exact spatial path through the network?** A 448 × 448 image has 32 × 32 non-overlapping 14-pixel patches. Each final token has 384 values. Reshape to 384 channels on the 32-grid. The three blocks produce 128 channels at 64, 64 at 128 and 32 at 256. The 1 × 1 layer gives a single foreground logit per 256-grid pixel. The final mask returns to the original dimensions.

**3. Why use overlapping crops and maximum stitching?** Overlap improves coverage near crop edges. The maximum retains a strong foreground signal from one useful view even when the others miss it. An average would dilute that signal, and a maximum can amplify false positives. The grid and stitch were selected using a source-validation criterion and held fixed in the sequence test.

**4. Is it distillation? Where are the teacher and student?** The original source model in crop mode is the teacher. The copy with trainable decoder weights and full-frame input is the student. “Cross-view self-training with hard targets” describes the actual algorithm. It distills the benefit of multiple views into one view and uses BCE plus Dice, with no soft-logit or feature matching.

**5. Why use BCE and Dice together?** BCE penalizes wrong pixel probabilities. Soft Dice rewards the overlap relative to the amount predicted and labeled, which matters for sparse polyps. Explain the two-pixel example in section 3C to distinguish training loss from the thresholded metric.

**6. Why 50 steps? What changes in those steps?** We held the existing 50-update budget constant across adaptation arms to compare their labels fairly. Each update uses one shuffled batch of frozen whole-frame tokens and hard masks. Adam changes decoder weights and BatchNorm affine parameters, while training mode updates the BN buffers. The source teacher is fixed. We did not establish 50 as a universally optimal number.

**7. Is it truly source-free if we use Kvasir?** The source model is trained using Kvasir once. The target fit needs the checkpoint and unlabeled target frames. Kvasir validation measures whether the adapted model keeps its source performance. It does not supply adaptation gradients or a target-fit stopping criterion.

**8. Why move away from agreement or use crops without the whole-frame mask?** Agreement changes which original anchor labels count most. It cannot restore foreground the teachers all miss. Zoomed views can add that information. The union had higher recall and helped ColonDB, while crop-only improved small-mask Dice consistently over the union and performed better on PolypGen overall. The component ablation is the evidence behind that choice.

**9. Did you train on the test frames? Are five seeds five independent tests?** Each held-out frame is scored by a decoder fitted to the other two grouped folds. The same partitions are reused across seeds. We average repeats and resample groups for uncertainty. The sequence study also screened image overlap, but the lack of patient linkage limits independence claims. The four still-image cohorts informed model selection.

**10. Did you improve every dataset and every center?** Positive Dice point estimates rose on all four still cohorts and all six PolypGen centers. ClinicDB's Dice interval spans zero, and its small-mask Dice went down. The later sequence result did not establish a gain. Give the population and metric with any improvement claim.

**11. How can better recall coexist with worse Dice?** Recall ignores false positives. If a larger mask covers more of the lesion and adds many extra background pixels, recall rises while precision and Dice can fall. The C2 union and the ClinicDB small-mask comparison are examples. On empty images the 0.5% specificity cutoff can also tolerate some foreground that all-frame Dice penalizes.

**12. What did you contribute beyond earlier global–local papers?** Crop pseudo-labels and single-scale students have precedent, including HRDA's distillation appendix. Our extension applies the idea with a single fixed source model, hard crop-only labels, no labeled target samples and a decoder-only budget for cross-center polyps. The matched crop, whole-frame and union evidence and the separate failure-case validation are the useful part of the contribution.

**13. Are you better than PolypDINO or more computationally efficient?** PolypDINO's reported positive Dice is higher under its own test protocol, and it deploys 304.20M parameters versus our 22.59M. We verified lower runtime memory than EndoKED and LiteMamba in the same-L4 benchmark, with similar latency to EndoKED and slower latency than LiteMamba. Crop generation still costs offline compute. Use the table to specify which aspect is more efficient.

**14. Why didn't you reproduce every published method?** PolypDINO had no runnable public checkpoint. The two author checkpoints were usable and evaluated on the same test frames. RPANet and the Tell2Adapt-inspired port help explain the relationship to prior work, with material differences from their full methods. Same test data improves comparability. Training access, architecture and supervision still differ.

**15. What would have to improve for a real deployment claim?** Source retention and empty-frame behavior are the clearest weaknesses. A stronger follow-up would evaluate false alarms and missed lesions on genuinely independent, prospectively collected continuous videos with patient linkage, and measure actual deployment throughput and costs. The existing experiments establish how the fixed algorithm behaved on the available retrospective benchmarks.
