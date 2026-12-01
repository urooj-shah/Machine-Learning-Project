# Novelty and competitiveness of source-free global–local polyp segmentation

**Assessment.** This is a credible graduate course project if framed as a measured extension of multi-resolution self-training to source-free polyp segmentation with fixed single-pass inference. Its algorithmic novelty is modest. HRDA already uses overlapping high-resolution crops plus a low-resolution context prediction to generate pseudo-labels. Recent medical methods already transfer complementary training views into one inference model. The new experiment shows why isolating the two views matters. Crops alone reached **70.78% Dice on PolypGen**, above **69.46%** for the union, while the union yielded higher overall Dice on ETIS and ColonDB. The published-method comparisons support a constrained empirical contribution.

I checked the **COMP 5116 Fall 2026 project instructions supplied in this conversation**, the original proposal, all five workbook tabs, the earlier literature and experiment notes, and the crop, adaptation and scoring implementations. The course asks for a novel solution or a significant extension and comparisons with a few relevant state-of-the-art methods. The original proposal separately aimed to improve at least three PolypGen centers while preserving source performance. The workbook’s G2 on training access, G3 on small masks, G6/G11 on efficiency, and G10 on evaluation comparability are directly relevant. PolypDINO, Focus U-Net, PolypMixNet and GMM-PA were starting points. HRDA, DPCL, RD-Net, RepMatters and the published RPG-SAM protocol are important additions or clarifications. [Workbook](../../colorectal_polyp_segmentation_literature_review.xlsx) · [Prior recall review](../19_recall/METHODS.md) · [Previous crop-extension review](../21_crop_extension/PROTOCOL.md)

## 1. Closest methods and what they establish

| Work | What the method already establishes | Distinction from our implementation |
| --- | --- | --- |
| **HRDA**, Hoyer et al., ECCV 2022 | A teacher stitches overlapping high-resolution detail crops and fuses them with lower-resolution context to produce target pseudo-labels. Learned scale attention and a moving-average teacher support the process. | This is the closest verified precursor to our pseudo-label geometry. Standard HRDA uses labeled source data during adaptation, trains context and detail pathways, and uses multi-resolution test-time fusion. We use fixed predictions from one source model, binary max/union fusion, and train and deploy a whole-frame student. The public checkpoints predict road-scene classes. [Paper, Figure 2 and §§4.3–4.4](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136900370.pdf) · [Official code](https://github.com/lhoyer/HRDA) |
| **DPCL**, Liang et al., ECCV 2026 | Uses probabilistically sampled patches and global/patch contrastive objectives to improve local structures in semi-supervised multi-organ segmentation. It makes complementary global and local training a direct medical precedent. | DPCL uses a labeled subset and class-aware patch sampling in multi-organ data. Our design uses a fixed covering grid, hard mask targets and unlabeled adaptation folds. The publisher exposes an abstract, so exact implementation-level equivalence beyond those verified details remains unresolved. [Primary paper record](https://link.springer.com/chapter/10.1007/978-3-032-37429-5_21) |
| **CoTwin**, Kumari et al., CVPR Workshop 2025 | Extra shifted crops generate pseudo-labels for the overlapping part of a fixed training patch in a two-network cross-supervision system. The additional crops are used for supervision. | This directly precedes training-time crop pseudo-label transfer in medical segmentation. It combines crops around a training patch and co-trains with labeled data. Our labels cover the entire frame, and a fixed teacher supervises a single decoder on unlabeled target frames. [Paper, Figure 2 and §3.2](https://openaccess.thecvf.com/content/CVPR2025W/WiCV/papers/Kumari_Leveraging_Fixed_and_Dynamic_Pseudo-Labels_in_Cross-Supervision_Framework_for_Semi-Supervised_CVPRW_2025_paper.pdf) |
| **RD-Net**, Li et al., CVPR 2025 | A depth branch and Mean Teacher provide complementary pseudo-labels for polyp segmentation. Depth-guided patches augment training, and inference uses RGB alone. | The closest polyp precedent for auxiliary views that disappear at inference. Its depth modality, mutual learning and semi-supervised label budget differ from our same-RGB source-free crop teacher. PolypMixNet is another labeled-subset precedent for pseudo-label consistency and lesion-aware augmentation. [RD-Net paper](https://openaccess.thecvf.com/content/CVPR2025/html/Li_Boost_the_Inference_with_Co-training_A_Depth-guided_Mutual_Learning_Framework_CVPR_2025_paper.html) · [RD-Net code](https://github.com/pingchuan/RD-Net) · [PolypMixNet](https://www.sciencedirect.com/science/article/pii/S0010482524000908) |
| **RPANet**, Wang and Chen, IPMI 2023 | Source-free polyp adaptation uses foreground-aware contrast across target-image region centroids and confidence-calibrated fusion of predictions from different optimization times. | Closest verified direct baseline in task and access. Region-to-pixel self-supervision and prediction complementarity already exist. Our views differ geometrically and the encoder stays frozen. RPANet’s original source was 5,175 private frames and its model was ResNet-101/DeepLab-v2, with 20 adaptation epochs. [Paper, §§2–3](https://arxiv.org/html/2308.06665v1) |
| **LGDA**, Ye et al., 2024 | Source-free fundus segmentation corrects pseudo-labels using local neighbor feature similarity and global class prototypes derived from easier target samples. | “Local” and “global” refer to the scope of denoising. The mechanism differs from image-space crop stitching. Its lesson is relevant for pseudo-label reliability. [Paper, §§3.3–3.4](https://arxiv.org/html/2308.14312v1) |
| **PolypDINO**, Ali et al., MIUA 2025 | DINOv2 with LoRA and an ablation on active boundary supervision. Trains on labeled Kvasir-SEG and evaluates domain generalization on six PolypGen centers. | Closest match for source and target datasets and a precedent for DINOv2 polyp segmentation. Our main crop arm keeps the encoder frozen and uses unlabeled target frames during adaptation. The advertised repository contains a README only on inspection. [Paper](https://link.springer.com/chapter/10.1007/978-3-031-98694-9_14) · [Author slides](https://mansoor-at.github.io/files/MIUA_paper_presentation.pdf) · [Repository](https://github.com/Mansoor-at/PolypDINO) |
| **Polyp-DiFoM**, Agnihotri et al., WACV 2026 | Distills foundation-model feature representations into compact segmentation networks, including SAM, DINOv2 and OneFormer in the three-teacher release. Its objectives align coarse semantic and fine structural representations. | Establishes efficient multilevel distillation for polyps. Our student mimics binary output masks from multiple views of the same model on unlabeled targets. The original recipe trains with 900 labeled Kvasir and 550 labeled ClinicDB images. The public notebook covers one U-Net++/three-teacher variant. A released ready-to-score checkpoint was unverified. [Paper, §§4–5](https://arxiv.org/html/2512.09307v1) · [Official notebook](https://github.com/shivanshu-agnihotri/PolypDiFoM) |
| **Tell2Adapt**, Shi et al., CVPR 2026 | Distills text-prompted BiomedParse labels on unlabeled targets into a lighter nnU-Net, with preprocessing and visual plausibility refinement. Evaluates Kvasir↔ClinicDB. | The closest published precedent for target-time teacher supervision with a cheap student in this exact cross-dataset direction. It brings in an external biomedical teacher. Its 80:20 slice-wise protocol differs from our grouped three-fold evaluation. [Paper, §§3–4](https://arxiv.org/html/2603.05012v1) · [Official code](https://github.com/derekshiii/Tell2Adapt) |

Multi-scale transfer itself has earlier precedent in high-resolution teacher to low-resolution student detection. Medical segmentation also has direct studies of compressing an ensemble into one model. Focus U-Net uses attention gates and a hybrid focal loss in supervised polyp segmentation. GLSNet fuses semantic and local spatial features inside a supervised polyp network. These works establish scale and small-lesion segmentation as prior problems. Recent SEC-Fuse uses pixelwise confidence and disagreement to combine zoomed-in and zoomed-out teachers in semi-supervised segmentation, and a polyp preprint studies agreement as an inference-time reliability signal. Agreement alone, including voting among more heads, offers a weak novelty claim. [Multi-Scale Aligned Distillation](https://openaccess.thecvf.com/content/CVPR2021/html/Qi_Multi-Scale_Aligned_Distillation_for_Low-Resolution_Detection_CVPR_2021_paper.html) · [Medical ensemble distillation](https://doi.org/10.1117/1.JMI.9.5.052407) · [Focus U-Net](https://pmc.ncbi.nlm.nih.gov/articles/PMC8505797/) · [GLSNet](https://www.sciencedirect.com/science/article/pii/S1746809423009618) · [SEC-Fuse](https://www.sciencedirect.com/science/article/abs/pii/S0893608026010051) · [Cross-model agreement preprint](https://arxiv.org/abs/2609.10495)

## 2. What we actually implemented

The Kvasir-trained DINOv2 ViT-S/14 and PatchDecoder score the whole 448 × 448 view and nine overlapping crops, each covering half the width and height of the original frame. The projected crop probabilities are combined by pixelwise maximum. The resulting binary mask keeps global foreground and adds crop foreground. For full-frame probability `p_G` and aligned crop probabilities `p_j`, the target and training objective are

```math
\widehat y(u)=
\mathbf{1}\!\left[\max\!\left(p_G(u),\max_{j:\,u\in C_j}p_j^{\mathrm{aligned}}(u)\right)\ge 0.5\right],
\qquad
\mathcal{L}=\mathrm{BCE}(p_\theta,\widehat y)+\mathcal{L}_{\mathrm{Dice}}(p_\theta,\widehat y).
```

The encoder is frozen. Fifty Adam updates fit the 535,233-parameter decoder on full-frame tokens from the unlabeled fitting folds. Resizing each half-width crop to 448 can give a small lesion roughly twice the size along each input axis. At inference, the student uses one full-frame 448 pass with about 22.59 million total parameters. The archived L4 batch-one profile for that graph was about 16.24 ms per image. Crops require nine extra encoder evaluations for each fitting frame when used with the whole-frame teacher. This compresses **view computation** into an existing architecture. The hard-mask arm is cross-view self-training, which can also be described as hard-target distillation. Its objective uses binary segmentation losses. [Crop implementation](../../scripts/global_local_views.py) · [Student implementation](../../scripts/global_local_training.py) · [Deployment profile](../18_final/cost_profiles.csv)

```mermaid
flowchart LR
    A[Unlabeled fitting frame] --> B[Whole-frame source prediction]
    A --> C[Nine source predictions on overlapping crops]
    C --> D[Project back and take pixelwise maximum]
    B --> E[Union of thresholded masks]
    D --> E
    E --> F[Adapt decoder using full-frame tokens]
    F --> G[One 448 pass per held-out frame]
```

Kvasir supplies the fixed 800/200 source split and the source-stage geometry selection. The target decoder fits use the source checkpoint and unlabeled target images. Target masks are used for scoring, the crop feasibility audit and retrospective method selection. Each held-out fold is scored by a decoder fit on the other two folds. ClinicDB has 28 merged groups derived from video sequence information. ColonDB and ETIS use similarity groups and PolypGen preserves exact duplicates. Complete patient linkage remains unverified. All four cohorts were examined during development, including the cohorts previously reserved for a different method. [Original crop protocol](../20_global_local/PROTOCOL.md) · [Grouping and metric definitions](../19_recall/METHODS.md)

## 3. Is the contribution enough?

**My judgment is yes, as an incremental course project, if the final report presents the matched results and credits the antecedents.** The combination of no source-image access during adaptation, no additional biomedical teacher, and one inference pass is a meaningful operating constraint. Each element independently has prior art. The setting is shared with RPANet, and the cheap-student objective is shared with RD-Net, Tell2Adapt and Polyp-DiFoM. The evidence supports a specific extension and analysis rather than an architectural breakthrough or a leaderboard claim.

In the original five-seed runs, positive-frame Dice increased from 68.06% to 69.46% on PolypGen, 56.77% to 65.03% on ETIS, 76.95% to 78.36% on ClinicDB and 62.62% to 67.11% on ColonDB. Against the stronger stable 672 repair plus Tversky baseline, ETIS had the clearest gain at **+6.72 percentage points** with a grouped 95% interval from +3.68 to +10.02. Small-mask Dice increased from 37.49% to 51.30% on ETIS and from 33.55% to 42.65% on ColonDB. The comparable ClinicDB subgroup contained 13 frames and fell slightly. The PolypGen center count met the proposal’s numerical aim, five improved out of six. The Kvasir retention margin was missed, with Dice down 0.92–1.49 points across adapted cohorts. [Five-seed results](../20_global_local/RESULTS.md) · [Retention extensions](../21_crop_extension/VERDICT.md)

## 4. Benchmark shortlist and evidence levels

1. **RPANet for an equal-access adaptation comparison.** Its public paper was available and no runnable author implementation or source checkpoint was verified. The local port uses staggered logit fusion and region contrast on the same Kvasir source checkpoint and grouped target folds. It substitutes a binary decoder, a finite region bank and 50 updates for the original architecture and schedule. Report it as an **RPANet-inspired partial port**, including the existing PolypGen and ETIS runs. The paper’s 80.0% ClinicDB and 63.2% ETIS are descriptive only because its labeled source and test protocol differ. [RPANet paper](https://arxiv.org/html/2308.06665v1) · [Local port](../../scripts/run_rpanet_port.py)
2. **RepMatters for a modern source-only DINO comparator.** Use the published MLMI 2026 paper *Representation Matters*, the successor to the withdrawn preprint *Unlocking Generalization in Polyp Segmentation with DINO Self-Attention “keys”*. The public frozen DINOv2 extractor and decoder are runnable. The local version uses the common Kvasir split, 224 input, stride 7, frozen last-block keys, 20 epochs without augmentation, and the source-validation checkpoint. The author protocol trains on PolypGen centers, includes augmentation, and uses 300 epochs. This is a **short-budget local retraining of author components**. It addresses whether source-only representation choice is competitive and supplies a different target-access condition. [Published paper](https://papers.miccai.org/miccai-2026-sat/MLMI_008.html) · [Official code](https://github.com/Trustworthy-AI-UU-NKI/RepMatters) · [Local runner](../../scripts/run_keyvitseg_source.py)
3. **RPG-SAM for a recent official one-shot reference.** The published system generates DINOv2 ViT-L/14 prototypes from a labeled support image, selects a geometric threshold and refines prompts with SAM2. Code, required pretrained models and both CVC datasets are available locally. The new run fixes one documented Kvasir training example as support for both CVC datasets. The paper evaluates one-shot support/query protocols on multiple datasets. This run is **official inference under our local support protocol**. Fitting a 448 decoder to those masks is a **separate local adaptation**. Its extra pretrained SAM2 and direct access to a source support label need to appear beside its scores. [MICCAI 2026 paper](https://papers.miccai.org/miccai-2026/0907-Paper2529.html) · [Official code and weights instructions](https://github.com/AlwaysHF/RPG-SAM)

Source-only, whole-frame self-training, agreement and stable 672 repair are the strongest controls for attributing an effect to the crop operation. AdaBN and offline Tent-style entropy minimization are useful standard adaptation controls. The existing controls and adaptations alone were too weak a basis for a modern state-of-the-art comparison. The additional runs give one matched-budget medical SFDA port, one recent source-only architecture comparator and one recent official inference comparison with extra support. A faithful modern equal-access medical SFDA implementation remains the biggest comparison gap. [AdaBN](https://arxiv.org/abs/1603.04779) · [Tent](https://arxiv.org/abs/2006.10726) · [Archived baseline results](../19_recall/related_local_baselines.csv)

**Why no full Tell2Adapt run or official PolypDINO result?** The confirmed Tell2Adapt path in this VM uses the public 3D inference script. The grayscale endoscopy smoke test produced six empty masks out of eight. The endoscopy preprocessing and checkpoint used for the paper were unverified. The existing RGB v1 port fixes the published prompt and swaps in our student without the full CAPR/nnU-Net/refinement pipeline. It reaches **71.09% on ETIS** over five seeds, versus **65.03%** for our hard crop student. Direct RGB teacher inference reached **84.50%** in a single cached evaluation. BiomedParse lists PolypGen in its supervised corpus and ETIS membership was unverified. The paper’s 89.1% Kvasir→ClinicDB belongs in a separate published-protocol comparison. PolypDINO has no runnable model in its linked repository. RepMatters is the practical source-only substitute. The next stronger equal-access comparator, if one more fit is justified, is a binary port of the publicly implemented ProtoContra-SFDA stages. It was originally evaluated in CT/MRI and has already been tested on polyps by Tell2Adapt’s authors. [Tell2Adapt local status](../15_tell2adapt/STATUS.md) · [BiomedParse corpus](https://huggingface.co/datasets/microsoft/BiomedParseData) · [Tell2Adapt results](https://arxiv.org/html/2603.05012v1) · [ProtoContra paper](https://arxiv.org/abs/2307.09769) · [ProtoContra code](https://github.com/CSCYQJ/MICCAI23-ProtoContra-SFDA)

## 5. Matched evaluations

### What the whole-frame teacher adds

The new sweep ran **405 decoder fits** across nine sites, three held-out folds and five seeds. The three arms differ only in the hard masks used for supervision. All three students see the same full-frame features and use the same loss and update budget. We rescored 2,724 unique target frames. Dice averages positive images, and the PolypGen mean weights each center equally. The rerun matched all 13,620 archive image/seed rows and reproduced mean union Dice within 0.032 percentage points in every site/seed cell. Individual images can differ slightly between runs. [Union rerun audit](union_archive_audit.csv) · [Per-cohort scores](students.csv) · [Per-center scores](students_by_center.csv)

| Positive-frame Dice | PolypGen | ETIS | CVC-ClinicDB | CVC-ColonDB |
| --- | ---: | ---: | ---: | ---: |
| Frozen 448 source-only | 68.06% | 56.77% | 76.95% | 62.62% |
| Whole-frame masks only | 68.66% | 58.29% | 77.11% | 65.31% |
| Stable 672 repair + Tversky | 68.83% | 58.31% | 77.59% | 66.28% |
| **Crop mosaic masks only** | **70.78%** | 64.39% | 78.22% | 65.11% |
| **Whole-frame + crop union** | 69.46% | **65.03%** | **78.36%** | **67.11%** |

**Crops drive the strongest observed improvement. The value of adding the whole-frame mask changes by cohort.** On PolypGen, crop-only supervision beat the union by **1.32 points** (grouped 95% interval **+0.78 to +1.86**, adjusted p = 0.0004). The clearest site-level reversal was C2, with **76.28%** crop-only versus **71.79%** union. C4 rose from **50.07%** to **54.03%** when the whole-frame mask was dropped. Only **29.18%** of the extra foreground pixels the union added to the crop mosaic on C2 were true foreground. The C2 student's per-frame precision fell from **76.79%** to **67.35%** under the union, while recall increased. In ColonDB, the union beat crop-only by **2.00 points** (95% interval **+0.83 to +3.27**, adjusted p = 0.0081). **74.26%** of the extra teacher foreground pixels on ColonDB were correct. ETIS and ClinicDB had small positive union estimates with intervals spanning zero. These are exploratory paired intervals, with Holm adjustment across eight overall-Dice contrasts of union versus each single-view arm on the four cohorts. [Paired results](paired.csv) · [Added-pixel audit](teacher_added_pixels.csv)

Relative to the previous stable 672 repair baseline, crop-only improved PolypGen Dice by **1.95 points**, with an exploratory 95% interval of **+1.33 to +2.59**. The corresponding ETIS estimate was **+6.07 points**. These contrasts are outside the eight-comparison family above. [Paired results](paired.csv)

| Small-polyp Dice, target mask <1% of its frame | Small frames | Whole-frame only | Crops only | Union |
| --- | ---: | ---: | ---: | ---: |
| PolypGen | 123 | 33.22% | **40.69%** | 37.33% |
| ETIS | 62 | 37.73% | **52.68%** | 51.30% |
| CVC-ClinicDB | 13 | **44.00%** | 43.38% | 39.93% |
| CVC-ColonDB | 45 | 35.59% | **47.38%** | 42.65% |

Crop-only improved small-polyp Dice compared with the union in every cohort. The ClinicDB subgroup is small, and whole-frame-only scores highest there. The union still helps on other endpoints. On ETIS it increased pixel recall from 67.67% to 71.93% at a precision cost. On PolypGen, crop-only improved both all-image Dice (68.23% versus 66.46%) and negative-frame specificity (62.39% versus 59.66%) over the union. Crop-only also lost 1.31–3.63 Kvasir points across cohorts, so the stronger PolypGen score does not solve source retention. Both crop arms retain the same deployment graph. [Size-stratified Dice, F2 and misses](students_by_size.csv) · [Teacher scores](teachers.csv)

### Published-method runs scored locally

| Five seeds, positive-frame Dice | CVC-ClinicDB | CVC-ColonDB |
| --- | ---: | ---: |
| Frozen 448 source-only | 76.95% | 62.62% |
| RPANet-inspired loss port | 75.02% | 61.52% |
| Whole-frame + crop union | **78.36%** | **67.11%** |

The union beat the RPANet port by 3.34 and 5.58 points on the two CVC cohorts. The port scored below the unadapted source model under this budget, which limits the comparison. It tests which strategy works on this backbone and schedule. The same port previously reached 64.12% on PolypGen and 46.11% on ETIS at seed 42. [Per-cohort comparisons](students.csv) · [Paired results](paired.csv) · [Archived baseline results](../19_recall/related_local_baselines.csv)

| Seed 42, positive-frame Dice | PolypGen | ETIS | CVC-ClinicDB | CVC-ColonDB |
| --- | ---: | ---: | ---: | ---: |
| Frozen 448 source-only | 67.84% | 56.54% | 76.35% | 62.66% |
| RepMatters KeyViTSeg, frozen DINOv2 and Kvasir-only training | 62.04% | 46.57% | 73.54% | 58.32% |
| RPG-SAM official inference, fixed support | — | — | 51.00% | 30.90% |
| 448 decoder trained on RPG-SAM masks | — | — | 51.20% | 22.76% |
| Crop mosaic masks only | **70.90%** | 62.94% | 77.99% | 65.10% |
| Whole-frame + crop union | 70.27% | **64.54%** | **78.03%** | **67.63%** |

The short RepMatters run is an architecture control and uses fewer training epochs than the published recipe. RPG-SAM measures a specified support choice under a different label and pretrained-model budget. It scored all **992 CVC frames**. On ColonDB its teacher had **25.97% precision** and **76.97% recall**, and the distilled student amplified the tendency to mark too much foreground. Archived RPG-SAM pilots covered C4 and C5 only on PolypGen and also covered ETIS. RPG-SAM's published one-shot Dice on ClinicDB and ColonDB was 77.76% and 68.77%, respectively. The gap from local one-shot scores calls for support and protocol investigation before making claims about the method's broader accuracy. [Local student scores](students.csv) · [Local teacher scores](teachers.csv) · [Published one-shot protocol](https://arxiv.org/html/2603.07436#S3)

## 6. What would strengthen the final project

1. **Keep both fixed crop arms in the final report.** For the original cross-center PolypGen objective, prioritize the crop-only result. For ETIS and the overall ColonDB comparison, show the union and the gains from cropping. Present one pipeline with a controlled fusion ablation and use precision and negative-frame specificity to explain the trade-off. Preserve the Kvasir retention result, the failed verifier, and the distinction between teacher and student performance. [Reliability ablations](../20_global_local/RESULTS.md) · [Source retention study](../21_crop_extension/VERDICT.md)
2. **Confirm one frozen claim on a fresh grouped cohort.** Lock crop-only as the primary crop arm for a cross-center replication and keep union, whole-frame adaptation and stable 672 repair as fixed comparisons. Predefine Dice as the primary outcome, small-mask F2 and zero overlap as secondary, and the 0.50-point source-retention check. Screen for frame overlap and select patient or video groups before looking at target labels. SUN-SEG requires access authorization. PolypDB is an alternative if case overlap and grouping can be verified. The existing all-positive cohorts cannot measure false-positive rates on truly empty frames. [SUN-SEG access](https://github.com/GewelsJI/VPS#3-vps-dataset) · [PolypDB](https://github.com/DebeshJha/PolypDB)
3. **If one further methodological experiment fits, test selective use of whole-frame foreground.** Start from the crop mosaic. For pixels added by the whole-frame mask, keep connected regions only when there is corroborating subthreshold crop evidence away from tile edges, or test that evidence as a fixed soft weight. The earlier verifier filtered the opposite branch, the crop-only additions. Use the current union and crop-only arms as endpoints, set one rule on Kvasir, and measure whether precision improves on C2-like cases while preserving small-polyp recall on ETIS. This tests a concrete failure mode of the union. Source calibration has few small positives, so the rule needs a locked evaluation before use.
4. **A second feasible extension is an adaptation-time crop budget.** Compare the nine-tile teacher with the cached four-tile grid. At a fixed mean budget, spend extra views where the coarse crop predictions disagree with the whole frame. Compare with allocating the same number of views independently of the scores. Keep full coverage in the first stage so confident whole-frame misses can still be recovered. Measure Dice, small-mask misses, false positives, and actual encoder passes. Adaptive patch selection already has precedents, so the evidence would be the measured accuracy–cost trade-off.

**Suggested contribution statement.** We adapt a single-pass polyp segmenter to unlabeled target domains using masks from overlapping crops scored by a frozen Kvasir-trained teacher. With the model and adaptation budget held fixed, we find that crop supervision improves small-polyp segmentation on several cohorts and that combining crop and whole-frame masks trades precision for recall. Crop-only supervision gave the highest PolypGen Dice, and the union gave the highest ETIS and ColonDB Dice in the matched crop comparisons. We quantify the remaining loss in source performance.

## Reproduce the local evaluations

Run from the repository root with the split manifests, source checkpoints, feature caches, and a Python environment with the required model dependencies. These are the same commands as the four-GPU runs with sites consolidated. Set `CUDA_VISIBLE_DEVICES` per worker to split cohorts across GPUs. Training logs and completion manifests are stored alongside the per-image results. [Setup for the crop controls](../../README.md#5-run-the-full-still-image-ablation)

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

python -B -m scripts.run_novelty_benchmarks crop-controls \
  --sites C1 C2 C3 C4 C5 C6 ETIS CVC-ClinicDB CVC-ColonDB --seeds 42 43 44 45 46
python -B -m scripts.run_novelty_benchmarks rpanet-port \
  --sites CVC-ClinicDB CVC-ColonDB --seeds 42 43 44 45 46

python -B -m scripts.run_keyvitseg_source --seed 42 --epochs 20

rpg_paths="$PWD/data/rpg_sam/upstream:$PWD/data/rpg_sam/sam2:$PWD/data/rpg_sam/site_packages"
dino_code="$HOME/.cache/torch/hub/facebookresearch_dinov2_main"
for site in CVC-ClinicDB CVC-ColonDB; do
  PYTHONPATH="$rpg_paths:$dino_code" python -B \
    -m scripts.run_novelty_benchmarks rpg-sam --sites "$site"
done

python -B -m scripts.summarize_novelty_benchmarks
python -B -m pytest tests -q -p no:cacheprovider
```

RepMatters used revision `560494d00f029c8873b1c6dd6a4b7e9a3a31409e` in `data/rep_matters` with the original decoder and Dice loss, the release's AdamW optimizer, and cached keys from the frozen encoder in place of the original augmentation and trainer loop. RPG-SAM used revision `f88180c0cd6e9262cf5390acab55f017a1a0ac4b`, SAM2 revision `2b90b9f5ceec907a1c18123530e92e794ad901a4`, the authors’ default configuration, and the fixed Kvasir training support `cju0qkwl35piu0993l0dewei2`. The CVC comparisons use the full local case lists. [Benchmark runner](../../scripts/run_novelty_benchmarks.py) · [Summary code](../../scripts/summarize_novelty_benchmarks.py) · [Run logs](logs/)
