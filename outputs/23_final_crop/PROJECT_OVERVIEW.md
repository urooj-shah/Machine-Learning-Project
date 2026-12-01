# Cross-center polyp segmentation with crop-based self-training

**What changed.** The project segments polyps in still colonoscopy images. We started by weighting training labels according to whether two decoders agreed. The final method instead uses nine zoomed-in views to make a better training mask for the full-image model.

**What we found.** Compared with the frozen Kvasir model, the crop-only method improved positive-frame Dice on all four still-image development datasets. The biggest change was on ETIS, from **56.77% to 64.39%**. The model still takes one full image and returns one mask in a single pass.

## Why we changed the approach

The original two-decoder agreement method moved PolypGen Dice from **68.06% to 68.83%**. Agreement helped identify some reliable pixels. When both decoders missed the same lesion, the system gave their shared background label high weight. A small polyp takes up very little space after resizing the full image. The new idea was to give the teacher more detail by zooming in before creating the training masks. The literature review helped focus the project on small polyps, cross-center transfer, and the cost of adapting and running the model.

## How the final model works

```text
Training at a new center
  9 zoomed-in crops → fixed teacher → stitch predictions → training mask
  Original full image → frozen DINOv2 → student decoder → compare with mask

Predicting a new image after adaptation
  Original full image → frozen DINOv2 → adapted decoder → polyp mask
```

1. **Start with Kvasir.** DINOv2 ViT-S/14 is a pretrained image encoder. It turns the image into a grid of features. We train a small convolutional decoder on **800 labeled Kvasir images** to turn those features into a mask and use another **200** to select the source checkpoint. The encoder stays frozen.
2. **Make a training mask from crops.** On each unlabeled target image, cut a 3 × 3 grid of overlapping crops. Each spans half the width and height of the original image. Resize each crop to **448 × 448**, then pass it through the same fixed Kvasir encoder and decoder. A lesion 10 pixels wide in the resized full image can appear roughly 20 pixels wide in a resized crop that contains it.
3. **Stitch the nine predictions.** Put each crop's predicted probabilities back into their positions on a common **256 × 256** output canvas. Keep the highest probability at each covered pixel and mark it as polyp if it is at least **0.50**. This makes a single binary **pseudo-label**, meaning a training mask made from the model's guesses. Only the predictions get stitched.
4. **Adapt the student on full images.** Copy the Kvasir decoder weights into a second decoder. The student sees features from the original full image and tries to match the stitched mask. It gets **50 Adam updates** with a batch size of up to 16 and learning rate 0.001. The teacher and encoder stay fixed. **Binary cross-entropy (BCE)** penalizes incorrect pixel probabilities, and **Dice loss** rewards overlap across the mask.
5. **Run one pass per new image.** Resize a new full image to 448 × 448. The encoder produces a 32 × 32 grid of 384-value features. The adapted decoder upsamples to a 256 × 256 prediction. We resize its probabilities to the original image size and apply the 0.50 cutoff. The crop work happens ahead of deployment, during target adaptation.

**Teacher and student are roles.** The teacher is the original Kvasir model used on zoomed-in views. The student starts from the same decoder weights and learns from the full image. The nine large image crops are separate from the much smaller 14 × 14 patches DINOv2 creates internally. The adaptation batches contain unlabeled target images and their predicted masks. Reference masks are used for evaluation.

## Results on still images

**Dice** measures mask overlap on images containing polyps in the tables below. **Recall** measures how much of the true polyp area was found. **F2** gives recall more weight than precision. A **complete miss** means a predicted mask has zero overlap with the true polyp.

| Dataset | Frozen source Dice | Crop-only Dice | Change |
| --- | ---: | ---: | ---: |
| PolypGen | 68.06% | 70.78% | +2.72 points |
| ETIS | 56.77% | 64.39% | +7.62 points |
| CVC-ClinicDB | 76.95% | 78.22% | +1.27 points |
| CVC-ColonDB | 62.62% | 65.11% | +2.48 points |

The changes use unrounded scores. All six PolypGen centers improved in their Dice point estimates. Overall recall and F2 also increased in all four datasets. These are development results. The paired interval for overall ClinicDB Dice includes zero, so describe it as a higher observed score.

For the small-polyp analysis, **small** means the reference mask covers **less than 1% of the image area**.

| Dataset | Small-polyp images | Dice, source → crop-only | Recall, source → crop-only | Complete misses, source → crop-only |
| --- | ---: | ---: | ---: | ---: |
| PolypGen | 123 | 33.04% → 40.69% | 48.79% → 56.29% | 33.91% → 23.86% |
| ETIS | 62 | 34.52% → 52.68% | 38.49% → 62.72% | 49.35% → 19.35% |
| CVC-ClinicDB | 13 | 44.31% → 43.38% | 57.58% → 64.77% | 38.46% → 23.08% |
| CVC-ColonDB | 45 | 27.22% → 47.38% | 28.65% → 54.21% | 44.89% → 16.89% |

Small-polyp recall rose and complete misses fell on all four datasets. Dice improved in three. On the 13 small ClinicDB images, the model found more of the true foreground with slightly lower overlap overall. A mask can cover more of a polyp and also include too much background.

## Published comparisons and computing cost

We evaluated the authors' **EndoKED** and **LiteMamba-Seg** checkpoints on our test images. Both scored higher than our method on positive-frame Dice where evaluated. Their training data and supervision differ. We left LiteMamba out of the ClinicDB row because it used ClinicDB labels during development. **PolypDINO** is a paper-reported reference with a different protocol. Its six PolypGen center scores average **79.74%**, or **81.73%** with active boundary loss. It reports **304.20M parameters** versus our **22.59M**, or about **93% fewer parameters in ours**. [EndoKED paper](https://doi.org/10.1038/s41551-025-01500-x) · [LiteMamba-Seg paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13652270/) · [PolypDINO paper](https://www.researchgate.net/publication/393707743_PolypDINO_Adapting_DINOv2_for_Domain_Generalized_Polyp_Segmentation)

| Positive-frame Dice on our test images | PolypGen | ETIS | CVC-ClinicDB | CVC-ColonDB |
| --- | ---: | ---: | ---: | ---: |
| Our crop-only model | 70.78% | 64.39% | 78.22% | 65.11% |
| EndoKED | 78.55% | 81.85% | 86.81% | 80.64% |
| LiteMamba-Seg | 78.75% | 76.57% | Excluded | 78.44% |

| Batch size one on the same NVIDIA L4 | Median latency | Peak GPU memory allocated |
| --- | ---: | ---: |
| Our crop-only model | 28.4 ms | 75 MiB |
| EndoKED | 28.7 ms | 160 MiB |
| LiteMamba-Seg | 20.6 ms | 188 MiB |

Our pipeline used about **53–60% less GPU memory** than the two locally benchmarked models under their usual inference settings. LiteMamba was faster. We update **535,233 parameters**, or **2.37%** of the deployed model, when adapting. Crop generation adds work ahead of deployment. These measurements support a compact model and low measured memory use.

## How to describe the contribution

> We test a lightweight crop-based self-training method for source-free cross-center polyp segmentation in still images. A fixed source model builds training masks from zoomed-in views of unlabeled target images. We update only the decoder and preserve single-pass inference. Compared with the frozen source model, the adapted model had higher still-image Dice across all four development datasets and higher small-polyp recall on each dataset.

PolypMixNet is a useful reference for teacher-generated pseudo-labels. HRDA already used overlapping crops to provide pseudo-labels for a single-scale student. Our contribution is the specific adaptation setup for cross-center polyp images and the evaluation of small-polyp performance under a fixed decoder budget. [PolypMixNet](https://pubmed.ncbi.nlm.nih.gov/38325216/) · [HRDA, Appendix F](https://arxiv.org/html/2204.13132)

Kvasir validation Dice fell after adaptation, by 1.31–3.63 percentage points across the four development datasets. The separate robustness check on individual frames sampled from PolypGen sequences showed essentially flat positive-frame Dice and more false positives on empty frames. The main results describe performance on the four still-image development cohorts.
