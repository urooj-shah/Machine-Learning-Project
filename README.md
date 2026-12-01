# Cross-center polyp segmentation

We adapt a Kvasir-trained polyp segmenter to unlabeled target images. A fixed DINOv2 model predicts nine overlapping crops to generate training masks. Only the whole-image decoder is updated during adaptation. Each new image is segmented in one pass.

## 1. Open the repository

Clone the repository into your own working directory.

```bash
git clone --branch main https://github.com/urooj-shah/Machine-Learning-Project.git
cd Machine-Learning-Project
```

If you already have a clone, open it on `main` and run `git pull --ff-only origin main`. Run the remaining commands from the repository root and keep using the same Bash session.

The [saved results](#saved-results) are available right after cloning. To rerun the experiments, use a Linux machine you can access with a CUDA GPU and get a separate copy of the prepared inputs. These include the datasets, cached DINOv2 features, trained source decoders, and teacher predictions. The reruns start from those files.

## 2. Set up Python on your GPU machine

Use Bash with Python 3.10, `venv`, `rsync`, and a GPU driver compatible with CUDA 12.8. Create the environment from the repository root and install the dependencies.

```bash
python_bin="$PWD/.venv/bin/python"
python3.10 -m venv .venv &&
"$python_bin" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.9.1 torchvision==0.24.1 &&
"$python_bin" -m pip install -r requirements.txt \
  numpy==1.26.4 scipy==1.11.4 scikit-learn==1.6.1 pandas==2.3.3 \
  Pillow==12.0.0 PyYAML==6.0.2 matplotlib==3.7.3 tqdm==4.67.3 \
  opencv-python-headless==4.11.0.86 seaborn==0.12.2 pytest==9.1.1
```

## 3. Check the GPU and point to your input copy

The first command should print the `rsync` executable path. The Python check should print a PyTorch version and GPU name. Change `CUDA_VISIBLE_DEVICES` if you need to select a different GPU.

```bash
command -v rsync
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$python_bin" -B -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
```

Get the prepared input files for the run you want and keep their directory structure. Start with the 1.5 GB ETIS set. Run the line below and enter the absolute path to the top-level input folder on your GPU machine. For ETIS, this is the folder containing `data/`, `features/`, and `checkpoints/`.

```bash
read -r -p 'Path to your prepared inputs folder: ' prepared
```

Paste the entire block below once per Bash session. It defines `copy_run_inputs`, which copies and checks the files for the run you choose. If you already placed the input files in your clone, enter the clone's path so this function checks them in place. Keep the fold assignments and settings from Git.

```bash
copy_run_inputs() (
  if [ "${prepared:?Set prepared to the experiment input workspace}" != "$PWD" ]; then
    paths="$(mktemp)" || exit 1
    trap 'rm -f "$paths"' EXIT
    "$python_bin" -B -m scripts.reproduction_inputs "$1" > "$paths" || exit 1
    rsync -a --recursive --files-from="$paths" "${prepared%/}/" ./ || exit 1
  fi
  "$python_bin" -B -m scripts.reproduction_inputs "$1" --check
)
```

## 4. Run the ETIS check

Start here before launching all five seeds. This refits and evaluates all three pseudo-label variants across the three held-out ETIS folds, using seed 42. It needs one GPU and about 1.5 GB of prepared inputs. The output goes to `outputs/reproduction/etis/`. Repeating the command reuses completed results. Use a new `--out-dir` for a fresh rerun.

```bash
copy_run_inputs etis &&
"$python_bin" -B -m scripts.run_novelty_benchmarks crop-controls \
  --sites ETIS --seeds 42 --out-dir outputs/reproduction/etis &&
cat outputs/reproduction/etis/crop-controls/ETIS/seed42/summary.csv
```

After all three folds finish, check the `dice` column in the displayed CSV. Multiply its values by 100 to get percentages. The reference scores for this seed are 57.82% for whole-frame masks, 62.94% for crop-only masks, and 64.54% for the union. The last decimal can vary across runs. The same folder contains `per_image.csv`, `by_size.csv`, and `cost.csv`. Use step 5 for the five-seed averages in the report.

If the input check fails, check that your input folder contains the first reported path and is readable. If `copy_run_inputs` is missing, paste its definition from step 3 into the current terminal. If the GPU check fails, confirm you have selected an available CUDA GPU.

## 5. Run the full still-image ablation

This fits three decoder variants for each of three folds across nine sites and five seeds, for 405 fits. The inputs take about 33 GB. The sweep runs sequentially with these commands. To use multiple GPUs, assign disjoint sites to separate processes and summarize after they all finish.

```bash
copy_run_inputs still &&
"$python_bin" -B -m scripts.run_novelty_benchmarks crop-controls \
  --sites C1 C2 C3 C4 C5 C6 ETIS CVC-ClinicDB CVC-ColonDB \
  --seeds 42 43 44 45 46 --out-dir outputs/reproduction/still &&
"$python_bin" -B -m scripts.summarize_novelty_benchmarks \
  --out-dir outputs/reproduction/still
```

Use `students.csv` for the overall results, `students_by_center.csv` for the PolypGen centers, `students_by_size.csv` for small polyps, and `paired.csv` for the matched differences and intervals. The frozen source and stable-repair reference rows come from the transferred per-image archives. The crop controls are refit. Exploratory KeyViTSeg, RPANet and RPG-SAM rows remain available in the original reports.

## Optional. Reproduce the sequence-frame validation

This uses the fixed sequence-grouped folds and cached encoder features. The inputs take about 17 GB. Allow additional space for new prediction arrays. Use the shipped manifest to preserve the exact validation cohort.

```bash
copy_run_inputs sequence &&
"$python_bin" -B -m scripts.run_final_crop_validation fit \
  --seeds 42 43 44 45 46 --out-dir outputs/reproduction/sequence &&
"$python_bin" -B -m scripts.run_final_crop_validation score \
  --seeds 42 43 44 45 46 --out-dir outputs/reproduction/sequence &&
"$python_bin" -B -m scripts.summarize_final_crop \
  --out-dir outputs/reproduction/sequence
```

See `outputs/reproduction/sequence/summary.csv` for the positive-frame and empty-frame metrics and `paired.csv` for the sequence-grouped intervals. This checks segmentation on sequence frames treated as still images.

## Optional. Re-evaluate the published checkpoints

Use a copy of the published-checkpoint inputs, including the released weights and model source modules. The benchmark verifies each checkpoint hash. LiteMamba skips ClinicDB because that release used labeled ClinicDB frames during development. PolypDINO values in the comparison are from its paper. See the [published-model comparison](outputs/24_published_baselines/RESULTS.md) for training-data access and cohort details.

```bash
copy_run_inputs published &&
"$python_bin" -m pip install timm==0.9.16 &&
"$python_bin" -B -m scripts.run_published_polyp_baselines \
  --model endoked --out-dir outputs/reproduction/published
```

LiteMamba also needs Mamba and causal convolution CUDA extensions. The wheels below match the Python 3.10 and PyTorch 2.9 CUDA setup in step 2 and require x86-64 Linux with glibc 2.32 or newer. [Mamba release](https://github.com/state-spaces/mamba/releases/tag/v2.3.2.post1) · [Causal convolution release](https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.6.2.post1)

```bash
copy_run_inputs published &&
"$python_bin" -m pip install einops==0.8.1 transformers==4.40.0 &&
"$python_bin" -m pip install --no-deps \
  'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.2.post1/causal_conv1d-1.6.2.post1%2Bcu12torch2.9cxx11abiTRUE-cp310-cp310-linux_x86_64.whl' \
  'https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1%2Bcu12torch2.9cxx11abiTRUE-cp310-cp310-linux_x86_64.whl' &&
"$python_bin" -B -m scripts.run_published_polyp_baselines \
  --model litemamba --out-dir outputs/reproduction/published
```

The local metrics go to `outputs/reproduction/published/<model>/summary.csv` and `by_size.csv`. These commands score the released checkpoints. The archived timing measurements describe the hardware and benchmark conditions in the results report.

## Saved results

- [Study guide](outputs/23_final_crop/STUDY_GUIDE.md) explains the model, experiment design, and findings.
- [Final methodology](outputs/23_final_crop/FINAL_METHODOLOGY.md) describes the architecture, training, and evaluation protocol.
- [Ablation report](outputs/22_novelty_benchmarks/REPORT.md#what-the-whole-frame-teacher-adds) explains the trade-off between whole-frame, crop-only, and union pseudo-masks.
- [Report tables in LaTeX](outputs/23_final_crop/experiments.tex) contain the ablation and validation numbers.
- [Sequence validation](outputs/23_final_crop/summary.csv) and [published-model comparisons](outputs/24_published_baselines/RESULTS.md) give the additional results.

Use these row names when building the ablation table.

| Experiment row | CSV variant |
| --- | --- |
| Frozen source model | `source_448` |
| Whole-frame pseudo-masks | `whole_frame_only` |
| Crop pseudo-masks | `local_crops_only` |
| Crop and whole-frame masks combined | `whole_frame_crop_union` |

The source-only scores are in the [overall](outputs/19_recall/archived_summary.csv) and [small-polyp](outputs/19_recall/archived_by_size.csv) archives. The three adapted rows are in the [overall](outputs/22_novelty_benchmarks/students.csv), [per-center](outputs/22_novelty_benchmarks/students_by_center.csv), and [per-size](outputs/22_novelty_benchmarks/students_by_size.csv) tables. Use the [paired comparisons](outputs/22_novelty_benchmarks/paired.csv) for changes and confidence intervals. All three adapted rows use the same source checkpoint, folds, five seeds, and 50 decoder updates. Report positive-frame Dice and small-polyp Dice and use recall and empty-frame specificity to explain the trade-off.

## Run the repository tests

In a fresh clone, run the tests that use synthetic inputs and the shipped split.

```bash
"$python_bin" -B -m pytest tests/ -q -p no:cacheprovider \
  -k '(not TestQuantizationCeiling and not TestPairingCounts) or test_kvasir_split_covers_all'
```

The full suite also includes legacy pairing and quantization tests. Run it from your clone if you have the original 224-pixel caches and raw masks available there.

```bash
"$python_bin" -B -m pytest tests/ -q -p no:cacheprovider
```
