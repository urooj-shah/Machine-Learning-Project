# Cross-center polyp segmentation

We adapt a Kvasir-trained polyp segmenter to unlabeled target images. A fixed DINOv2 model predicts nine overlapping crops to generate training masks. Only the whole-image decoder is updated during adaptation. Each new image is segmented in one pass.

## Get the code

```bash
git clone https://github.com/urooj-shah/Machine-Learning-Project.git
cd Machine-Learning-Project
```

If the team shares a branch, make sure you are on that branch before running the steps below. The Git checkout contains the implementation, fold assignments, and report tables. The GPU runs also need the prepared datasets, DINOv2 features, source decoders, and pseudo-label caches. Arrange access to the existing project workspace or an approved team copy of those inputs. The transfer commands below select the files each workflow needs.

- [Project overview](outputs/23_final_crop/PROJECT_OVERVIEW.md) explains the approach and gives the main results.
- [Study guide](outputs/23_final_crop/STUDY_GUIDE.md) explains the method, evidence and limitations.
- [Final methodology](outputs/23_final_crop/FINAL_METHODOLOGY.md) explains the four ablation rows.
- [Ablation results](outputs/22_novelty_benchmarks/REPORT.md#what-the-whole-frame-teacher-adds) compare whole-frame, crop-only and union pseudo-masks.
- [Published-model comparisons](outputs/24_published_baselines/RESULTS.md) give the external checkpoint results and PolypDINO's paper results.
- [Report tables in LaTeX](outputs/23_final_crop/experiments.tex) include the ablation and validation numbers.

## Assemble the ablation table

The main training runs are complete. Start with [overall Dice, recall and F2](outputs/22_novelty_benchmarks/students.csv), [per-center scores](outputs/22_novelty_benchmarks/students_by_center.csv), [small-polyp scores](outputs/22_novelty_benchmarks/students_by_size.csv) and [paired comparisons](outputs/22_novelty_benchmarks/paired.csv). The [source-only reference](outputs/19_recall/archived_summary.csv) and its [small-polyp results](outputs/19_recall/archived_by_size.csv) are archived separately.

| Experiment row | CSV variant |
| --- | --- |
| Frozen source model | `source_448` |
| Whole-frame pseudo-masks | `whole_frame_only` |
| Crop pseudo-masks | `local_crops_only` |
| Crop and whole-frame masks combined | `whole_frame_crop_union` |

Hold the source checkpoint, folds, five seeds and 50 decoder updates fixed when comparing the three adapted rows. Show positive-frame Dice and small-polyp Dice. Use recall and empty-frame specificity to explain the trade-off. The separate sequence-frame check is documented in the [validation summary](outputs/23_final_crop/summary.csv).

## Set up reproduction

Run the commands from the repository root in Bash. On the project VM, point `prepared` at the existing checkout that contains the experiment inputs. Use a fresh clone as the working copy and leave the original results in the prepared checkout. The VM environment shown below has Python 3.10, PyTorch 2.9.1 with CUDA 12.8, and torchvision 0.24.1.

```bash
prepared=/home/usr_60300832_udst_edu_qa/mlproj/Machine-Learning-Project
python_bin="$prepared/data/tell2adapt/.venv/bin/python"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$python_bin" -B -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
```

On a separate CUDA 12.8-compatible machine, use the following setup in your clone. Set `prepared` to the approved local copy or the SSH source for `rsync`, such as `username@vm:/path/to/prepared/checkout`. You need read access to that source.

```bash
python3.10 -m venv .venv
python_bin="$PWD/.venv/bin/python"
"$python_bin" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.9.1 torchvision==0.24.1
"$python_bin" -m pip install -r requirements.txt \
  numpy==1.26.4 scipy==1.11.4 scikit-learn==1.6.1 pandas==2.3.3 \
  Pillow==12.0.0 PyYAML==6.0.2 matplotlib==3.7.3 tqdm==4.67.3 \
  opencv-python-headless==4.11.0.86 seaborn==0.12.2 pytest==9.1.1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$python_bin" -B -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
```

Define this helper once per shell. If you work directly in the prepared checkout, set `prepared="$PWD"` and it will only check the files. Keep the archived fold and settings files from Git. The decoder loader automatically uses the copied source checkpoints.

```bash
copy_run_inputs() (
  set -e
  if [ "${prepared:?Set prepared to the experiment input workspace}" != "$PWD" ]; then
    paths="$(mktemp)"
    trap 'rm -f "$paths"' EXIT
    "$python_bin" -B -m scripts.reproduction_inputs "$1" > "$paths"
    rsync -a --recursive --files-from="$paths" "${prepared%/}/" ./
  fi
  "$python_bin" -B -m scripts.reproduction_inputs "$1" --check
)
```

## Start with ETIS, seed 42

This reruns adaptation and evaluation for all three pseudo-label variants across the three held-out folds. It uses about 1.5 GB of prepared inputs, including the source checkpoint and frozen teacher maps. One CUDA GPU is enough. The experiment runners below write under the ignored `outputs/reproduction/` directory. They resume completed work, so choose a new destination for a fresh rerun.

```bash
copy_run_inputs etis &&
"$python_bin" -B -m scripts.run_novelty_benchmarks crop-controls \
  --sites ETIS --seeds 42 --out-dir outputs/reproduction/etis &&
cat outputs/reproduction/etis/crop-controls/ETIS/seed42/summary.csv
```

The archived seed-42 Dice scores are 57.82% for whole-frame masks, 62.94% for crop-only masks, and 64.54% for the union. These are one-seed references. Use the full sweep for the report's averages. The same run folder contains `per_image.csv`, `by_size.csv`, and `cost.csv`.

## Reproduce the still-image ablation tables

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

## Reproduce the separate sequence-frame validation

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

## Re-evaluate the published checkpoints

Run these on the existing project VM with the environment set up above. The input transfer includes the released weights, required source modules, and the VM-specific LiteMamba runtime. The benchmark verifies each checkpoint hash. LiteMamba skips ClinicDB because that release used labeled ClinicDB frames during development. PolypDINO values in the comparison are from its paper. See the [published-model comparison](outputs/24_published_baselines/RESULTS.md) for the different training-data access and cohorts.

```bash
copy_run_inputs published &&
"$python_bin" -B -m scripts.run_published_polyp_baselines \
  --model endoked --out-dir outputs/reproduction/published

baseline_dir="$PWD/data/published_baselines"
library_dir="$baseline_dir/libc_runtime/lib/x86_64-linux-gnu"
PYTHONPATH="$baseline_dir/cuda_site:$prepared/data/tell2adapt/.venv/lib/python3.10/site-packages" \
  "$library_dir/ld-linux-x86-64.so.2" --library-path "$library_dir:/opt/conda/lib" \
  /opt/conda/bin/python -B -m scripts.run_published_polyp_baselines \
  --model litemamba --out-dir outputs/reproduction/published
```

The local metrics go to `outputs/reproduction/published/<model>/summary.csv` and `by_size.csv`. These commands score the released checkpoints. The archived timing measurements describe the hardware and benchmark conditions in the results report.

## Run the repository tests

In a clone, run the tests that use synthetic inputs and the shipped split. The legacy pairing and quantization tests also require the original 224-pixel caches and raw masks. Run the full suite in the prepared VM checkout after it has the same code.

```bash
"$python_bin" -B -m pytest tests/ -q -p no:cacheprovider \
  -k '(not TestQuantizationCeiling and not TestPairingCounts) or test_kvasir_split_covers_all'
```
