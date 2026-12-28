# Beef freshness classification: code and results (draft)

Code for the study of structured pruning, knowledge distillation, quantization
and phone benchmarking of MobileNetV4-Conv-Small-050. Notebook outputs are removed.

| File in notebooks/ | Purpose |
|---|---|
| 00_labelling | Class boundaries from assay workbooks (workbooks not included) |
| 01_data_prep | Labels and data splits |
| 02_train_baseline | Baseline training |
| 03_export_for_colab | Packs the inputs for pruning |
| 04_prune_ft_kd | Iterative pruning with fine-tuning and distillation recovery |
| 05_analysis | Fine-tuning and distillation analysis |
| 06_ptq_audit | Post-training quantization and precision audit |
| 07_latency_benchmark | Android kernel benchmark |
| 08_paper_figures | Paper figures |
| 09_paired_uncertainty | Specimen-level uncertainty |
| 10_bg_robustness_base | Background test, baselines |
| 11_bg_robustness_compressed | Background and capture-condition tests, compressed models |

android/ holds the application-level timing app (LiteRT 1.4.2). Open the android/ folder in Android Studio. The model files and test images that the app reads are not included.

data_prep_out/ holds the labels and split lists. Image paths are file names only. Combined splits are built in the notebooks.

results/ holds two CSV files (per-run quantization precision and size, phone delegation counts) and these archives:

| Archive | Contents |
|---|---|
| data_prep.zip | Deduplication report and excluded images |
| baseline.zip | Baseline metrics and predictions |
| pruning_logs.zip | Per-round logs, four thresholds, 40 runs, both arms |
| ft_round_predictions.zip | Fine-tuning test predictions for every round at 0.20 |
| sensitivity.zip | Sensitivity analysis summaries |
| analysis.zip | Round selection, paired and specimen-level results |
| quantization.zip | Quantization audit and stored paired predictions |
| background_test.zip | Background and capture-condition test |
| phone_benchmark.zip | Kernel and application timing logs, five devices |

Device serial numbers and local folder paths were removed.

## Pruning runs
04_prune_ft_kd covers all runs. Set two values in its Colab setup cell.

- SAFE_DROP: 0.05, 0.10, 0.20 or 0.30.
- BASELINE_RUN_ID, one of 40:
  - primary_t{t}_v{v}: t = 0 to 5 (held-out specimen), v = 0 to 5 except t (30 runs)
  - secondary_cv0 to secondary_cv4 (5 runs)
  - combined_cv0 to combined_cv4 (5 runs)

Both recovery arms (ft, kd) run in the same notebook.
environment_pruning.txt lists the versions logged by the pruning runs.

## Not yet included
Sensitivity analysis notebook (optional: 04 rescans without it), versions for the other stages.

## Data
Images and assay records are not included. Requests go to the corresponding author.
