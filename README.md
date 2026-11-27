# ML Assignment 3: MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR-10

Everything is in `ML_Assignment_3.ipynb`. It is self-contained: it downloads CIFAR-10, makes the split, trains every model and writes all figures and numbers.

## Reproduce

```bash
pip install -r requirements.txt
# set ROLL_NUMBER in the first code cell (its digits are the seed), then:
jupyter nbconvert --to notebook --execute ML_Assignment_3.ipynb --inplace --ExecutePreprocessor.timeout=-1
```

Smoke test (tiny subset, 1 epoch, numbers meaningless): `QUICK=1` env var with the same command.

## Outputs
- `results/split.npz`: the saved stratified 45k/5k train/validation split (indices into the official 50k training set)
- `results/q1b_noise.npz`: memorisation subset and corrupted labels (Q1b)
- `results/q4_svm_subset_idx.npy`: the fixed 10k stratified subset used for every SVM / clustering fit (Q4)
- `results/results.json`: every number reported
- `figures/`: every figure
- `checkpoints/`: trained models; delete them (or set `RETRAIN=True`) to retrain from scratch. `q4_sweep.pkl` (153 MB) is not committed because of GitHub's file limit, so the notebook refits the SVM sweep (~10 min) when it is missing.
- `logs/full_training_run_with_epoch_logs.ipynb`: the executed notebook from the full training run, with per-epoch logs
- `report/`: LaTeX source of the CVPR-format report (`report.tex`, `cvpr.sty`)

`data/` is not committed; the notebook downloads CIFAR-10 itself.

Full run time on a 4-core laptop CPU (no GPU): about 4 hours from scratch, about 15 minutes with the committed checkpoints.
