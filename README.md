# Tree-Based Machine Learning Classifier Comparison

Tree-based classifiers and ensembles for Boolean-function datasets.

This repository implements all required experiments from Project 2:

- Section 2.1: Decision Tree
- Section 2.2: Bagging (Bagged Decision Trees)
- Section 2.3: Random Forest
- Section 2.4: AdaBoost

The scripts are designed for terminal output only (no CSV/Markdown result files).

## 1) Repository Contents

- `decision_tree_2_1.py`
- `bagging_2_2.py`
- `random_forest_2_3.py`
- `adaboost_2_4.py`
- `train_c*_d*.csv`, `valid_c*_d*.csv`, `test_c*_d*.csv`
- `Project 2 Readme.pdf`
- `Project 2 Readme.extracted.txt`

## 2) Environment Requirements

- Python 3.10+ (required because the code uses `int | None` type syntax)
- `numpy`
- `scikit-learn`

Note:
- PyTorch is not used by these scripts.
- A virtual environment is optional. You can run directly with system Python.

## 3) Install Dependencies

From this project folder:

```bash
cd "/Users/tongvinhthai/Desktop/Spring 2026/CS 4375/project 2"
python3 -m pip install --upgrade pip
python3 -m pip install numpy scikit-learn
```

## 4) Quick Start

Run all four sections with default hyperparameter grids:

```bash
python3 decision_tree_2_1.py
python3 bagging_2_2.py
python3 random_forest_2_3.py
python3 adaboost_2_4.py
```

If your CSV files are in a different folder, pass `--data-dir /path/to/folder`.

## 5) Fresh Run vs Cached Table 2

Table 2 results are cached across scripts so you can run one classifier at a time and still see a combined table.

Cache files:

- `.table2_state.json` for test accuracy
- `.table2_f1_state.json` for weighted F1

If you want a fresh Table 2 before a new full run:

```bash
rm -f .table2_state.json .table2_f1_state.json
```

If you do not pass any cache arguments, defaults are used automatically, so this is valid:

```bash
python3 decision_tree_2_1.py
```

## 6) Script Behavior (Common Workflow)

Each script follows the same pipeline for every dataset:

1. Discover dataset IDs from `train_c*_d*.csv`.
2. Verify matching `valid_*.csv` and `test_*.csv` exist.
3. Load CSV with `numpy.loadtxt` (`dtype=np.int8`).
4. Split features/label where the last column is the class.
5. Grid-search hyperparameters on train/validation (no k-fold CV).
6. Select best model by validation accuracy.
7. Retrain on combined train+validation.
8. Evaluate on test set (accuracy + weighted F1).
9. Print section tables and update shared Table 2 caches.

## 7) Section Commands and Defaults

### 7.1 Section 2.1 Decision Tree

Run:

```bash
python3 decision_tree_2_1.py
```

Default search space:

- `--criteria gini entropy`
- `--max-depth 5 10 20 40 none`
- `--min-samples-split 2 10 20`
- `--min-samples-leaf 1 5 10`
- `--random-state 42`

Useful optional flags:

- `--limit-datasets 1`: run only the first N discovered datasets (useful for quick smoke tests).
- `--table2-cache .table2_state.json`: choose where test-accuracy Table 2 cache is stored/loaded.
- `--table2-f1-cache .table2_f1_state.json`: choose where weighted-F1 Table 2 cache is stored/loaded.

This section outputs:

- `TRAINING PHASE` logs per dataset: `best_params`, validation accuracy, test accuracy, weighted F1.
- `OUTPUT PHASE` summary plus shared Table 2 (test accuracy) and shared Table 2 (weighted F1).
- No full Table 1 grid for Section 2.1 (concise best-model reporting only).

### 7.2 Section 2.2 Bagging

Run:

```bash
python3 bagging_2_2.py
```

Default search space:

- `--n-estimators 10 20 50 100`
- `--max-depth 5 10 none`
- `--random-state 42`
- `--n-jobs 1`

Useful optional flags:

- `--limit-datasets 1`: run only the first N discovered datasets (faster debug/testing runs).
- `--table2-cache .table2_state.json`: choose where test-accuracy Table 2 cache is stored/loaded.
- `--table2-f1-cache .table2_f1_state.json`: choose where weighted-F1 Table 2 cache is stored/loaded.

This section outputs:

- `TRAINING PHASE` logs per dataset: selected best model, validation accuracy, test accuracy, weighted F1.
- `OUTPUT PHASE` best-model summary table.
- `Table 1A`: training accuracy grid across (`n_estimators`, `max_depth`).
- `Table 1B`: validation accuracy grid across (`n_estimators`, `max_depth`).
- Shared Table 2 (test accuracy) and shared Table 2 (weighted F1).

### 7.3 Section 2.3 Random Forest

Run:

```bash
python3 random_forest_2_3.py
```

Default search space:

- `--n-estimators 10 20 50 100`
- `--max-features sqrt log2 0.5`
- `--max-depth none`
- `--random-state 42`
- `--n-jobs 1`

Useful optional flags:

- `--limit-datasets 1`: run only the first N discovered datasets (faster debug/testing runs).
- `--table2-cache .table2_state.json`: choose where test-accuracy Table 2 cache is stored/loaded.
- `--table2-f1-cache .table2_f1_state.json`: choose where weighted-F1 Table 2 cache is stored/loaded.

This section outputs:

- `TRAINING PHASE` logs per dataset: selected best model, validation accuracy, test accuracy, weighted F1.
- `OUTPUT PHASE` best-model summary table.
- `Table 1A`: training accuracy grid across (`n_estimators`, `max_features`).
- `Table 1B`: training weighted F1 grid across (`n_estimators`, `max_features`).
- `Table 1C`: validation accuracy grid across (`n_estimators`, `max_features`).
- `Table 1D`: validation weighted F1 grid across (`n_estimators`, `max_features`).
- Shared Table 2 (test accuracy) and shared Table 2 (weighted F1).

### 7.4 Section 2.4 AdaBoost

Run:

```bash
python3 adaboost_2_4.py
```

Default search space:

- `--n-estimators 10 20 50 100`
- `--max-depth 1 3 5`
- `--learning-rate 1.0`
- `--random-state 42`

Useful optional flags:

- `--limit-datasets 1`: run only the first N discovered datasets (faster debug/testing runs).
- `--table2-cache .table2_state.json`: choose where test-accuracy Table 2 cache is stored/loaded.
- `--table2-f1-cache .table2_f1_state.json`: choose where weighted-F1 Table 2 cache is stored/loaded.

This section outputs:

- `TRAINING PHASE` logs per dataset: selected best model, validation accuracy, test accuracy, weighted F1.
- `OUTPUT PHASE` best-model summary table.
- `Table 1A`: training accuracy grid across (`n_estimators`, `max_depth`).
- `Table 1B`: validation accuracy grid across (`n_estimators`, `max_depth`).
- Shared Table 2 (test accuracy) and shared Table 2 (weighted F1).

## 8) Reproducible Full Run (Recommended Order)

To build complete Table 2 values for all classifiers:

```bash
rm -f .table2_state.json .table2_f1_state.json
python3 decision_tree_2_1.py
python3 bagging_2_2.py
python3 random_forest_2_3.py
python3 adaboost_2_4.py
```

Running in this order is not mandatory, but it is convenient for progressive Table 2 updates.

## 9) Optional: Save Terminal Output to Text Files

If you want logs for report writing:

```bash
python3 decision_tree_2_1.py > out_2_1.txt
python3 bagging_2_2.py > out_2_2.txt
python3 random_forest_2_3.py > out_2_3.txt
python3 adaboost_2_4.py > out_2_4.txt
```

This does not change code behavior; the scripts still produce terminal-style output.

## 10) Troubleshooting

`ModuleNotFoundError`:

```bash
python3 -m pip install numpy scikit-learn
```

Old numbers appear in Table 2 before you rerun some classifiers:

- This is expected if cache files already exist.
- Clear caches:

```bash
rm -f .table2_state.json .table2_f1_state.json
```

Quick validation that scripts are syntactically valid:

```bash
python3 -m py_compile decision_tree_2_1.py bagging_2_2.py random_forest_2_3.py adaboost_2_4.py
```

## 11) Project Notes

- Do not mix datasets across different `c`/`d` combinations.
- The code automatically matches each `train_cX_dY.csv` to corresponding validation/test files.
- Best models are selected by validation accuracy as required.
- Final evaluation uses retraining on train+validation and reports test accuracy + weighted F1.
# Tree-Based-Machine-Learning-Classifier-Comparison
