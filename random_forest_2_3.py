#!/usr/bin/env python3
"""Section 2.3 Random Forest experiments for CS 4375 Project 2.

Terminal-only output (no CSV/Markdown files).
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

TRAIN_PATTERN = re.compile(r"^train_c(?P<clauses>\d+)_d(?P<examples>\d+)\.csv$")
TABLE2_COLUMNS = ["DecisionTree", "Bagging", "RandomForest", "AdaBoost"]


@dataclass(frozen=True, order=True)
class DatasetKey:
    clauses: int
    examples: int

    @property
    def suffix(self) -> str:
        return f"c{self.clauses}_d{self.examples}"

    @property
    def label(self) -> str:
        return self.suffix


# Build the CLI for Section 2.3 and expose random-forest search options,
# runtime controls, and shared Table 2 cache behavior.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Section 2.3 random forest experiments using train/validation/test "
            "splits for all available datasets."
        )
    )
    # If your CSV files are not in the current folder, change this default
    # path or pass --data-dir when running the script.
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Directory containing train/valid/test CSV files.",
    )
    parser.add_argument(
        "--n-estimators",
        nargs="+",
        type=int,
        default=[10, 20, 50, 100],
        help="RandomForest n_estimators values to explore.",
    )
    parser.add_argument(
        "--max-features",
        nargs="+",
        default=["sqrt", "log2", "0.5"],
        help="max_features values to explore (e.g., sqrt log2 0.5).",
    )
    parser.add_argument(
        "--max-depth",
        default="none",
        help="Tree max_depth for all forests; default 'none' keeps trees fully grown.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for RandomForestClassifier.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Parallel workers for RandomForestClassifier (default 1 for compatibility).",
    )
    parser.add_argument(
        "--limit-datasets",
        type=int,
        default=0,
        help="Optional cap on number of datasets for quick smoke tests.",
    )
    parser.add_argument(
        "--table2-cache",
        type=Path,
        default=Path(".table2_state.json"),
        help="JSON cache used to accumulate Table 2 accuracy across classifier runs.",
    )
    parser.add_argument(
        "--table2-f1-cache",
        type=Path,
        default=Path(".table2_f1_state.json"),
        help="JSON cache used to accumulate Table 2 weighted F1 across classifier runs.",
    )
    return parser.parse_args()


# Render parameter values in a consistent printable format.
def stringify(value: object) -> str:
    if value is None:
        return "None"
    return str(value)


# Parse max-depth input so "none" maps to unconstrained tree depth.
def parse_max_depth(value: str) -> int | None:
    if value.lower() == "none":
        return None
    return int(value)


# Parse max-features values from CLI tokens.
# Accepts categorical settings (sqrt/log2) and numeric fractions.
def parse_max_features(values: Sequence[str]) -> list[str | float]:
    parsed: list[str | float] = []
    for value in values:
        lower = value.lower()
        if lower in {"sqrt", "log2"}:
            parsed.append(lower)
            continue
        parsed.append(float(value))
    return parsed


# Discover dataset identifiers from train files and verify each has matching
# validation and test files so splits remain aligned.
def discover_datasets(data_dir: Path) -> list[DatasetKey]:
    keys: set[DatasetKey] = set()
    for path in data_dir.glob("train_c*_d*.csv"):
        match = TRAIN_PATTERN.match(path.name)
        if not match:
            continue
        keys.add(
            DatasetKey(
                clauses=int(match.group("clauses")),
                examples=int(match.group("examples")),
            )
        )

    if not keys:
        raise FileNotFoundError(
            f"No training datasets found in {data_dir.resolve()} matching train_c*_d*.csv."
        )

    missing: list[str] = []
    for key in sorted(keys):
        for split in ("valid", "test"):
            expected = data_dir / f"{split}_{key.suffix}.csv"
            if not expected.exists():
                missing.append(str(expected))
    if missing:
        raise FileNotFoundError(
            "Missing matching validation/test files:\n" + "\n".join(missing)
        )

    return sorted(keys)


# Load one CSV split where the final column is the class label.
# Returns (features, labels) as NumPy arrays.
def load_split(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, delimiter=",", dtype=np.int8)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    x = data[:, :-1]
    y = data[:, -1]
    return x, y


# Print a README-style grouped grid table (Table 1 layout) for metrics indexed
# by dataset, outer hyperparameter groups, and inner sub-parameter columns.
def print_grouped_table(
    title: str,
    dataset_labels: list[str],
    group_headers: list[int],
    sub_headers: list[str],
    values: dict[tuple[str, int, str], float],
) -> None:
    print(f"\n{title}")
    dataset_w = max(12, max(len(label) for label in dataset_labels))
    cell_w = 7
    group_span = len(sub_headers) * (cell_w + 1) - 1

    header_1 = f"{'Dataset':<{dataset_w}} | " + " | ".join(
        f"{group:^{group_span}}" for group in group_headers
    ) + " |"
    header_2 = f"{'':<{dataset_w}} | " + " | ".join(
        " ".join(f"{sub:>{cell_w}}" for sub in sub_headers) for _ in group_headers
    ) + " |"

    print(header_1)
    print(header_2)
    print("-" * len(header_1))

    for dataset in dataset_labels:
        row = f"{dataset:<{dataset_w}} | "
        group_cells: list[str] = []
        for group in group_headers:
            cells: list[str] = []
            for sub in sub_headers:
                metric = values.get((dataset, group, sub))
                cells.append(f"{metric:.4f}" if metric is not None else "-")
            group_cells.append(" ".join(f"{cell:>{cell_w}}" for cell in cells))
        row += " | ".join(group_cells) + " |"
        print(row)


# Merge this run's RandomForest test accuracies into the shared Table 2 cache,
# then print the combined multi-classifier Table 2 in terminal.
def print_table2_accuracy(
    dataset_labels: list[str],
    model_name: str,
    model_accuracy: dict[str, float],
    cache_path: Path,
) -> None:
    state: dict[str, dict[str, float]] = {col: {} for col in TABLE2_COLUMNS}
    if cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for col in TABLE2_COLUMNS:
                    col_data = loaded.get(col, {})
                    if isinstance(col_data, dict):
                        state[col] = {
                            str(dataset): float(value)
                            for dataset, value in col_data.items()
                        }
        except (json.JSONDecodeError, OSError, ValueError):
            pass

    state.setdefault(model_name, {})
    for dataset, accuracy in model_accuracy.items():
        state[model_name][dataset] = float(accuracy)

    cache_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

    print("\nTable 2: Classification Accuracy on Test Set")
    dataset_w = max(12, max(len(label) for label in dataset_labels))
    column_w = 12
    header = f"{'Dataset':<{dataset_w}} | " + " | ".join(
        f"{col:>{column_w}}" for col in TABLE2_COLUMNS
    )
    print(header)
    print("-" * len(header))

    for dataset in dataset_labels:
        cells: list[str] = []
        for col in TABLE2_COLUMNS:
            value = state.get(col, {}).get(dataset)
            if value is not None:
                cells.append(f"{value:>{column_w}.4f}")
            else:
                cells.append(f"{'-':>{column_w}}")
        print(f"{dataset:<{dataset_w}} | " + " | ".join(cells))


# Merge this run's weighted F1 scores into a shared cache and print a
# full Table 2-style weighted F1 summary across classifiers.
def print_table2_weighted_f1(
    dataset_labels: list[str],
    model_name: str,
    model_f1: dict[str, float],
    cache_path: Path,
) -> None:
    state: dict[str, dict[str, float]] = {col: {} for col in TABLE2_COLUMNS}
    if cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for col in TABLE2_COLUMNS:
                    col_data = loaded.get(col, {})
                    if isinstance(col_data, dict):
                        state[col] = {
                            str(dataset): float(value)
                            for dataset, value in col_data.items()
                        }
        except (json.JSONDecodeError, OSError, ValueError):
            pass

    state.setdefault(model_name, {})
    for dataset, value in model_f1.items():
        state[model_name][dataset] = float(value)

    cache_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

    print("\nTable 2: Weighted F1 on Test Set")
    dataset_w = max(12, max(len(label) for label in dataset_labels))
    column_w = 12
    header = f"{'Dataset':<{dataset_w}} | " + " | ".join(
        f"{col:>{column_w}}" for col in TABLE2_COLUMNS
    )
    print(header)
    print("-" * len(header))

    for dataset in dataset_labels:
        cells: list[str] = []
        for col in TABLE2_COLUMNS:
            value = state.get(col, {}).get(dataset)
            if value is not None:
                cells.append(f"{value:>{column_w}.4f}")
            else:
                cells.append(f"{'-':>{column_w}}")
        print(f"{dataset:<{dataset_w}} | " + " | ".join(cells))


# Run the full Section 2.3 workflow:
# tune on train/valid, select by validation accuracy (F1 tie-break),
# retrain on train+valid, evaluate on test, and print report tables.
def main() -> None:
    args = parse_args()
    # Main dataset directory used by discovery/loading. Update here if needed.
    data_dir = args.data_dir.resolve()
    max_depth = parse_max_depth(args.max_depth)
    max_features_values = parse_max_features(args.max_features)

    param_grid = [
        {"n_estimators": n_estimators, "max_features": max_features}
        for n_estimators, max_features in itertools.product(
            args.n_estimators, max_features_values
        )
    ]
    if not param_grid:
        raise ValueError("Hyperparameter grid is empty.")

    dataset_keys = discover_datasets(data_dir)
    if args.limit_datasets > 0:
        dataset_keys = dataset_keys[: args.limit_datasets]

    print(f"Discovered {len(dataset_keys)} datasets in {data_dir}")
    print("Section 2.3 setup")
    print(f"- n_estimators: {args.n_estimators}")
    print(f"- max_features: {[stringify(v) for v in max_features_values]}")
    print(f"- max_depth: {stringify(max_depth)}")
    print(f"- n_jobs: {args.n_jobs}")
    print(f"- Candidate models per dataset: {len(param_grid)}")
    print("- Tuning strategy: exhaustive grid search on validation set only (no k-fold CV)")
    print("\n" + "=" * 72)
    print("TRAINING PHASE: fitting/tuning models on train/validation splits")
    print("=" * 72)

    summary_rows: list[dict[str, object]] = []
    dataset_labels = [key.label for key in dataset_keys]
    feature_labels = [stringify(v) for v in max_features_values]
    train_acc_matrix: dict[tuple[str, int, str], float] = {}
    train_f1_matrix: dict[tuple[str, int, str], float] = {}
    valid_acc_matrix: dict[tuple[str, int, str], float] = {}
    valid_f1_matrix: dict[tuple[str, int, str], float] = {}

    for index, key in enumerate(dataset_keys, start=1):
        print(f"\n[{index}/{len(dataset_keys)}] Dataset {key.label}")

        train_path = data_dir / f"train_{key.suffix}.csv"
        valid_path = data_dir / f"valid_{key.suffix}.csv"
        test_path = data_dir / f"test_{key.suffix}.csv"

        x_train, y_train = load_split(train_path)
        x_valid, y_valid = load_split(valid_path)
        x_test, y_test = load_split(test_path)

        best_params: dict[str, object] | None = None
        best_val_acc = float("-inf")
        best_val_f1 = float("-inf")

        for params in param_grid:
            n_estimators = int(params["n_estimators"])
            max_features = params["max_features"]
            max_features_label = stringify(max_features)

            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_features=max_features,
                max_depth=max_depth,
                random_state=args.random_state,
                n_jobs=args.n_jobs,
            )
            model.fit(x_train, y_train)

            train_pred = model.predict(x_train)
            valid_pred = model.predict(x_valid)
            train_acc = accuracy_score(y_train, train_pred)
            valid_acc = accuracy_score(y_valid, valid_pred)
            train_f1 = f1_score(y_train, train_pred, average="weighted")
            valid_f1 = f1_score(y_valid, valid_pred, average="weighted")

            train_acc_matrix[(key.label, n_estimators, max_features_label)] = float(train_acc)
            train_f1_matrix[(key.label, n_estimators, max_features_label)] = float(train_f1)
            valid_acc_matrix[(key.label, n_estimators, max_features_label)] = float(valid_acc)
            valid_f1_matrix[(key.label, n_estimators, max_features_label)] = float(valid_f1)

            better_accuracy = valid_acc > best_val_acc
            equal_accuracy = abs(valid_acc - best_val_acc) < 1e-12
            better_f1_tie_break = equal_accuracy and valid_f1 > best_val_f1
            if better_accuracy or better_f1_tie_break:
                best_val_acc = float(valid_acc)
                best_val_f1 = float(valid_f1)
                best_params = {"n_estimators": n_estimators, "max_features": max_features}

        if best_params is None:
            raise RuntimeError(f"Could not select best parameters for dataset {key.label}.")

        x_train_valid = np.concatenate((x_train, x_valid), axis=0)
        y_train_valid = np.concatenate((y_train, y_valid), axis=0)

        final_model = RandomForestClassifier(
            n_estimators=int(best_params["n_estimators"]),
            max_features=best_params["max_features"],
            max_depth=max_depth,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
        )
        final_model.fit(x_train_valid, y_train_valid)

        test_pred = final_model.predict(x_test)
        test_acc = accuracy_score(y_test, test_pred)
        test_f1_weighted = f1_score(y_test, test_pred, average="weighted")

        summary_rows.append(
            {
                "dataset": key.label,
                "best_n_estimators": int(best_params["n_estimators"]),
                "best_max_features": best_params["max_features"],
                "best_validation_accuracy": best_val_acc,
                "best_validation_f1_weighted": best_val_f1,
                "test_accuracy": float(test_acc),
                "test_f1_weighted": float(test_f1_weighted),
            }
        )

        print(
            "best_model: "
            f"n_estimators={best_params['n_estimators']}, "
            f"max_features={stringify(best_params['max_features'])}"
        )
        print(f"best_validation_accuracy: {best_val_acc:.4f}")
        print(f"best_validation_f1_weighted: {best_val_f1:.4f}")
        print(f"test_accuracy: {test_acc:.4f}")
        print(f"test_f1_weighted: {test_f1_weighted:.4f}")

    print("\n" + "=" * 72)
    print("OUTPUT PHASE: final summaries and report tables")
    print("=" * 72)
    print("\nBest model per dataset (selected by validation accuracy):")
    print(
        f"{'Dataset':<12} {'n_estimators':>12} {'max_features':>12} "
        f"{'val_acc':>10} {'val_f1':>10}"
    )
    print("-" * 62)
    for row in summary_rows:
        print(
            f"{row['dataset']:<12} "
            f"{row['best_n_estimators']:>12} "
            f"{stringify(row['best_max_features']):>12} "
            f"{row['best_validation_accuracy']:>10.4f} "
            f"{row['best_validation_f1_weighted']:>10.4f}"
        )

    print_grouped_table(
        "Table 1A: Training Accuracy of Random Forest for Different Values "
        "of n_estimators and max_features",
        dataset_labels=dataset_labels,
        group_headers=list(args.n_estimators),
        sub_headers=feature_labels,
        values=train_acc_matrix,
    )
    print_grouped_table(
        "Table 1B: Training Weighted F1 of Random Forest for Different Values "
        "of n_estimators and max_features",
        dataset_labels=dataset_labels,
        group_headers=list(args.n_estimators),
        sub_headers=feature_labels,
        values=train_f1_matrix,
    )
    print_grouped_table(
        "Table 1C: Validation Accuracy of Random Forest for Different Values "
        "of n_estimators and max_features",
        dataset_labels=dataset_labels,
        group_headers=list(args.n_estimators),
        sub_headers=feature_labels,
        values=valid_acc_matrix,
    )
    print_grouped_table(
        "Table 1D: Validation Weighted F1 of Random Forest for Different Values "
        "of n_estimators and max_features",
        dataset_labels=dataset_labels,
        group_headers=list(args.n_estimators),
        sub_headers=feature_labels,
        values=valid_f1_matrix,
    )

    print("\nFinished Section 2.3 experiments.")
    model_accuracy = {str(row["dataset"]): float(row["test_accuracy"]) for row in summary_rows}
    print_table2_accuracy(
        dataset_labels,
        "RandomForest",
        model_accuracy,
        args.table2_cache.resolve(),
    )
    model_f1 = {str(row["dataset"]): float(row["test_f1_weighted"]) for row in summary_rows}
    print_table2_weighted_f1(
        dataset_labels,
        "RandomForest",
        model_f1,
        args.table2_f1_cache.resolve(),
    )


if __name__ == "__main__":
    main()
