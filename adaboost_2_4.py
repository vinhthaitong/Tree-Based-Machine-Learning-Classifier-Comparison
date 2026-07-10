#!/usr/bin/env python3
"""Section 2.4 AdaBoost experiments for CS 4375 Project 2.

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
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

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


# Build the CLI for Section 2.4 and expose AdaBoost search options,
# runtime controls, and shared Table 2 cache behavior.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Section 2.4 AdaBoost experiments using train/validation/test "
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
        help="AdaBoost n_estimators values to explore.",
    )
    parser.add_argument(
        "--max-depth",
        nargs="+",
        default=["1", "3", "5"],
        help="Base decision tree max_depth values (e.g., 1 3 5).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1.0,
        help="AdaBoost learning_rate value (kept fixed while tuning other hyperparameters).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for AdaBoostClassifier and base DecisionTreeClassifier.",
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


# Convert CLI max-depth tokens to sklearn-ready values.
# The token "none" is mapped to Python None for unconstrained depth.
def parse_max_depth(values: Sequence[str]) -> list[int | None]:
    parsed: list[int | None] = []
    for value in values:
        if value.lower() == "none":
            parsed.append(None)
        else:
            parsed.append(int(value))
    return parsed


# Render parameter values in a consistent printable format.
def stringify(value: object) -> str:
    if value is None:
        return "None"
    return str(value)


# Discover dataset identifiers from train files and verify each has matching
# validation and test files to prevent split mismatches.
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


# Build an AdaBoost classifier with a decision-tree base learner.
# Handles sklearn API differences between `estimator` and `base_estimator`.
def build_adaboost_model(
    n_estimators: int,
    max_depth: int | None,
    learning_rate: float,
    random_state: int,
) -> AdaBoostClassifier:
    base_tree = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)

    # sklearn uses `estimator` in newer versions and `base_estimator` in older versions.
    try:
        return AdaBoostClassifier(
            estimator=base_tree,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
        )
    except TypeError:
        return AdaBoostClassifier(
            base_estimator=base_tree,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
        )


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


# Merge this run's AdaBoost test accuracies into the shared Table 2 cache,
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


# Run the full Section 2.4 workflow:
# tune on train/valid, select by validation accuracy, retrain on train+valid,
# evaluate on test, and print Table 1 + Table 2 outputs.
def main() -> None:
    args = parse_args()
    # Main dataset directory used by discovery/loading. Update here if needed.
    data_dir = args.data_dir.resolve()
    max_depth_values = parse_max_depth(args.max_depth)

    param_grid = [
        {"n_estimators": n_estimators, "max_depth": max_depth}
        for n_estimators, max_depth in itertools.product(args.n_estimators, max_depth_values)
    ]
    if not param_grid:
        raise ValueError("Hyperparameter grid is empty.")

    dataset_keys = discover_datasets(data_dir)
    if args.limit_datasets > 0:
        dataset_keys = dataset_keys[: args.limit_datasets]

    dataset_labels = [key.label for key in dataset_keys]
    depth_labels = [stringify(d) for d in max_depth_values]

    print(f"Discovered {len(dataset_keys)} datasets in {data_dir}")
    print("Section 2.4 setup")
    print(f"- n_estimators: {args.n_estimators}")
    print(f"- max_depth (base trees): {depth_labels}")
    print(f"- learning_rate: {args.learning_rate}")
    print(f"- Candidate models per dataset: {len(param_grid)}")
    print("- Tuning strategy: exhaustive grid search on validation set only (no k-fold CV)")
    print("\n" + "=" * 72)
    print("TRAINING PHASE: fitting/tuning models on train/validation splits")
    print("=" * 72)

    train_matrix: dict[tuple[str, int, str], float] = {}
    valid_matrix: dict[tuple[str, int, str], float] = {}
    summary_rows: list[dict[str, object]] = []

    for index, key in enumerate(dataset_keys, start=1):
        print(f"\n[{index}/{len(dataset_keys)}] Dataset {key.label}")

        train_path = data_dir / f"train_{key.suffix}.csv"
        valid_path = data_dir / f"valid_{key.suffix}.csv"
        test_path = data_dir / f"test_{key.suffix}.csv"

        x_train, y_train = load_split(train_path)
        x_valid, y_valid = load_split(valid_path)
        x_test, y_test = load_split(test_path)

        best_params: dict[str, object] | None = None
        best_val_accuracy = float("-inf")

        for params in param_grid:
            n_estimators = int(params["n_estimators"])
            max_depth = params["max_depth"]
            max_depth_label = stringify(max_depth)

            model = build_adaboost_model(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=args.learning_rate,
                random_state=args.random_state,
            )
            model.fit(x_train, y_train)

            train_pred = model.predict(x_train)
            valid_pred = model.predict(x_valid)
            train_acc = accuracy_score(y_train, train_pred)
            valid_acc = accuracy_score(y_valid, valid_pred)

            train_matrix[(key.label, n_estimators, max_depth_label)] = float(train_acc)
            valid_matrix[(key.label, n_estimators, max_depth_label)] = float(valid_acc)

            if valid_acc > best_val_accuracy:
                best_val_accuracy = float(valid_acc)
                best_params = {"n_estimators": n_estimators, "max_depth": max_depth}

        if best_params is None:
            raise RuntimeError(f"Could not select best parameters for dataset {key.label}.")

        x_train_valid = np.concatenate((x_train, x_valid), axis=0)
        y_train_valid = np.concatenate((y_train, y_valid), axis=0)

        final_model = build_adaboost_model(
            n_estimators=int(best_params["n_estimators"]),
            max_depth=best_params["max_depth"],  # type: ignore[arg-type]
            learning_rate=args.learning_rate,
            random_state=args.random_state,
        )
        final_model.fit(x_train_valid, y_train_valid)

        test_pred = final_model.predict(x_test)
        test_acc = accuracy_score(y_test, test_pred)
        test_f1_weighted = f1_score(y_test, test_pred, average="weighted")

        summary_rows.append(
            {
                "dataset": key.label,
                "best_n_estimators": int(best_params["n_estimators"]),
                "best_max_depth": best_params["max_depth"],
                "best_validation_accuracy": best_val_accuracy,
                "test_accuracy": float(test_acc),
                "test_f1_weighted": float(test_f1_weighted),
            }
        )

        print(
            "best_model: "
            f"n_estimators={best_params['n_estimators']}, "
            f"max_depth={stringify(best_params['max_depth'])}"
        )
        print(f"best_validation_accuracy: {best_val_accuracy:.4f}")
        print(f"test_accuracy: {test_acc:.4f}")
        print(f"test_f1_weighted: {test_f1_weighted:.4f}")

    print("\n" + "=" * 72)
    print("OUTPUT PHASE: final summaries and report tables")
    print("=" * 72)
    print("\nBest model per dataset (selected by validation accuracy):")
    print(f"{'Dataset':<12} {'n_estimators':>12} {'max_depth':>10} {'val_acc':>10}")
    print("-" * 50)
    for row in summary_rows:
        print(
            f"{row['dataset']:<12} "
            f"{row['best_n_estimators']:>12} "
            f"{stringify(row['best_max_depth']):>10} "
            f"{row['best_validation_accuracy']:>10.4f}"
        )

    print_grouped_table(
        "Table 1A: Training Accuracy of AdaBoost for Different Values "
        "of n_estimators and max_depth",
        dataset_labels=dataset_labels,
        group_headers=list(args.n_estimators),
        sub_headers=depth_labels,
        values=train_matrix,
    )
    print_grouped_table(
        "Table 1B: Validation Accuracy of AdaBoost for Different Values "
        "of n_estimators and max_depth",
        dataset_labels=dataset_labels,
        group_headers=list(args.n_estimators),
        sub_headers=depth_labels,
        values=valid_matrix,
    )

    print("\nFinished Section 2.4 experiments.")
    model_accuracy = {str(row["dataset"]): float(row["test_accuracy"]) for row in summary_rows}
    print_table2_accuracy(
        dataset_labels,
        "AdaBoost",
        model_accuracy,
        args.table2_cache.resolve(),
    )
    model_f1 = {str(row["dataset"]): float(row["test_f1_weighted"]) for row in summary_rows}
    print_table2_weighted_f1(
        dataset_labels,
        "AdaBoost",
        model_f1,
        args.table2_f1_cache.resolve(),
    )


if __name__ == "__main__":
    main()
