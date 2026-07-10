#!/usr/bin/env python3
"""Section 2.1 Decision Tree experiments for CS 4375 Project 2."""

from __future__ import annotations

import argparse
import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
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


# Build the CLI for Section 2.1 and expose all tunable options used in the
# decision-tree validation grid search.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Section 2.1 decision tree experiments using train/validation/test "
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
        "--criteria",
        nargs="+",
        default=["gini", "entropy"],
        help="DecisionTreeClassifier criterion values to explore.",
    )
    parser.add_argument(
        "--max-depth",
        nargs="+",
        default=["5", "10", "20", "40", "none"],
        help="Max depth values; use 'none' for an unconstrained tree.",
    )
    parser.add_argument(
        "--min-samples-split",
        nargs="+",
        type=int,
        default=[2, 10, 20],
        help="min_samples_split values to explore.",
    )
    parser.add_argument(
        "--min-samples-leaf",
        nargs="+",
        type=int,
        default=[1, 5, 10],
        help="min_samples_leaf values to explore.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state passed to DecisionTreeClassifier.",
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


# Convert CLI max-depth tokens into sklearn-ready values.
# The token "none" is mapped to Python None for an unconstrained tree depth.
def parse_max_depth(values: Sequence[str]) -> list[int | None]:
    parsed: list[int | None] = []
    for value in values:
        lower = value.lower()
        if lower == "none":
            parsed.append(None)
            continue
        parsed.append(int(value))
    return parsed


# Discover dataset identifiers from train files and verify each has matching
# validation and test files so we never mix incompatible splits.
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


# Render hyperparameter values for stable human-readable output.
def stringify(value: object) -> str:
    if value is None:
        return "None"
    return str(value)


# Render the selected hyperparameter set in a compact single-line format.
def format_params(params: dict[str, object]) -> str:
    return (
        f"criterion={params['criterion']}, "
        f"max_depth={stringify(params['max_depth'])}, "
        f"min_samples_split={params['min_samples_split']}, "
        f"min_samples_leaf={params['min_samples_leaf']}"
    )


# Merge the current model's test accuracies into the persistent Table 2 cache,
# then print the full multi-model Table 2 view in README-compatible layout.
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


# Merge the current model's weighted F1 scores into a persistent Table 2-style
# cache, then print the full multi-model weighted F1 table.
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


# Run the full Section 2.1 pipeline:
# grid search on train/valid, select best by validation accuracy,
# retrain on train+valid, evaluate on test, and print report tables.
def main() -> None:
    args = parse_args()
    # Main dataset directory used by discovery/loading. Update here if needed.
    data_dir = args.data_dir.resolve()

    max_depth_values = parse_max_depth(args.max_depth)
    search_space = {
        "criterion": list(args.criteria),
        "max_depth": [stringify(v) for v in max_depth_values],
        "min_samples_split": list(args.min_samples_split),
        "min_samples_leaf": list(args.min_samples_leaf),
    }

    param_grid = [
        {
            "criterion": criterion,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
        }
        for criterion, max_depth, min_samples_split, min_samples_leaf in itertools.product(
            args.criteria,
            max_depth_values,
            args.min_samples_split,
            args.min_samples_leaf,
        )
    ]
    if not param_grid:
        raise ValueError("Hyperparameter grid is empty.")

    dataset_keys = discover_datasets(data_dir)
    if args.limit_datasets > 0:
        dataset_keys = dataset_keys[: args.limit_datasets]

    print(f"Discovered {len(dataset_keys)} datasets in {data_dir}")
    print("Section 2.1 setup")
    print(
        "- Hyperparameter ranges: "
        f"criterion={search_space['criterion']}, "
        f"max_depth={search_space['max_depth']}, "
        f"min_samples_split={search_space['min_samples_split']}, "
        f"min_samples_leaf={search_space['min_samples_leaf']}"
    )
    print(f"- Candidate models per dataset: {len(param_grid)}")
    print("- Tuning strategy: exhaustive grid search on validation set only (no k-fold CV)")
    print("\n" + "=" * 72)
    print("TRAINING PHASE: fitting/tuning models on train/validation splits")
    print("=" * 72)

    best_rows: list[dict[str, object]] = []
    dataset_labels = [key.label for key in dataset_keys]

    for index, key in enumerate(dataset_keys, start=1):
        print(f"\n[{index}/{len(dataset_keys)}] Dataset {key.label}")

        train_path = data_dir / f"train_{key.suffix}.csv"
        valid_path = data_dir / f"valid_{key.suffix}.csv"
        test_path = data_dir / f"test_{key.suffix}.csv"

        x_train, y_train = load_split(train_path)
        x_valid, y_valid = load_split(valid_path)
        x_test, y_test = load_split(test_path)

        best_idx = -1
        best_val_accuracy = float("-inf")
        for combo_idx, params in enumerate(param_grid):
            model = DecisionTreeClassifier(
                criterion=str(params["criterion"]),
                max_depth=params["max_depth"],
                min_samples_split=int(params["min_samples_split"]),
                min_samples_leaf=int(params["min_samples_leaf"]),
                random_state=args.random_state,
            )
            model.fit(x_train, y_train)

            train_predictions = model.predict(x_train)
            valid_predictions = model.predict(x_valid)

            train_accuracy = accuracy_score(y_train, train_predictions)
            validation_accuracy = accuracy_score(y_valid, valid_predictions)

            if validation_accuracy > best_val_accuracy:
                best_idx = combo_idx
                best_val_accuracy = float(validation_accuracy)

        best_params = param_grid[best_idx]

        x_train_valid = np.concatenate((x_train, x_valid), axis=0)
        y_train_valid = np.concatenate((y_train, y_valid), axis=0)

        final_model = DecisionTreeClassifier(
            criterion=str(best_params["criterion"]),
            max_depth=best_params["max_depth"],
            min_samples_split=int(best_params["min_samples_split"]),
            min_samples_leaf=int(best_params["min_samples_leaf"]),
            random_state=args.random_state,
        )
        final_model.fit(x_train_valid, y_train_valid)

        test_predictions = final_model.predict(x_test)
        test_accuracy = accuracy_score(y_test, test_predictions)
        test_f1_weighted = f1_score(y_test, test_predictions, average="weighted")

        row = {
            "dataset": key.label,
            "candidate_models": len(param_grid),
            "best_params": best_params,
            "best_validation_accuracy": float(best_val_accuracy),
            "test_accuracy": float(test_accuracy),
            "test_f1_weighted": float(test_f1_weighted),
        }
        best_rows.append(row)

        print(f"  best_params: {format_params(best_params)}")
        print(f"  validation_accuracy: {best_val_accuracy:.4f}")
        print(f"  test_accuracy: {test_accuracy:.4f}")
        print(f"  test_f1_weighted: {test_f1_weighted:.4f}")

    print("\n" + "=" * 72)
    print("OUTPUT PHASE: final summaries and report tables")
    print("=" * 72)
    print("\nFinished Section 2.1 experiments.")
    model_accuracy = {str(row["dataset"]): float(row["test_accuracy"]) for row in best_rows}
    print_table2_accuracy(
        dataset_labels,
        "DecisionTree",
        model_accuracy,
        args.table2_cache.resolve(),
    )
    model_f1 = {str(row["dataset"]): float(row["test_f1_weighted"]) for row in best_rows}
    print_table2_weighted_f1(
        dataset_labels,
        "DecisionTree",
        model_f1,
        args.table2_f1_cache.resolve(),
    )

if __name__ == "__main__":
    main()
