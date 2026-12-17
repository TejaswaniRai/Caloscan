"""Generate static Food-101 validation charts and metrics in reports/food101."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from database import normalize_food_label
from dataset import load_food101_dataset
from inference import load_food_models_and_labels, preprocess_image


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "food101"


def select_balanced_indices(
    labels: np.ndarray, examples_per_class: int, seed: int
) -> np.ndarray:
    if examples_per_class <= 0:
        raise ValueError("examples_per_class must be positive")

    random = np.random.default_rng(seed)
    selected_indices = []
    for class_id in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_id)
        if class_indices.size < examples_per_class:
            raise ValueError(
                f"Class {class_id} has {class_indices.size} validation images; "
                f"{examples_per_class} requested"
            )
        selected_indices.extend(
            random.choice(class_indices, size=examples_per_class, replace=False)
        )
    return np.sort(np.asarray(selected_indices, dtype=np.int64))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_charts(
    output_dir: Path,
    labels: list[str],
    metrics: dict,
    confidence_values: np.ndarray,
) -> None:
    summary_names = ["Top-1 accuracy", "Top-5 accuracy", "Macro accuracy"]
    summary_values = [
        metrics["top1_accuracy"],
        metrics["top5_accuracy"],
        metrics["macro_accuracy"],
    ]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    bars = axis.bar(
        summary_names,
        summary_values,
        color=["#2878B5", "#55A868", "#C44E52"],
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Accuracy")
    axis.set_title(
        f"Food-101 validation accuracy ({metrics['example_count']:,} images)"
    )
    axis.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value:.0%}")
    )
    axis.bar_label(bars, labels=[f"{value:.1%}" for value in summary_values], padding=4)
    figure.tight_layout()
    figure.savefig(output_dir / "accuracy_summary.png", dpi=180)
    plt.close(figure)

    per_class = metrics["per_class"]
    ordered_classes = sorted(per_class, key=lambda row: row["accuracy"])
    figure, axis = plt.subplots(figsize=(10, 18))
    class_names = [row["class"].replace("_", " ") for row in ordered_classes]
    class_accuracy = [row["accuracy"] for row in ordered_classes]
    axis.barh(class_names, class_accuracy, color="#2878B5")
    axis.set_xlim(0, 1)
    axis.set_xlabel("Top-1 accuracy")
    axis.set_title("Per-class validation accuracy")
    axis.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value:.0%}")
    )
    axis.tick_params(axis="y", labelsize=6)
    figure.tight_layout()
    figure.savefig(output_dir / "per_class_accuracy.png", dpi=180)
    plt.close(figure)

    confusion = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    figure, axis = plt.subplots(figsize=(15, 13))
    image = axis.imshow(confusion, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Image count")
    tick_indices = np.arange(0, len(labels), 10)
    tick_labels = [labels[index].replace("_", " ") for index in tick_indices]
    axis.set_xticks(tick_indices, tick_labels, rotation=90)
    axis.set_yticks(tick_indices, tick_labels)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Food-101 validation confusion matrix")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    top_confusions = metrics["top_confusions"][:20]
    if top_confusions:
        figure, axis = plt.subplots(figsize=(10, 7))
        confusion_names = [
            f"{row['true_class'].replace('_', ' ')} → "
            f"{row['predicted_class'].replace('_', ' ')}"
            for row in reversed(top_confusions)
        ]
        confusion_counts = [row["count"] for row in reversed(top_confusions)]
        axis.barh(confusion_names, confusion_counts, color="#C44E52")
        axis.set_xlabel("Misclassified image count")
        axis.set_title("Most common Food-101 class confusions")
        figure.tight_layout()
        figure.savefig(output_dir / "top_confusions.png", dpi=180)
        plt.close(figure)

    calibration = metrics["calibration"]
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    if calibration:
        axis.plot(
            [row["mean_confidence"] for row in calibration],
            [row["accuracy"] for row in calibration],
            marker="o",
            color="#2878B5",
            label="Model",
        )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Mean top-class confidence")
    axis.set_ylabel("Observed accuracy")
    axis.set_title("Confidence calibration")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "confidence_calibration.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.hist(
        confidence_values,
        bins=np.linspace(0, 1, 11),
        color="#8172B2",
        edgecolor="white",
    )
    axis.set_xlim(0, 1)
    axis.set_xlabel("Top-class confidence")
    axis.set_ylabel("Image count")
    axis.set_title("Prediction confidence distribution")
    figure.tight_layout()
    figure.savefig(output_dir / "confidence_distribution.png", dpi=180)
    plt.close(figure)


def generate_report(
    examples_per_class: int = 25,
    batch_size: int = 16,
    seed: int = 42,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict:
    if examples_per_class <= 0:
        raise ValueError("examples_per_class must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    print("Loading the Food-101 validation split...")
    dataset = load_food101_dataset("validation")
    dataset_labels = dataset.features["label"].names
    labels_array = np.asarray(dataset["label"], dtype=np.int64)
    selected_indices = select_balanced_indices(
        labels_array, examples_per_class, seed
    )
    model, model_labels, _ = load_food_models_and_labels()

    normalized_model_labels = [normalize_food_label(label) for label in model_labels]
    normalized_dataset_labels = [
        normalize_food_label(label) for label in dataset_labels
    ]
    if normalized_model_labels != normalized_dataset_labels:
        raise ValueError("Model label order does not match Food-101 validation labels")

    confusion = np.zeros((len(model_labels), len(model_labels)), dtype=np.int64)
    all_confidences = []
    all_correct = []
    top1_correct = 0
    top5_correct = 0
    cross_entropy_total = 0.0
    example_count = len(selected_indices)
    batch_count = (example_count + batch_size - 1) // batch_size

    for batch_number, start in enumerate(
        range(0, example_count, batch_size), start=1
    ):
        end = min(start + batch_size, example_count)
        rows = [dataset[int(index)] for index in selected_indices[start:end]]
        image_batch = np.concatenate(
            [preprocess_image(row["image"], model) for row in rows],
            axis=0,
        )
        true_labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
        scores = np.asarray(model.predict(image_batch, verbose=0), dtype=np.float64)
        if scores.shape != (len(rows), len(model_labels)):
            raise ValueError(f"Unexpected model output shape: {scores.shape}")
        if not np.all(np.isfinite(scores)):
            raise ValueError("Model returned non-finite validation scores")

        row_sums = scores.sum(axis=1, keepdims=True)
        if np.any(scores < 0) or not np.allclose(row_sums, 1.0, atol=1e-3):
            scores = scores - scores.max(axis=1, keepdims=True)
            scores = np.exp(scores)
            scores /= scores.sum(axis=1, keepdims=True)

        predictions = np.argmax(scores, axis=1)
        top5_predictions = np.argpartition(scores, -5, axis=1)[:, -5:]
        batch_correct = predictions == true_labels
        top1_correct += int(np.sum(batch_correct))
        top5_correct += int(
            np.sum(np.any(top5_predictions == true_labels[:, None], axis=1))
        )
        cross_entropy_total += float(
            -np.log(
                np.clip(scores[np.arange(len(rows)), true_labels], 1e-12, 1.0)
            ).sum()
        )
        np.add.at(confusion, (true_labels, predictions), 1)
        all_confidences.extend(scores[np.arange(len(rows)), predictions].tolist())
        all_correct.extend(batch_correct.tolist())
        print(f"Evaluated batch {batch_number}/{batch_count}")

    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    class_correct = np.diag(confusion)
    class_accuracy = np.divide(
        class_correct,
        support,
        out=np.zeros(len(model_labels), dtype=float),
        where=support > 0,
    )
    class_precision = np.divide(
        class_correct,
        predicted_count,
        out=np.zeros(len(model_labels), dtype=float),
        where=predicted_count > 0,
    )
    class_f1 = np.divide(
        2 * class_precision * class_accuracy,
        class_precision + class_accuracy,
        out=np.zeros(len(model_labels), dtype=float),
        where=(class_precision + class_accuracy) > 0,
    )
    per_class = [
        {
            "class": model_labels[index],
            "accuracy": float(class_accuracy[index]),
            "precision": float(class_precision[index]),
            "recall": float(class_accuracy[index]),
            "f1_score": float(class_f1[index]),
            "correct": int(class_correct[index]),
            "total": int(support[index]),
        }
        for index in range(len(model_labels))
    ]

    confidence_values = np.asarray(all_confidences, dtype=np.float64)
    correct_values = np.asarray(all_correct, dtype=bool)
    bin_edges = np.linspace(0, 1, 11)
    calibration = []
    expected_calibration_error = 0.0
    for bin_index in range(10):
        lower, upper = bin_edges[bin_index], bin_edges[bin_index + 1]
        if bin_index == 9:
            in_bin = (confidence_values >= lower) & (confidence_values <= upper)
        else:
            in_bin = (confidence_values >= lower) & (confidence_values < upper)
        if not np.any(in_bin):
            continue
        bin_accuracy = float(np.mean(correct_values[in_bin]))
        calibration.append(
            {
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "mean_confidence": float(np.mean(confidence_values[in_bin])),
                "count": int(np.sum(in_bin)),
                "accuracy": bin_accuracy,
            }
        )
        expected_calibration_error += (
            float(np.sum(in_bin))
            / example_count
            * abs(
                bin_accuracy
                - float(np.mean(confidence_values[in_bin]))
            )
        )

    off_diagonal = confusion.copy()
    np.fill_diagonal(off_diagonal, 0)
    true_indices, predicted_indices = np.nonzero(off_diagonal)
    top_confusions = sorted(
        [
            {
                "true_class": model_labels[true_index],
                "predicted_class": model_labels[predicted_index],
                "count": int(off_diagonal[true_index, predicted_index]),
            }
            for true_index, predicted_index in zip(true_indices, predicted_indices)
        ],
        key=lambda row: row["count"],
        reverse=True,
    )
    metrics = {
        "dataset": "ethz/food101",
        "split": "validation",
        "seed": seed,
        "examples_per_class": examples_per_class,
        "example_count": example_count,
        "top1_accuracy": top1_correct / example_count,
        "top5_accuracy": top5_correct / example_count,
        "macro_accuracy": float(np.mean(class_accuracy)),
        "macro_precision": float(np.mean(class_precision)),
        "macro_recall": float(np.mean(class_accuracy)),
        "macro_f1_score": float(np.mean(class_f1)),
        "cross_entropy": cross_entropy_total / example_count,
        "expected_calibration_error": expected_calibration_error,
        "per_class": per_class,
        "top_confusions": top_confusions,
        "confusion_matrix": confusion.tolist(),
        "calibration": calibration,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    _write_csv(output_dir / "per_class_metrics.csv", list(per_class[0]), per_class)
    _write_csv(
        output_dir / "top_confusions.csv",
        ["true_class", "predicted_class", "count"],
        top_confusions,
    )
    _save_charts(output_dir, model_labels, metrics, confidence_values)
    print(f"Reports saved to: {output_dir}")
    print(
        f"Top-1 accuracy: {metrics['top1_accuracy']:.1%}; "
        f"Top-5 accuracy: {metrics['top5_accuracy']:.1%}; "
        f"macro F1: {metrics['macro_f1_score']:.1%}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Food-101 and save charts and metrics to disk."
    )
    parser.add_argument(
        "--examples-per-class",
        type=int,
        default=25,
        help="Validation images per class; 250 uses the full validation split.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args()
    generate_report(
        examples_per_class=arguments.examples_per_class,
        batch_size=arguments.batch_size,
        seed=arguments.seed,
        output_dir=arguments.output_dir,
    )


if __name__ == "__main__":
    main()
