"""Train a DistilBERT/BERT sentiment classifier from a CSV dataset."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


REQUIRED_COLUMNS = {"text", "label"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a DistilBERT/BERT sentiment classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-path",
        "--data",
        dest="data_path",
        default="data/sample_sentiment.csv",
        help="CSV path with text,label columns.",
    )
    parser.add_argument(
        "--model-name",
        "--model_name",
        dest="model_name",
        default="distilbert-base-uncased",
        help="Hugging Face checkpoint. Use bert-base-uncased for full BERT.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        "--output",
        dest="output_dir",
        default="models/sentiment_model",
        help="Directory where the trained model will be saved.",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=3.0,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=8,
        help="Per-device train and eval batch size.",
    )
    parser.add_argument(
        "--learning-rate",
        "--learning_rate",
        dest="learning_rate",
        type=float,
        default=2e-5,
        help="Optimizer learning rate.",
    )
    parser.add_argument(
        "--max-length",
        "--max_length",
        dest="max_length",
        type=int,
        default=128,
        help="Maximum tokenized sequence length.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of examples held out for evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/eval splitting and training.",
    )
    return parser.parse_args()


def load_dataset_csv(data_path: str | Path) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    data = data[["text", "label"]].dropna()
    data["text"] = data["text"].astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.strip()
    data = data[(data["text"] != "") & (data["label"] != "")]

    if len(data) < 2:
        raise ValueError("Training requires at least two non-empty examples.")
    if data["label"].nunique() < 2:
        raise ValueError("Training requires at least two distinct labels.")

    return data.reset_index(drop=True)


def split_dataframe(
    data: pd.DataFrame,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    label_counts = data["label"].value_counts()
    test_count = max(1, int(round(len(data) * test_size)))
    can_stratify = (
        label_counts.min() >= 2
        and test_count >= data["label"].nunique()
        and len(data) - test_count >= data["label"].nunique()
    )

    train_df, eval_df = train_test_split(
        data,
        test_size=test_size,
        random_state=seed,
        stratify=data["label"] if can_stratify else None,
    )
    return train_df.reset_index(drop=True), eval_df.reset_index(drop=True)


def build_training_arguments(
    output_dir: str,
    epochs: float,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> TrainingArguments:
    kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "num_train_epochs": epochs,
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "logging_steps": 10,
        "report_to": "none",
        "seed": seed,
    }

    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return TrainingArguments(**kwargs)


def compute_metrics(eval_prediction: Any) -> dict[str, float]:
    logits = (
        eval_prediction.predictions
        if hasattr(eval_prediction, "predictions")
        else eval_prediction[0]
    )
    labels = (
        eval_prediction.label_ids
        if hasattr(eval_prediction, "label_ids")
        else eval_prediction[1]
    )
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, average="weighted", zero_division=0),
        "recall": recall_score(labels, predictions, average="weighted", zero_division=0),
        "weighted_f1": f1_score(labels, predictions, average="weighted", zero_division=0),
    }


def build_metrics_report(
    eval_prediction: Any,
    labels: list[str],
    eval_metrics: dict[str, Any],
) -> dict[str, Any]:
    predictions = np.argmax(eval_prediction.predictions, axis=-1)
    true_labels = eval_prediction.label_ids

    return {
        "accuracy": float(accuracy_score(true_labels, predictions)),
        "precision": float(
            precision_score(true_labels, predictions, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(true_labels, predictions, average="weighted", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(true_labels, predictions, average="weighted", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            true_labels,
            predictions,
            labels=list(range(len(labels))),
        ).tolist(),
        "labels": labels,
        "trainer_metrics": _json_safe_metrics(eval_metrics),
    }


def _json_safe_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    safe_metrics: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, np.generic):
            safe_metrics[key] = value.item()
        elif isinstance(value, np.ndarray):
            safe_metrics[key] = value.tolist()
        else:
            safe_metrics[key] = value
    return safe_metrics


def train(args: argparse.Namespace) -> dict[str, Any]:
    data = load_dataset_csv(args.data_path)

    label_encoder = LabelEncoder()
    data["labels"] = label_encoder.fit_transform(data["label"])
    labels = list(label_encoder.classes_)
    id2label = {index: label for index, label in enumerate(labels)}
    label2id = {label: index for index, label in id2label.items()}

    train_df, eval_df = split_dataframe(data, args.test_size, args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    train_dataset = Dataset.from_pandas(train_df[["text", "labels"]], preserve_index=False)
    eval_dataset = Dataset.from_pandas(eval_df[["text", "labels"]], preserve_index=False)

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    train_dataset = train_dataset.map(tokenize_batch, batched=True).remove_columns(["text"])
    eval_dataset = eval_dataset.map(tokenize_batch, batched=True).remove_columns(["text"])

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": build_training_arguments(
            args.output_dir,
            args.epochs,
            args.batch_size,
            args.learning_rate,
            args.seed,
        ),
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
        "compute_metrics": compute_metrics,
    }
    trainer_signature = inspect.signature(Trainer.__init__)
    if "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    trainer.train()
    metrics = trainer.evaluate()
    eval_prediction = trainer.predict(eval_dataset)
    metrics_report = build_metrics_report(eval_prediction, labels, metrics)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    with (output_dir / "label_mapping.json").open("w", encoding="utf-8") as mapping_file:
        json.dump({"id2label": id2label, "label2id": label2id}, mapping_file, indent=2)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics_report, metrics_file, indent=2)

    return metrics_report


def main() -> None:
    args = parse_args()
    metrics = train(args)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
