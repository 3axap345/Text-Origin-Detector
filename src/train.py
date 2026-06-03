import argparse
import json
import re
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers.models.auto.modeling_auto import AutoModelForSequenceClassification
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "dataset" / "dataset.xlsx"
DEFAULT_BASE_MODEL = PROJECT_ROOT / "models" / "base"
DEFAULT_OUTPUT_MODEL = PROJECT_ROOT / "models" / "improved"

AI_LABEL_ID = 0
HUMAN_LABEL_ID = 1


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return item


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(path):
    df = pd.read_excel(path)
    required_columns = {"Text", "Label"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    optional_columns = [column for column in ["Source_type", "domain"] if column in df.columns]
    df = df[["Text", "Label", *optional_columns]].copy()
    df["Text"] = df["Text"].astype(str).map(normalize_text)
    df = df[df["Text"] != ""]
    df["Label"] = df["Label"].astype(int)
    df = df[df["Label"].isin([AI_LABEL_ID, HUMAN_LABEL_ID])]

    conflicting = df.groupby("Text")["Label"].nunique()
    conflicting = conflicting[conflicting > 1]
    if not conflicting.empty:
        raise ValueError(
            "Dataset contains identical texts with different labels. "
            f"Resolve these rows before training. Conflicts: {len(conflicting)}"
        )

    before = len(df)
    df = df.drop_duplicates(subset=["Text"], keep="first")
    removed = before - len(df)
    if removed:
        print(f"Removed duplicate texts before split: {removed}")

    return df.reset_index(drop=True)


def normalize_text(text):
    return re.sub(r"\s+", " ", text).strip()


def stratify_values(df):
    if df["Label"].value_counts().min() < 2:
        return None

    if "domain" not in df.columns:
        return df["Label"]

    combined = df["Label"].astype(str) + "|" + df["domain"].astype(str)
    if combined.value_counts().min() >= 2:
        return combined
    return df["Label"]


def split_dataset(df, seed):
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=stratify_values(df),
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=stratify_values(temp_df),
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def evaluate(model, loader, device):
    model.eval()
    losses = []
    labels = []
    preds_argmax = []
    human_probs = []

    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            probs = torch.softmax(output.logits, dim=-1)

            losses.append(float(output.loss.detach().cpu()))
            labels.extend(batch["labels"].detach().cpu().tolist())
            preds_argmax.extend(torch.argmax(probs, dim=-1).detach().cpu().tolist())
            human_probs.extend(probs[:, HUMAN_LABEL_ID].detach().cpu().tolist())

    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "labels": labels,
        "preds_argmax": preds_argmax,
        "human_probs": human_probs,
    }


def best_threshold(labels, human_probs):
    best = {"threshold": 0.5, "macro_f1": -1.0, "accuracy": 0.0}
    for threshold in np.linspace(0.05, 0.95, 901):
        preds = [HUMAN_LABEL_ID if prob >= threshold else AI_LABEL_ID for prob in human_probs]
        macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
        accuracy = accuracy_score(labels, preds)
        if (macro_f1, accuracy) > (best["macro_f1"], best["accuracy"]):
            best = {
                "threshold": float(threshold),
                "macro_f1": float(macro_f1),
                "accuracy": float(accuracy),
            }
    return best


def metrics_for_threshold(labels, human_probs, threshold):
    preds = [HUMAN_LABEL_ID if prob >= threshold else AI_LABEL_ID for prob in human_probs]
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[AI_LABEL_ID, HUMAN_LABEL_ID]).tolist(),
        "classification_report": classification_report(
            labels,
            preds,
            labels=[AI_LABEL_ID, HUMAN_LABEL_ID],
            target_names=["AI", "Human"],
            digits=4,
            zero_division=0,
        ),
    }


def slice_metrics(df, labels, human_probs, threshold, columns):
    rows = []
    preds = np.array([HUMAN_LABEL_ID if prob >= threshold else AI_LABEL_ID for prob in human_probs])
    labels = np.array(labels)

    for column in columns:
        if column not in df.columns:
            continue
        for value, indexes in df.groupby(column).groups.items():
            indexes = list(indexes)
            if len(indexes) < 10:
                continue
            slice_labels = labels[indexes]
            slice_preds = preds[indexes]
            ai_count = int((slice_labels == AI_LABEL_ID).sum())
            human_count = int((slice_labels == HUMAN_LABEL_ID).sum())
            rows.append(
                {
                    "slice": column,
                    "value": str(value),
                    "support": len(indexes),
                    "ai_count": ai_count,
                    "human_count": human_count,
                    "accuracy": float(accuracy_score(slice_labels, slice_preds)),
                    "macro_f1": float(f1_score(slice_labels, slice_preds, average="macro", zero_division=0)),
                }
            )
    return sorted(rows, key=lambda row: (row["accuracy"], row["macro_f1"], -row["support"]))


def save_model(model, tokenizer, output_dir, threshold, metrics):
    output_dir.mkdir(parents=True, exist_ok=True)
    model.config.id2label = {AI_LABEL_ID: "AI", HUMAN_LABEL_ID: "Human"}
    model.config.label2id = {"AI": AI_LABEL_ID, "Human": HUMAN_LABEL_ID}
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    calibration = {
        "human_threshold": threshold,
        "ai_label_id": AI_LABEL_ID,
        "human_label_id": HUMAN_LABEL_ID,
        "metrics": metrics,
    }
    (output_dir / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_error_analysis(df, labels, human_probs, threshold, output_dir):
    preds = [HUMAN_LABEL_ID if prob >= threshold else AI_LABEL_ID for prob in human_probs]
    errors = df.copy()
    errors["true_label"] = labels
    errors["human_probability"] = human_probs
    errors["predicted_label"] = preds
    errors = errors[errors["true_label"] != errors["predicted_label"]]
    if errors.empty:
        return

    errors["margin_from_threshold"] = (errors["human_probability"] - threshold).abs()
    errors = errors.sort_values("margin_from_threshold")
    output_dir.mkdir(parents=True, exist_ok=True)
    errors.to_csv(output_dir / "test_errors.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the AI/Human text detector.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_MODEL)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--limit", type=int, default=0, help="Use a small sample for a smoke test.")
    parser.add_argument("--no-save", action="store_true", help="Run training/evaluation without saving a model.")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    print(f"Device: {device}")

    df = load_dataset(args.dataset)
    if args.limit:
        parts = []
        per_class = max(1, args.limit // 2)
        for label in [AI_LABEL_ID, HUMAN_LABEL_ID]:
            parts.append(df[df["Label"] == label].sample(min(per_class, (df["Label"] == label).sum()), random_state=args.seed))
        df = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)

    train_df, val_df, test_df = split_dataset(df, args.seed)
    print(f"Rows: train={len(train_df)}, validation={len(val_df)}, test={len(test_df)}")
    print("Label counts:")
    print(df["Label"].value_counts().sort_index().to_string())

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label={AI_LABEL_ID: "AI", HUMAN_LABEL_ID: "Human"},
        label2id={"AI": AI_LABEL_ID, "Human": HUMAN_LABEL_ID},
    )
    model.to(device)

    train_loader = DataLoader(
        TextDataset(train_df["Text"], train_df["Label"], tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TextDataset(val_df["Text"], val_df["Label"], tokenizer, args.max_length),
        batch_size=args.batch_size,
    )
    test_loader = DataLoader(
        TextDataset(test_df["Text"], test_df["Label"], tokenizer, args.max_length),
        batch_size=args.batch_size,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_state = None
    best_val = {"macro_f1": -1.0}

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_losses.append(float(output.loss.detach().cpu()))

            if step % 25 == 0 or step == len(train_loader):
                print(
                    f"Epoch {epoch}/{args.epochs} "
                    f"step {step}/{len(train_loader)} "
                    f"loss={np.mean(train_losses[-25:]):.4f}"
                )

        val_eval = evaluate(model, val_loader, device)
        threshold_info = best_threshold(val_eval["labels"], val_eval["human_probs"])
        print(
            f"Validation epoch {epoch}: "
            f"loss={val_eval['loss']:.4f}, "
            f"best_threshold={threshold_info['threshold']:.3f}, "
            f"macro_f1={threshold_info['macro_f1']:.4f}, "
            f"accuracy={threshold_info['accuracy']:.4f}"
        )

        if threshold_info["macro_f1"] > best_val["macro_f1"]:
            best_val = threshold_info
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    val_eval = evaluate(model, val_loader, device)
    threshold_info = best_threshold(val_eval["labels"], val_eval["human_probs"])
    threshold = threshold_info["threshold"]

    test_eval = evaluate(model, test_loader, device)
    test_metrics = metrics_for_threshold(test_eval["labels"], test_eval["human_probs"], threshold)
    val_metrics = metrics_for_threshold(val_eval["labels"], val_eval["human_probs"], threshold)
    test_slices = slice_metrics(
        test_df,
        test_eval["labels"],
        test_eval["human_probs"],
        threshold,
        columns=["domain", "Source_type"],
    )

    metrics = {
        "validation": val_metrics,
        "test": test_metrics,
        "test_slices": test_slices,
        "chosen_threshold": threshold,
        "dataset": str(args.dataset),
        "base_model": str(args.base_model),
    }

    if args.no_save:
        print("\nNo-save mode: model was not written to disk.")
    else:
        save_model(model, tokenizer, args.output_dir, threshold, metrics)
        save_error_analysis(test_df, test_eval["labels"], test_eval["human_probs"], threshold, args.output_dir)
        print("\nSaved improved model to:", args.output_dir)
    print(f"Chosen Human threshold: {threshold:.3f}")
    print("\nValidation report:")
    print(val_metrics["classification_report"])
    print("Validation confusion matrix [true AI/Human x pred AI/Human]:")
    print(np.array(val_metrics["confusion_matrix"]))
    print("\nTest report:")
    print(test_metrics["classification_report"])
    print("Test confusion matrix [true AI/Human x pred AI/Human]:")
    print(np.array(test_metrics["confusion_matrix"]))
    if test_slices:
        print("\nWeakest test slices:")
        for row in test_slices[:10]:
            print(
                f"{row['slice']}={row['value']} "
                f"support={row['support']} "
                f"ai={row['ai_count']} "
                f"human={row['human_count']} "
                f"accuracy={row['accuracy']:.4f} "
                f"macro_f1={row['macro_f1']:.4f}"
            )


if __name__ == "__main__":
    main()
