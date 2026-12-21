"""Evaluate an OpenPVSG object classifier on validation or test split."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, top_k_accuracy_score
from torch.utils.data import DataLoader

from laser.models.object_classifier import build_object_classifier
from laser.training.object_classification_dataset import OpenPVSGObjectCropDataset


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--annotation-file", default="pvsg.json")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", default="reports/object_classifier")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--min-object-area", type=int, default=32)
    p.add_argument("--phase", choices=["val", "test"], default="val")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    classes = checkpoint["classes"]
    dataset = OpenPVSGObjectCropDataset(args.dataset_dir, args.annotation_file, args.phase,
                                        min_object_area=args.min_object_area)
    if dataset.classes != classes:
        raise RuntimeError("Evaluation class vocabulary differs from checkpoint")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    model = build_object_classifier(checkpoint["architecture"], len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    y_true, y_pred, probs_all = [], [], []
    elapsed = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            logits = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_all.append(probs)
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(probs.argmax(1).tolist())
    truth, pred, probabilities = np.asarray(y_true), np.asarray(y_pred), np.concatenate(probs_all)
    present = sorted(set(truth.tolist()))
    report = {
        "architecture": checkpoint["architecture"], "phase": args.phase,
        "samples": int(len(truth)), "num_classes": len(classes),
        "accuracy": float(accuracy_score(truth, pred)),
        "top_5_accuracy": float(top_k_accuracy_score(
            truth, probabilities, k=min(5, len(classes)), labels=np.arange(len(classes)))),
        "model_inference_seconds": float(elapsed),
        "mean_model_latency_ms_per_crop": float(elapsed * 1000 / max(len(truth), 1)),
        "classification_report": classification_report(
            truth, pred, labels=present, target_names=[classes[i] for i in present],
            output_dict=True, zero_division=0),
        "confusion_matrix_labels": [classes[i] for i in present],
        "confusion_matrix": confusion_matrix(truth, pred, labels=present).tolist(),
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{checkpoint['architecture']}_{args.phase}_metrics.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "architecture", "phase", "samples", "num_classes", "accuracy",
        "top_5_accuracy", "mean_model_latency_ms_per_crop")}, indent=2))
    print(f"Full report: {path}")


if __name__ == "__main__":
    main()
