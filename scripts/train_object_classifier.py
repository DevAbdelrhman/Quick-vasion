"""Train the custom CNN and ResNet18 on OpenPVSG segmented object crops."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from laser.models.object_classifier import build_object_classifier
from laser.training.object_classification_dataset import OpenPVSGObjectCropDataset


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def epoch_pass(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        n = labels.size(0)
        loss_sum += loss.item() * n
        correct += (logits.argmax(1) == labels).sum().item()
        count += n
    return loss_sum / max(count, 1), correct / max(count, 1)


def train_model(architecture, args, train_set, train_loader, val_loader, device, out):
    model = build_object_classifier(architecture, len(train_set.classes),
                                    pretrained=(architecture == "resnet18" and not args.no_pretrained)).to(device)
    counts = np.bincount([sample[4] for sample in train_set.samples], minlength=len(train_set.classes))
    weights = np.zeros(len(counts), dtype=np.float32)
    present = counts > 0
    weights[present] = 1 / np.sqrt(counts[present].astype(np.float32))
    if present.any():
        weights[present] /= weights[present].mean()
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    best = float("inf")
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        tr_loss, tr_acc = epoch_pass(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc = epoch_pass(model, val_loader, loss_fn, device)
        scheduler.step(va_loss)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_accuracy": tr_acc,
                        "val_loss": va_loss, "val_accuracy": va_acc,
                        "seconds": time.time() - started})
        print(f"{architecture} {epoch}/{args.epochs}: train acc={tr_acc:.4f}, val acc={va_acc:.4f}")
        state = {"architecture": architecture, "model_state_dict": model.state_dict(),
                 "classes": train_set.classes, "class_to_idx": train_set.class_to_idx,
                 "image_size": args.image_size, "epoch": epoch, "val_accuracy": va_acc}
        torch.save(state, out / f"last_{architecture}.pth")
        if va_loss < best:
            best = va_loss
            epochs_without_improvement = 0
            torch.save(state, out / f"best_{architecture}.pth")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.early_stopping_patience:
            print(f"Early stopping {architecture}: validation loss did not improve for "
                  f"{args.early_stopping_patience} consecutive epochs.")
            break

    (out / f"history_{architecture}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    missing = [name for name, n in zip(train_set.classes, counts) if n == 0]
    if missing:
        print(f"{len(missing)} classes have no training samples: {missing}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", required=True, help="OpenPVSG root, e.g. data/openpvsg")
    p.add_argument("--annotation-file", default="pvsg.json")
    p.add_argument("--output-dir", default="checkpoints/object_classifier")
    p.add_argument("--architectures", nargs="+", choices=["custom_cnn", "resnet18"],
                   default=["custom_cnn", "resnet18"])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--early-stopping-patience", type=int, default=5,
                   help="Stop if validation loss does not improve for this many consecutive epochs")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--min-object-area", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    args = p.parse_args()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_set = OpenPVSGObjectCropDataset(args.dataset_dir, args.annotation_file, "train",
                                          args.image_size, args.min_object_area, seed=args.seed)
    val_set = OpenPVSGObjectCropDataset(args.dataset_dir, args.annotation_file, "val",
                                        args.image_size, args.min_object_area, seed=args.seed)
    if train_set.class_to_idx != val_set.class_to_idx:
        raise RuntimeError("Train and validation vocabularies differ")
    print(f"device={device}; classes={len(train_set.classes)}; train={len(train_set)}; val={len(val_set)}")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
    for architecture in args.architectures:
        seed_all(args.seed)
        train_model(architecture, args, train_set, train_loader, val_loader, device, out)
    (out / "classes.json").write_text(json.dumps(train_set.class_to_idx, ensure_ascii=False, indent=2),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
