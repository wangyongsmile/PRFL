from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from .data import IndexedDataset


@dataclass
class EvaluationResult:
    accuracy: float
    macro_f1: float
    asr: float
    class_recall: list[float]


def evaluate_model(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_classes: int,
    attack_type: str,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> EvaluationResult:
    model.eval()
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(0, int(num_workers)),
        pin_memory=bool(pin_memory),
        persistent_workers=False,
    )
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=pin_memory))
            pred = logits.argmax(dim=1).cpu().numpy()
            all_pred.append(pred)
            all_true.append(labels.numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    accuracy = float((y_true == y_pred).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    recall = np.divide(np.diag(cm), cm.sum(axis=1), out=np.zeros(num_classes, dtype=float), where=cm.sum(axis=1) > 0)
    if attack_type == "targeted_label_flip":
        targets = (num_classes - 1) - y_true
        asr = float((y_pred == targets).mean())
    else:
        asr = float((y_pred != y_true).mean())
    return EvaluationResult(accuracy, macro_f1, asr, recall.tolist())


def evaluate_client_holdouts(
    model: torch.nn.Module,
    dataset: Dataset,
    groups: dict[int, np.ndarray],
    device: torch.device,
    batch_size: int,
    max_clients: int,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[list[float], float]:
    valid_clients = [i for i, idxs in groups.items() if len(idxs) > 0]
    if not valid_clients:
        return [], float("nan")
    rng = np.random.default_rng(seed)
    if max_clients > 0 and len(valid_clients) > max_clients:
        valid_clients = rng.choice(valid_clients, max_clients, replace=False).tolist()
    accuracies: list[float] = []
    model.eval()
    with torch.inference_mode():
        for client in valid_clients:
            loader = DataLoader(
                IndexedDataset(dataset, groups[client]),
                batch_size=batch_size,
                shuffle=False,
                num_workers=max(0, int(num_workers)),
                pin_memory=bool(pin_memory),
                persistent_workers=False,
            )
            correct, total = 0, 0
            for images, labels in loader:
                pred = model(images.to(device, non_blocking=pin_memory)).argmax(dim=1).cpu()
                correct += int((pred == labels).sum().item())
                total += len(labels)
            if total:
                accuracies.append(correct / total)
    if not accuracies:
        return [], float("nan")
    cutoff = max(1, int(np.ceil(0.1 * len(accuracies))))
    worst_decile = float(np.mean(np.sort(accuracies)[:cutoff]))
    return accuracies, worst_decile
