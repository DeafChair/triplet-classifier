import csv
import json
import os
import random
import shutil
import time
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.transforms import functional as TF

from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from .config_utils import get_config
from .dataset_split import (
    assert_no_night_leakage,
    observing_night_from_path,
    split_samples_by_observing_night,
)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

def build_model(arch="resnet18", num_classes=2, pretrained=True):
    arch = str(arch).lower()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"不支持的模型架构: {arch}")
    return model


# -----------------------------------------------------------------------------
# Dataset and validation
# -----------------------------------------------------------------------------

def scan_valid_samples(root_dir, bad_csv_path, num_classes=2, class_names=None):
    """训练前一次性检查图片，坏文件直接排除，不再制造带标签的全零图。

    二分类兼容旧数据目录 negative/positive；多分类读 class_names 指定目录
    （如 sn/var/asteroid/bogus），缺失目录按 0 样本处理。
    """
    valid = []
    bad = []

    if class_names:
        label_dirs = [str(name).strip() for name in class_names]
    elif num_classes <= 2:
        label_dirs = ["negative", "positive"]
    else:
        label_dirs = [f"class{index}" for index in range(num_classes)]

    for label, label_name in enumerate(label_dirs):
        folder = Path(root_dir) / label_name
        if folder.is_dir():
            search_folders = [folder]
        elif num_classes > 2:
            # 按天归档布局：root/<day>/<class>/（与 NEXT MHP/dataset_auto 一致）
            day_dirs = sorted(
                p for p in Path(root_dir).iterdir()
                if p.is_dir() and not p.name.startswith(".")
            )
            search_folders = [
                p / label_name for p in day_dirs if (p / label_name).is_dir()
            ]
            if not search_folders:
                print(f"[WARN] 未找到类别目录（扁平或按天）: {label_name}（该类样本数为 0）")
                continue
        else:
            if num_classes > 2:
                print(f"[WARN] 缺少类别目录: {folder}（该类样本数为 0）")
                continue
            raise FileNotFoundError(f"缺少数据目录: {folder}")

        for search_folder in search_folders:
            for path in sorted(search_folder.iterdir(), key=lambda p: p.name.lower()):
                if path.suffix.lower() != ".png":
                    continue
                try:
                    with Image.open(path) as im:
                        im.load()
                        width, height = im.size
                        if width < 240 or height < 80:
                            raise ValueError(f"尺寸 {width}x{height}，要求至少 240x80")
                        im.convert("L")
                    valid.append((str(path), label))
                except Exception as exc:
                    bad.append((str(path), label_name, type(exc).__name__, str(exc)))

    bad_csv_path = Path(bad_csv_path)
    bad_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with bad_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "class", "error_type", "error"])
        writer.writerows(bad)

    counts = [sum(label == index for _, label in valid) for index in range(num_classes)]
    count_text = " | ".join(
        f"{label_dirs[index]}={counts[index]}" for index in range(num_classes)
    )
    print(f"[DATA] 有效图片: {len(valid)} | {count_text} | 坏图={len(bad)}")
    print(f"[DATA] 坏图清单: {bad_csv_path}")

    if not valid:
        raise RuntimeError("没有找到有效 PNG 数据")
    if num_classes <= 2:
        if counts[0] < 3 or counts[1] < 3:
            raise RuntimeError("negative 和 positive 各至少需要 3 张有效图片，才能划分 train/val/test")
    else:
        present = [index for index, count in enumerate(counts) if count > 0]
        if len(present) < 2:
            raise RuntimeError("多分类至少需要两个类别有样本，才能划分 train/val/test")

    return valid


def split_samples_stratified(samples, val_ratio, test_ratio, seed):
    """Legacy per-image random split; requires explicit config opt-in."""
    labels = [label for _, label in samples]
    counts = Counter(labels)
    if min(counts.values()) < 2:
        print(f"[WARN] 有类别样本数 <2（{dict(counts)}），回退随机切分（不分层）")
        rng = random.Random(seed)
        shuffled = list(samples)
        rng.shuffle(shuffled)
        n_test = max(1, int(round(len(shuffled) * test_ratio)))
        test = shuffled[:n_test]
        rest = shuffled[n_test:]
        n_val = max(1, int(round(len(rest) * (val_ratio / (1.0 - test_ratio)))))
        return rest[n_val:], rest[:n_val], test

    train_val, test = train_test_split(
        samples,
        test_size=test_ratio,
        random_state=seed,
        stratify=labels,
    )

    val_fraction_of_train_val = val_ratio / (1.0 - test_ratio)
    train_val_labels = [label for _, label in train_val]
    train, val = train_test_split(
        train_val,
        test_size=val_fraction_of_train_val,
        random_state=seed,
        stratify=train_val_labels,
    )

    return list(train), list(val), list(test)


def save_split_manifest(train_samples, val_samples, test_samples, path, class_names=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "observing_night", "path", "label", "class"])
        for split_name, samples in (
            ("train", train_samples),
            ("val", val_samples),
            ("test", test_samples),
        ):
            for sample_path, label in samples:
                class_name = (
                    str(class_names[label])
                    if class_names and 0 <= label < len(class_names)
                    else ("positive" if label else "negative")
                )
                writer.writerow(
                    [
                        split_name,
                        observing_night_from_path(sample_path) or "",
                        sample_path,
                        label,
                        class_name,
                    ]
                )
    print(f"[DATA] 固定切分清单: {path}")


class TripletPNGDset(Dataset):
    def __init__(
        self,
        samples,
        split,
        resize,
        channel_order,
        mean,
        std,
        augmentation,
    ):
        self.samples = samples
        self.split = split
        self.resize = int(resize)
        self.channel_order = tuple(int(v) for v in channel_order)
        self.augmentation = augmentation

        self.part_tf = transforms.Compose(
            [
                transforms.Resize((self.resize, self.resize)),
                transforms.ToTensor(),
            ]
        )
        self.normalize3 = transforms.Normalize(list(mean), list(std))

    def __len__(self):
        return len(self.samples)

    def _read_triplet(self, path):
        # 文件在启动时已检查。这里若再次失败，应明确报错，不能伪造全零样本。
        try:
            with Image.open(path) as im:
                im = im.convert("L")
                width, height = im.size
                if width < 240 or height < 80:
                    raise ValueError(f"尺寸 {width}x{height}，要求至少 240x80")
                parts = [
                    im.crop((0, 0, 80, 80)).copy(),
                    im.crop((80, 0, 160, 80)).copy(),
                    im.crop((160, 0, 240, 80)).copy(),
                ]
        except Exception as exc:
            raise RuntimeError(f"训练期间读取图片失败: {path}: {exc}") from exc

        return [parts[i] for i in self.channel_order]

    @staticmethod
    def _range_or_none(value):
        if value is False or value is None:
            return None
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return float(value[0]), float(value[1])
        raise ValueError(f"增强范围应为 [min,max] 或 false/null，当前为: {value}")

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        parts = self._read_triplet(path)
        x = torch.cat([self.part_tf(part) for part in parts], dim=0)

        if self.split == "train":
            if bool(self.augmentation.get("hflip", False)) and random.random() < 0.5:
                x = TF.hflip(x)
            if bool(self.augmentation.get("vflip", False)) and random.random() < 0.5:
                x = TF.vflip(x)
            if bool(self.augmentation.get("rotation", False)):
                k = random.randint(0, 3)
                if k:
                    x = torch.rot90(x, k, dims=[1, 2])

            brightness = self._range_or_none(self.augmentation.get("brightness"))
            if brightness is not None:
                x = TF.adjust_brightness(x, random.uniform(*brightness))

            contrast = self._range_or_none(self.augmentation.get("contrast"))
            if contrast is not None:
                x = TF.adjust_contrast(x, random.uniform(*contrast))

        x = self.normalize3(x)
        return x, torch.tensor(label, dtype=torch.long)


# -----------------------------------------------------------------------------
# Loss, optimizer and scheduler
# -----------------------------------------------------------------------------

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer(
            "alpha",
            None if alpha is None else torch.tensor(alpha, dtype=torch.float32),
        )

    def forward(self, logits, targets):
        logp = torch.log_softmax(logits, dim=1)
        p = torch.softmax(logits, dim=1)
        target_col = targets.view(-1, 1)
        logp_t = logp.gather(1, target_col).squeeze(1)
        p_t = p.gather(1, target_col).squeeze(1)
        loss = -((1.0 - p_t) ** self.gamma) * logp_t
        if self.alpha is not None:
            loss = self.alpha.gather(0, targets) * loss
        return loss.mean()


def auto_class_alpha(train_labels, num_classes=2):
    counts = [train_labels.count(index) for index in range(num_classes)]
    total = sum(counts)
    return [total / (num_classes * max(count, 1)) for count in counts]


def build_criterion(config, train_labels, sampler_enabled, device, num_classes=2):
    loss_type = str(config["loss"]["type"]).lower()
    gamma = float(config["loss"]["gamma"])
    configured_alpha = config["loss"].get("alpha")

    # 核心修复：Sampler 与 Loss 不能同时做类别平衡。
    if sampler_enabled:
        alpha = None
        if configured_alpha is not None:
            print("[WARN] sampler 已启用，忽略 loss.alpha，避免采样与损失双重加权")
    else:
        if configured_alpha is None:
            alpha = auto_class_alpha(train_labels, num_classes=num_classes)
            print(f"[LOSS] sampler 关闭，自动类别 alpha={alpha}")
        else:
            if not isinstance(configured_alpha, (list, tuple)) or len(configured_alpha) != num_classes:
                raise ValueError(f"loss.alpha 必须为 null 或长度为 {num_classes} 的列表")
            alpha = [float(v) for v in configured_alpha]

    if loss_type == "focal":
        criterion = FocalLoss(gamma=gamma, alpha=alpha)
        print(f"[LOSS] FocalLoss gamma={gamma}, alpha={alpha}")
    else:
        weight = None if alpha is None else torch.tensor(alpha, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weight)
        print(f"[LOSS] CrossEntropyLoss weight={alpha}")

    return criterion.to(device)


def build_optimizer(config, model):
    opt_type = str(config["optimizer"]["type"]).lower()
    lr = float(config["training"]["learning_rate"])
    weight_decay = float(config["training"]["weight_decay"])

    if opt_type == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_type == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_type == "sgd":
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"不支持的 optimizer.type: {config['optimizer']['type']}")


def build_scheduler(config, optimizer):
    scheduler_type = str(config["scheduler"]["type"]).lower()
    if scheduler_type in {"none", "null", "off", "false"}:
        return None
    if scheduler_type == "reducelronplateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(config["scheduler"]["mode"]),
            factor=float(config["scheduler"]["factor"]),
            patience=int(config["scheduler"]["patience"]),
        )
    if scheduler_type == "cosineannealinglr":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(config["training"]["epochs"])),
        )
    raise ValueError(f"不支持的 scheduler.type: {config['scheduler']['type']}")


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def confusion_from_threshold(probs, labels, threshold):
    preds = (probs >= threshold).astype(np.int32)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    return tn, fp, fn, tp


def prf_fbeta(tn, fp, fn, tp, beta=2.0):
    eps = 1e-12
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    fbeta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return precision, recall, f1, fbeta


def find_threshold_target_recall(probs, labels, target_recall=0.98, beta=2.0):
    thresholds = np.unique(probs)
    if len(thresholds) == 0:
        return {"t": 0.5, "p": 0.0, "r": 0.0, "f1": 0.0, "f2": 0.0, "cm": (0, 0, 0, 0)}

    candidates = []
    fallback = None
    for threshold in np.sort(thresholds)[::-1]:
        tn, fp, fn, tp = confusion_from_threshold(probs, labels, threshold)
        precision, recall, f1, fbeta = prf_fbeta(tn, fp, fn, tp, beta=beta)
        result = {
            "t": float(threshold),
            "p": float(precision),
            "r": float(recall),
            "f1": float(f1),
            "f2": float(fbeta),
            "cm": (tn, fp, fn, tp),
        }
        if fallback is None or recall > fallback["r"] or (
            abs(recall - fallback["r"]) < 1e-12 and fbeta > fallback["f2"]
        ):
            fallback = result
        if recall + 1e-12 >= target_recall:
            candidates.append(result)

    return max(candidates, key=lambda item: item["f2"]) if candidates else fallback


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_probs = []
    all_labels = []
    all_paths = []

    for batch in loader:
        x, labels, paths = batch
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
        all_paths.extend(paths)

    if not all_probs:
        raise RuntimeError("评估 DataLoader 为空")

    return np.concatenate(all_probs), np.concatenate(all_labels), all_paths


class DatasetWithPath(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, label = self.dataset[index]
        path = self.dataset.samples[index][0]
        return x, label, path


@torch.no_grad()
def evaluate_validation(model, loader, device, target_recall, beta, real_class_ids=None):
    probs, labels, _ = collect_predictions(model, loader, device)
    if probs.ndim == 1:
        real_score = probs
        real_label = labels.astype(np.int32)
    else:
        ids = (
            real_class_ids
            if real_class_ids is not None
            else ([1] if probs.shape[1] <= 2 else list(range(min(3, probs.shape[1]))))
        )
        real_score = probs[:, ids].sum(axis=1)
        real_label = np.isin(labels, ids).astype(np.int32)
    pr_auc = float(average_precision_score(real_label, real_score))
    selected = find_threshold_target_recall(real_score, real_label, target_recall, beta)
    return {"pr_auc": pr_auc, "tR": selected}


@torch.no_grad()
def evaluate_fixed_threshold(
    model,
    loader,
    device,
    threshold,
    beta,
    real_class_ids=None,
    class_names=None,
):
    probs, labels, paths = collect_predictions(model, loader, device)
    if probs.ndim == 1:
        real_score = probs
        real_label = labels.astype(np.int32)
        pred_classes = None
    else:
        ids = (
            real_class_ids
            if real_class_ids is not None
            else ([1] if probs.shape[1] <= 2 else list(range(min(3, probs.shape[1]))))
        )
        real_score = probs[:, ids].sum(axis=1)
        real_label = np.isin(labels, ids).astype(np.int32)
        pred_classes = probs.argmax(axis=1)
    tn, fp, fn, tp = confusion_from_threshold(real_score, real_label, threshold)
    precision, recall, f1, fbeta = prf_fbeta(tn, fp, fn, tp, beta)
    pr_auc = float(average_precision_score(real_label, real_score))
    preds = (real_score >= threshold).astype(np.int32)
    metrics = {
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(fbeta),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "negative_count": int((labels == 0).sum()),
        "positive_count": int((labels == 1).sum()),
        "class_counts": (
            {
                str(class_names[index]): int((labels == index).sum())
                for index in range(len(class_names))
            }
            if class_names
            else {
                "negative": int((labels == 0).sum()),
                "positive": int((labels == 1).sum()),
            }
        ),
        "class_names": list(class_names) if class_names else None,
    }
    return metrics, paths, labels, real_score, preds, pred_classes, probs


# -----------------------------------------------------------------------------
# Runtime helpers
# -----------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(requested):
    requested = str(requested).lower()
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"配置要求设备 {requested}，但当前 CUDA 不可用")
    return torch.device(requested)


def create_grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(enabled):
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast(device_type="cuda", enabled=True)
    except TypeError:
        return torch.cuda.amp.autocast(enabled=True)


def to_python_native(obj):
    if isinstance(obj, dict):
        return {str(key): to_python_native(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python_native(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def create_loader(dataset, config, *, sampler=None, shuffle=False):
    num_workers = int(config["system"]["num_workers"])
    persistent_workers = bool(config["system"]["persistent_workers"]) and num_workers > 0
    pin_memory = bool(config["system"]["pin_memory"]) and torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(int(config["training"]["seed"]))

    return DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )


def build_train_sampler(config, train_labels, num_classes=2):
    if not bool(config["sampler"]["enabled"]):
        print("[SAMPLER] 已关闭，训练集使用普通 shuffle")
        return None

    counts = [train_labels.count(index) for index in range(num_classes)]
    class_weights = [1.0 / max(counts[index], 1) for index in range(num_classes)]
    sample_weights = torch.tensor([class_weights[label] for label in train_labels], dtype=torch.double)

    multiplier = float(config["sampler"]["num_samples_multiplier"])
    num_samples = max(1, int(round(len(train_labels) * multiplier)))
    replacement = bool(config["sampler"]["replacement"])
    if not replacement:
        num_samples = min(num_samples, len(train_labels))

    print(
        f"[SAMPLER] WeightedRandomSampler enabled | replacement={replacement} | "
        f"num_samples={num_samples}（训练集={len(train_labels)}，倍率={multiplier}）| "
        f"class_counts={dict(enumerate(counts))}"
    )
    print("[SAMPLER] 注意：它控制总抽样数，不保证单个样本最多出现固定次数")
    return WeightedRandomSampler(sample_weights, num_samples=num_samples, replacement=replacement)


def metric_for_name(name, val_metrics, f2_avg):
    name = str(name).lower()
    if name == "f2_avg":
        return float(f2_avg)
    if name == "f2":
        return float(val_metrics["tR"]["f2"])
    if name == "recall":
        return float(val_metrics["tR"]["r"])
    if name == "pr_auc":
        return float(val_metrics["pr_auc"])
    raise ValueError(f"不支持的监控指标: {name}")


def save_test_outputs(
    run_dir,
    metrics,
    paths,
    labels,
    probs,
    preds,
    pred_classes=None,
    class_names=None,
):
    metrics_path = Path(run_dir) / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(to_python_native(metrics), f, ensure_ascii=False, indent=2)

    prediction_path = Path(run_dir) / "test_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "prob_positive", "prediction", "correct", "pred_class"])
        for index, (path, label, prob, pred) in enumerate(zip(paths, labels, probs, preds)):
            if pred_classes is not None and class_names and 0 <= int(pred_classes[index]) < len(class_names):
                pred_name = str(class_names[int(pred_classes[index])])
            else:
                pred_name = "positive" if int(pred) else "negative"
            writer.writerow([path, int(label), float(prob), int(pred), int(label == pred), pred_name])

    print(f"[TEST] 指标: {metrics_path}")
    print(f"[TEST] 逐样本预测: {prediction_path}")


def maybe_create_tensorboard_writer(config, run_dir):
    if not bool(config["logging"]["tensorboard"]):
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(Path(run_dir) / "tensorboard"))
        print(f"[LOG] TensorBoard: {Path(run_dir) / 'tensorboard'}")
        return writer
    except Exception as exc:
        print(f"[WARN] TensorBoard 不可用，继续训练: {exc}")
        return None


def save_curve_plot(history, run_dir):
    csv_path = Path(run_dir) / "training_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    try:
        import matplotlib.pyplot as plt

        epochs = [row["epoch"] for row in history]
        for metric in ("train_loss", "val_pr_auc", "val_recall", "val_precision", "val_f2"):
            plt.figure()
            plt.plot(epochs, [row[metric] for row in history])
            plt.xlabel("Epoch")
            plt.ylabel(metric)
            plt.tight_layout()
            plt.savefig(Path(run_dir) / f"{metric}.png", dpi=150)
            plt.close()
    except Exception as exc:
        print(f"[WARN] 曲线 PNG 保存失败，但 CSV 已保存: {exc}")


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

def main():
    config = get_config()
    seed = int(config["training"]["seed"])
    set_seed(seed)

    device = resolve_device(config["system"]["device"])
    use_amp = bool(config["system"]["mixed_precision"]) and device.type == "cuda"
    print(f"Using device: {device} | mixed_precision={use_amp}")

    num_classes = max(2, int(config["model"].get("num_classes") or 2))
    class_names = config["model"].get("class_names") or None
    if class_names:
        class_names = [str(name).strip() for name in class_names]
        real_class_ids = [
            index for index, name in enumerate(class_names)
            if name.lower() in {"sn", "var", "asteroid"}
        ]
    elif num_classes <= 2:
        real_class_ids = [1]
    else:
        real_class_ids = list(range(2 if num_classes == 3 else min(3, num_classes)))

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(config["logging"]["log_dir"]) / f"run_{run_stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1) 先排除坏图，再进行切分。
    samples = scan_valid_samples(
        config["data"]["root_dir"],
        run_dir / "bad_samples.csv",
        num_classes=num_classes,
        class_names=class_names,
    )
    split_strategy = str(config["data"].get("split_strategy") or "observing_night")
    if split_strategy == "observing_night":
        train_samples, val_samples, test_samples = split_samples_by_observing_night(
            samples,
            val_ratio=float(config["data"]["val_ratio"]),
            test_ratio=float(config["data"]["test_ratio"]),
            seed=seed,
        )
        assert_no_night_leakage(train_samples, val_samples, test_samples)
    else:
        train_samples, val_samples, test_samples = split_samples_stratified(
            samples,
            val_ratio=float(config["data"]["val_ratio"]),
            test_ratio=float(config["data"]["test_ratio"]),
            seed=seed,
        )
        print(
            "[WARN] data.split_strategy=stratified_random explicitly allows "
            "same-night leakage; do not use it for production metrics"
        )
    save_split_manifest(
        train_samples, val_samples, test_samples, run_dir / "split_manifest.csv",
        class_names=class_names,
    )

    def count_classes(items):
        labels = [label for _, label in items]
        return tuple(labels.count(index) for index in range(num_classes))

    print(f"Train: total={len(train_samples)}, classes={count_classes(train_samples)}")
    print(f"Val  : total={len(val_samples)}, classes={count_classes(val_samples)}")
    print(f"Test : total={len(test_samples)}, classes={count_classes(test_samples)}")

    dataset_kwargs = {
        "resize": config["data"]["resize"],
        "channel_order": config["data"]["channel_order"],
        "mean": config["data"]["mean"],
        "std": config["data"]["std"],
        "augmentation": config["augmentation"],
    }
    train_set = TripletPNGDset(train_samples, "train", **dataset_kwargs)
    val_set = DatasetWithPath(TripletPNGDset(val_samples, "val", **dataset_kwargs))
    test_set = DatasetWithPath(TripletPNGDset(test_samples, "test", **dataset_kwargs))

    train_labels = [label for _, label in train_samples]
    sampler = build_train_sampler(config, train_labels, num_classes=num_classes)
    train_loader = create_loader(train_set, config, sampler=sampler, shuffle=sampler is None)
    val_loader = create_loader(val_set, config, shuffle=False)
    test_loader = create_loader(test_set, config, shuffle=False)

    print(f"[MODEL] {config['model']['arch']} pretrained={config['model']['pretrained']}")
    model = build_model(
        arch=config["model"]["arch"],
        num_classes=int(config["model"]["num_classes"]),
        pretrained=bool(config["model"]["pretrained"]),
    ).to(device)

    criterion = build_criterion(
        config, train_labels, sampler is not None, device, num_classes=num_classes
    )
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer)
    scaler = create_grad_scaler(use_amp)
    tb_writer = maybe_create_tensorboard_writer(config, run_dir)

    history = []
    target_recall = float(config["evaluation"]["target_recall"])
    beta = float(config["evaluation"]["beta"])
    best = {"recall": -1.0, "f2": -1.0, "pr_auc": -1.0, "epoch": -1, "path": None}

    early_name = config["early_stopping"]["monitor"]
    early_min_delta = float(config["early_stopping"]["min_delta"])
    early_patience = int(config["early_stopping"]["patience"])
    early_best = -float("inf")
    early_counter = 0
    f2_history = []

    for epoch in range(int(config["training"]["epochs"])):
        model.train()
        total_loss = 0.0
        seen = 0

        for x, labels in train_loader:
            x = x.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast_context(use_amp):
                logits = model(x)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)

        train_loss = total_loss / max(seen, 1)
        val_metrics = evaluate_validation(
            model, val_loader, device, target_recall, beta, real_class_ids=real_class_ids
        )
        selected = val_metrics["tR"]
        f2_history.append(selected["f2"])
        if len(f2_history) > 3:
            f2_history.pop(0)
        f2_avg = float(np.mean(f2_history))

        lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_pr_auc": val_metrics["pr_auc"],
            "val_threshold": selected["t"],
            "val_precision": selected["p"],
            "val_recall": selected["r"],
            "val_f2": selected["f2"],
            "learning_rate": lr,
        }
        history.append(row)

        print(
            f"Ep {epoch:03d} | Loss={train_loss:.4f} | Val PR-AUC={val_metrics['pr_auc']:.4f} | "
            f"T={selected['t']:.4f} P={selected['p']:.4f} R={selected['r']:.4f} "
            f"F{beta:g}={selected['f2']:.4f} | LR={lr:.2e}"
        )

        if tb_writer is not None:
            for key, value in row.items():
                if key != "epoch":
                    tb_writer.add_scalar(key, value, epoch)

        # Scheduler 配置真正生效。
        if scheduler is not None:
            lr_before = float(optimizer.param_groups[0]["lr"])
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                sched_value = metric_for_name(config["scheduler"]["monitor"], val_metrics, f2_avg)
                scheduler.step(sched_value)
            else:
                scheduler.step()
            lr_after = float(optimizer.param_groups[0]["lr"])
            if bool(config["scheduler"].get("verbose", False)) and abs(lr_after - lr_before) > 0:
                print(f"[SCHEDULER] learning rate: {lr_before:.3e} -> {lr_after:.3e}")

        # 保存策略保持业务目标：先满足召回率，再比较 F-beta。
        meets_target = selected["r"] >= target_recall - 0.001
        best_meets_target = best["recall"] >= target_recall - 0.001
        improved = False
        if meets_target and not best_meets_target:
            improved = True
        elif meets_target and best_meets_target and selected["f2"] > best["f2"] + 0.001:
            improved = True
        elif not meets_target and not best_meets_target and selected["r"] > best["recall"] + 0.001:
            improved = True

        if improved:
            best.update(
                {
                    "recall": selected["r"],
                    "f2": selected["f2"],
                    "pr_auc": val_metrics["pr_auc"],
                    "epoch": epoch,
                }
            )
            model_name = f"best_model_ep{epoch:03d}_f2{selected['f2']:.4f}.pth"
            checkpoint = {
                "state": model.state_dict(),
                "threshold": float(selected["t"]),
                "num_classes": num_classes,
                "class_names": class_names,
                "real_class_indices": real_class_ids,
                "model_role": "scann",
                "model_family": "SCANN-HMT-PSP",
                "input_domain": "scann_hmt_psp_triplet_80x80",
                "metrics": to_python_native(val_metrics),
                "args": to_python_native(config),
                "epoch": int(epoch),
            }
            model_path = run_dir / model_name
            torch.save(checkpoint, model_path)
            torch.save(checkpoint, run_dir / "best_scann_model.pth")
            best["path"] = str(model_path)
            with (run_dir / "best_model_path.txt").open("w", encoding="utf-8") as f:
                f.write(str(model_path.resolve()))
            print(f"  --> Saved best: {model_name}")

        # Early stopping 的 monitor/min_delta 现在真正生效。
        early_value = metric_for_name(early_name, val_metrics, f2_avg)
        if early_value > early_best + early_min_delta:
            early_best = early_value
            early_counter = 0
        else:
            early_counter += 1
            if early_counter >= early_patience:
                print(
                    f"Early stopping at epoch {epoch}: monitor={early_name}, "
                    f"value={early_value:.4f}, best={early_best:.4f}"
                )
                break

    if tb_writer is not None:
        tb_writer.close()

    if bool(config["logging"]["save_curve"]) and history:
        save_curve_plot(history, run_dir)

    if best["path"] is None:
        raise RuntimeError("训练未生成最佳模型")

    # 2) 测试集只在训练结束后使用一次，并使用验证集保存的固定阈值。
    try:
        checkpoint = torch.load(best["path"], map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(best["path"], map_location=device)
    model.load_state_dict(checkpoint["state"])
    fixed_threshold = float(checkpoint["threshold"])

    test_metrics, paths, labels, probs, preds, pred_classes, _full_probs = evaluate_fixed_threshold(
        model,
        test_loader,
        device,
        threshold=fixed_threshold,
        beta=beta,
        real_class_ids=real_class_ids,
        class_names=class_names,
    )
    save_test_outputs(
        run_dir, test_metrics, paths, labels, probs, preds,
        pred_classes=pred_classes, class_names=class_names,
    )

    print("\n=== 独立测试集最终结果（固定验证集阈值，不在测试集重新调参） ===")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print(
        f"\nDone. Best epoch={best['epoch']} | Val recall={best['recall']:.4f} | "
        f"Val F{beta:g}={best['f2']:.4f} | threshold={fixed_threshold:.4f}"
    )

    # 训练产物只写入本次 run 目录；生产模型必须通过显式晋级更新配置。
    config_used = Path("config_used.yaml")
    if config_used.is_file():
        shutil.copy2(config_used, run_dir / "config_used.yaml")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
