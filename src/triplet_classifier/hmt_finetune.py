#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""HMT 三联图三分类微调：sn / var / bogus，输出 P(sn) 供提前告警。

为什么是这三类、这个数据
------------------------
数据全部来自 HMT 自己的样本（`pspaitrain/dataset/dataset`，9712 条），零外部数据：

  sn    3099  <- 9712 里 REAL 的分离结果（ref<4 判据 2928 条 + 人工 171 条）
  var    237  <- 全部人工（中间带 55 + ref>=8 核实 182）
  bogus 6195  <- 数据集自带的 negative 目录

域：240x80 三联图，与 `scann_hmt_psp_*.pth` 的原始输入完全一致
（`NextTripletDataset` 注释：HMT/PSP 面板就是 80x80，crop 是恒等）。
**不要**把这些图放大到 540x180 —— 那会让 PSF 尺度变 2.25 倍。

复用 `finetune_next_binary.py` 的全部基础设施（数据集/变换/backbone 继承/三阶段微调/
AMP/optimizer），只把分类头换成 3 类。不复制第二份训练循环。

用法（在本机 8 GiB 显存上，batch 32 + AMP 是以前跑通的配置）：
    python -u psptrain\finetune_hmt_snvar.py `
      --data MHP\outputs\hmt_snvar_dataset `
      --checkpoint shared\model\scann\scann_hmt_psp_20260711_dfbd23ca.pth `
      --out psptrain\runs_hmt_snvar
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import training as F  # 复用唯一实现

CLASS_NAMES = ("sn", "var", "bogus")
CLASS_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
GOLD = Path("labels/human_labels.csv")


def slug(text: str) -> str:
    fn = getattr(F, "group_slug", None)
    if callable(fn):
        try:
            value = fn(text)
            if value:
                return value
        except Exception:
            pass
    return "-".join(str(text).upper().split())


def parse_name(name: str):
    """返回 (night, host, candidate_id)。三代命名都覆盖，失败给空。"""
    for regex, has_day in ((F.HMT_NAME_RE, True), (F.HMT_UNDATED_NAME_RE, False),
                           (F.HMT_HOSTONLY_NAME_RE, False)):
        match = regex.match(name)
        if not match:
            continue
        day = match.group("day").replace("-", "") if has_day else ""
        return day, match.group("host").strip(), int(match.group("cand"))
    return "", "", 0


def scan(data_root: Path) -> list:
    samples: list = []
    unknown: collections.Counter = collections.Counter()
    for day_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        for label_dir in sorted(p for p in day_dir.iterdir() if p.is_dir()):
            label = label_dir.name.lower()
            if label not in CLASS_ID:
                unknown[label_dir.name] += 1
                continue
            for path in sorted(label_dir.glob("*.png")):
                with Image.open(path) as im:
                    size = im.size
                if size != (240, 80):
                    raise RuntimeError(f"期望 240x80 的 HMT 三联图，实际 {size}: {path}")
                night, host, cid = parse_name(path.name)
                night = night or day_dir.name
                host_key = slug(host or path.stem)
                samples.append(F.Sample(
                    path=str(path), binary_label=CLASS_ID[label], subtype=label,
                    night=night, field=host_key, exposure_group=host_key,
                    source_id=f"hmt:{host_key}", label_source="hmt_snvar",
                    sample_weight=1.0, group_id=f"hmt:{host_key}",
                    provenance_key=path.name, candidate_id=cid, domain=F.HMT_DOMAIN,
                    training_eligible=True, evaluation_eligible=True,
                ))
    if unknown:
        print("[WARN] 未识别目录（跳过）:", dict(unknown))
    if not samples:
        raise RuntimeError(f"没找到任何 {tuple(CLASS_ID)} 样本: {data_root}")
    counts = collections.Counter(s.subtype for s in samples)
    print("[DATA] %d 张 | %s | 宿主组 %d"
          % (len(samples), " ".join(f"{n}={counts.get(n, 0)}" for n in CLASS_NAMES),
             len({s.group_id for s in samples})))
    return samples


def class_weights(samples, power: float = 0.5):
    counts = collections.Counter(s.binary_label for s in samples)
    total = sum(counts.values())
    weight = [0.0] * len(CLASS_NAMES)
    for cid in range(len(CLASS_NAMES)):
        n = counts.get(cid, 0)
        weight[cid] = (total / (len(CLASS_NAMES) * n)) ** power if n else 0.0
    return weight, counts


def grouped_split(samples, val_ratio: float, test_ratio: float, seed: int):
    """按宿主分组、再按主导类别分层切分。

    不用 `finetune_next_binary.split_by_group`：它跑 max(512, groups*20) 次
    O(N) 的 cost 搜索（本数据集 1819 个宿主 = 10000 次 × 9531 样本，纯 Python 要十几分钟），
    而且它的 cost 里写死了 `binary_label == 1` 表示 real，对三分类语义不符。
    这里改成 O(N)：同一宿主整体进同一个 split，各主导类别内部按比例分配，
    保证 sn/var/bogus 在 val/test 里都有代表。
    """
    groups: dict = collections.defaultdict(list)
    for sample in samples:
        groups[sample.group_id].append(sample)
    dominant = {gid: collections.Counter(s.binary_label for s in items).most_common(1)[0][0]
                for gid, items in groups.items()}
    buckets: dict = collections.defaultdict(list)
    for gid, label in dominant.items():
        buckets[label].append(gid)
    rng = random.Random(seed)
    assignment: dict = {}
    for label, gids in buckets.items():
        gids = sorted(gids)
        rng.shuffle(gids)
        n = len(gids)
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
        for i, gid in enumerate(gids):
            assignment[gid] = ("val" if i < n_val else
                               "test" if i < n_val + n_test else "train")
    for sample in samples:
        sample.split = assignment[sample.group_id]
    splits = tuple([s for s in samples if s.split == name] for name in ("train", "val", "test"))
    group_sets = [{s.group_id for s in split} for split in splits]
    leak = bool((group_sets[0] & group_sets[1]) or (group_sets[0] & group_sets[2])
                or (group_sets[1] & group_sets[2]))
    if leak:
        raise AssertionError("group split 泄漏：同一宿主跨 split")
    summary = {
        "group_count": len(groups),
        "split_counts": {n: len(split) for n, split in zip(("train", "val", "test"), splits)},
        "split_by_class": {
            n: {c: sum(1 for s in split if s.subtype == c) for c in CLASS_NAMES}
            for n, split in zip(("train", "val", "test"), splits)},
        "split_nights": {n: len({s.night for s in split})
                         for n, split in zip(("train", "val", "test"), splits)},
    }
    return splits[0], splits[1], splits[2], summary


def loader_for(samples, data_cfg, split, batch_size, shuffle, sampler=None, augment=False):
    dataset = F.DatasetWithIndex(F.NextTripletDataset(
        samples, data_cfg, split=split, augmentation=augment))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                      num_workers=0, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(model, loader, device, use_amp: bool = False):
    model.eval()
    probs, labels, index = [], [], []
    for x, y, i in loader:
        with F.autocast_context(use_amp):
            logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits, dim=1).float().cpu().numpy())
        labels.append(y.numpy())
        index.append(i.numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(index)


def confusion(probs, labels, num=3):
    pred = probs.argmax(1)
    matrix = np.zeros((num, num), dtype=int)
    for t, p in zip(labels, pred):
        matrix[int(t), int(p)] += 1
    return matrix


def per_class(matrix):
    out = {}
    for cid, name in enumerate(CLASS_NAMES):
        tp = matrix[cid, cid]
        fp = matrix[:, cid].sum() - tp
        fn = matrix[cid, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[name] = {"support": int(matrix[cid, :].sum()), "precision": float(precision),
                     "recall": float(recall), "f1": float(f1)}
    return out


def auroc(scores, positive):
    """Mann-Whitney AUROC，带并列平均秩。"""
    scores = np.asarray(scores, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranked = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1] == ranked[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def alarm_table(probs, labels, thresholds=(0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99)):
    """P(sn) 阈值 -> 告警口径：sn 召回 / 精度 / 每千个非 sn 的误报。"""
    sn = probs[:, CLASS_ID["sn"]]
    is_sn = labels == CLASS_ID["sn"]
    rows = []
    for t in thresholds:
        fired = sn >= t
        tp = int((fired & is_sn).sum())
        fp = int((fired & ~is_sn).sum())
        recall = tp / max(int(is_sn.sum()), 1)
        precision = tp / max(tp + fp, 1)
        per_k = 1000.0 * fp / max(int((~is_sn).sum()), 1)
        rows.append({"threshold": float(t), "alerts": tp + fp, "sn_recall": float(recall),
                     "precision": float(precision), "false_per_1000_nonsn": float(per_k)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="HMT sn/var/bogus 三分类")
    ap.add_argument("--data", default="data/hmt_snvar")
    ap.add_argument("--checkpoint",
                    default="checkpoint.pth")
    ap.add_argument("--out", default="runs_hmt_snvar")
    ap.add_argument("--gold", default=str(GOLD))
    ap.add_argument("--epochs-a", type=int, default=4)
    ap.add_argument("--epochs-b", type=int, default=10)
    ap.add_argument("--epochs-c", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32,
                    help="默认 32：本机 8 GiB 显存，以前跑通的 NEXT-TL 配置也是 32")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--lr-fc", type=float, default=1e-3)
    ap.add_argument("--lr-layer3", type=float, default=3e-5)
    ap.add_argument("--lr-layer2", type=float, default=1e-5)
    ap.add_argument("--lr-layer1", type=float, default=3e-6)
    ap.add_argument("--lr-layer4", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--weight-power", type=float, default=0.5, help="采样权重 = 逆频^power")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="只跑 1 步验证管线")
    args = ap.parse_args()

    F.set_seed(args.seed)
    device = F.resolve_device(args.device)
    run_dir = Path(args.out) / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[SYS] device={device} run_dir={run_dir}")

    samples = scan(Path(args.data))
    checkpoint = F.load_checkpoint(Path(args.checkpoint), device)
    data_cfg = F.checkpoint_data_config(checkpoint)
    data_cfg["train_crop"] = 80

    train, val, test, split_summary = grouped_split(
        samples, args.val_ratio, args.test_ratio, args.seed)
    print("[SPLIT] " + " ".join(
        "%s=%d(%s)" % (name, len(part),
                       ",".join(f"{c}:{sum(1 for s in part if s.subtype == c)}" for c in CLASS_NAMES))
        for name, part in (("train", train), ("val", val), ("test", test))))

    model = F.build_model("resnet18", num_classes=len(CLASS_NAMES)).to(device)
    state = F._checkpoint_state(checkpoint)
    clean = {(k[7:] if str(k).startswith("module.") else str(k)): v for k, v in state.items()}
    # 三分类头是新的：backbone 全部继承（120 个张量），fc 随机初始化
    backbone = {k: v for k, v in clean.items() if not k.startswith("fc.")}
    missing, unexpected = model.load_state_dict(backbone, strict=False)
    print(f"[LOAD] backbone 继承 {len(backbone)} 个张量；新头 fc 随机初始化 "
          f"(missing={len(missing)} unexpected={len(unexpected)})")

    weights, counts = class_weights(train, args.weight_power)
    print("[LOSS] 类别计数 %s -> 采样权重 %s"
          % ({CLASS_NAMES[k]: v for k, v in counts.items()},
             {n: round(w, 3) for n, w in zip(CLASS_NAMES, weights)}))
    # 只在采样器里做一次平衡：既给 loss 加 class weight、又给采样器加权，等于补偿两遍，
    # 模型会退化成"多数类恒判 var"（冒烟测试实测：全判 var、P(sn) AUROC 0.019）。
    criterion = nn.CrossEntropyLoss()

    train_sampler = WeightedRandomSampler(
        [weights[s.binary_label] for s in train], num_samples=len(train), replacement=True)
    train_loader = loader_for(train, data_cfg, "train", args.batch_size, False,
                              sampler=train_sampler, augment=True)
    val_loader = loader_for(val, data_cfg, "val", args.batch_size, False)
    test_loader = loader_for(test, data_cfg, "test", args.batch_size, False)

    best = {"score": -1.0, "epoch": 0, "state": None, "stage": ""}
    history = []
    use_amp = bool(args.amp) and device.type == "cuda"
    scaler = F.grad_scaler(use_amp)
    print(f"[AMP] autocast={use_amp} batch={args.batch_size}")
    for stage, epochs in (("A", args.epochs_a), ("B", args.epochs_b), ("C", args.epochs_c)):
        optimizer = F.make_optimizer(model, stage, args)
        for epoch in range(1, epochs + 1):
            model.train()
            running, seen = 0.0, 0
            for x, y, _ in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with F.autocast_context(use_amp):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running += float(loss) * len(y)
                seen += len(y)
                if args.smoke:
                    break
            probs, labels, _ = predict(model, val_loader, device, use_amp)
            matrix = confusion(probs, labels)
            stats = per_class(matrix)
            macro_f1 = float(np.mean([stats[n]["f1"] for n in CLASS_NAMES]))
            sn_auc = auroc(probs[:, CLASS_ID["sn"]], labels == CLASS_ID["sn"])
            record = {"stage": stage, "epoch": epoch, "train_loss": running / max(seen, 1),
                      "val_macro_f1": macro_f1, "val_sn_auc": sn_auc,
                      "val_confusion": matrix.tolist()}
            history.append(record)
            print("[%s e%d] loss=%.4f  val macroF1=%.3f  sn_auc=%.3f  sn/var/bogus F1=%s"
                  % (stage, epoch, record["train_loss"], macro_f1, sn_auc,
                     [round(stats[n]["f1"], 3) for n in CLASS_NAMES]))
            score = macro_f1 + 0.5 * (sn_auc if not np.isnan(sn_auc) else 0.0)
            if score > best["score"]:
                best = {"score": score, "epoch": epoch, "stage": stage,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            if args.smoke:
                break
        if args.smoke:
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    print(f"[BEST] stage={best['stage']} epoch={best['epoch']} score={best['score']:.4f}")

    probs, labels, index = predict(model, test_loader, device, use_amp)
    matrix = confusion(probs, labels)
    stats = per_class(matrix)
    report = {
        "run_dir": str(run_dir), "class_names": list(CLASS_NAMES),
        "train_counts": {CLASS_NAMES[k]: v for k, v in counts.items()},
        "split": split_summary, "history": history,
        "best": {"stage": best["stage"], "epoch": best["epoch"]},
        "test_confusion": matrix.tolist(), "test_per_class": stats,
        "test_sn_vs_rest_auc": auroc(probs[:, CLASS_ID["sn"]], labels == CLASS_ID["sn"]),
        "test_real_vs_bogus_auc": auroc(
            probs[:, CLASS_ID["sn"]] + probs[:, CLASS_ID["var"]],
            labels != CLASS_ID["bogus"]),
        "test_alarm_curve": alarm_table(probs, labels),
        "test_real_recall_at_0.85": float(
            ((probs[:, CLASS_ID["sn"]] + probs[:, CLASS_ID["var"]]) >= 0.85)
            [labels != CLASS_ID["bogus"]].mean()),
    }

    print()
    print("=" * 92)
    print("test 混淆矩阵（行=真值，列=预测）")
    print("=" * 92)
    print("%-8s %s" % ("", "".join("%10s" % n for n in CLASS_NAMES)))
    for cid, name in enumerate(CLASS_NAMES):
        print("%-8s %s" % (name, "".join("%10d" % matrix[cid, j] for j in range(len(CLASS_NAMES)))))
    print()
    print("%-8s %8s %10s %10s %10s" % ("类", "support", "precision", "recall", "f1"))
    for name in CLASS_NAMES:
        s = stats[name]
        print("%-8s %8d %10.3f %10.3f %10.3f" % (name, s["support"], s["precision"],
                                                 s["recall"], s["f1"]))
    print()
    print("AUROC  P(sn) vs rest = %.3f    P(real=sn+var) vs bogus = %.3f"
          % (report["test_sn_vs_rest_auc"], report["test_real_vs_bogus_auc"]))
    print()
    print("=" * 92)
    print("P(sn) 告警工作点（test）")
    print("=" * 92)
    print("%-8s %8s %10s %10s %14s" % ("阈值", "告警数", "sn召回", "sn精度", "每千非sn误报"))
    for row in report["test_alarm_curve"]:
        print("%-8.2f %8d %9.3f %10.3f %14.1f"
              % (row["threshold"], row["alerts"], row["sn_recall"], row["precision"],
                 row["false_per_1000_nonsn"]))

    gold_path = Path(args.gold)
    if gold_path.is_file():
        gold = list(csv.DictReader(open(gold_path, encoding="utf-8-sig")))
        by_name = {Path(s.path).name: s for s in samples}
        picked = [by_name[r["file"]] for r in gold if r["file"] in by_name]
        if picked:
            gold_loader = loader_for(picked, data_cfg, "eval", args.batch_size, False)
            gprobs, glabels, _ = predict(model, gold_loader, device, use_amp)
            gmatrix = confusion(gprobs, glabels)
            report["gold_confusion"] = gmatrix.tolist()
            report["gold_per_class"] = per_class(gmatrix)
            print()
            print("=" * 92)
            print("黄金集：人工标注的 %d 条（含训练集内的样本，仅作对照）" % len(picked))
            print("=" * 92)
            print("%-8s %s" % ("", "".join("%10s" % n for n in CLASS_NAMES)))
            for cid, name in enumerate(CLASS_NAMES):
                print("%-8s %s" % (name, "".join("%10d" % gmatrix[cid, j]
                                                 for j in range(len(CLASS_NAMES)))))

    with open(run_dir / "report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    torch.save({"state": model.state_dict(), "class_names": list(CLASS_NAMES),
                "data_cfg": data_cfg, "report": report},
               run_dir / "snvar_three_class.pth")
    print()
    print("产物:", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
