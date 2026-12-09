#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""NEXT machine-domain binary transfer learning for the SCANN ResNet18.

This experiment keeps the production HMT/PSP checkpoint immutable.  It learns
``bogus=0`` versus ``real=1`` on native NEXT 80x80 patches, while preserving
subtype and label provenance for independent analysis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.transforms import functional as TF

# The training-set file-name contract lives at the workspace root so the
from .dataset_naming import group_slug, group_token

try:
    from sklearn.metrics import average_precision_score
except ImportError:  # pragma: no cover
    average_precision_score = None


CLASS_NAMES = ["bogus", "real"]
SUBTYPES = {"sn", "var", "asteroid", "bogus"}
REAL_SUBTYPES = {"sn", "var", "asteroid"}
# The review pipeline thresholds candidates with fixed ai_score gates, not with
# the checkpoint threshold: MONITOR pushes an alert at >= 0.85 and the daily
# launcher starts its immediate catalogue verification pass at >= 0.8.  Every
# evaluation therefore reports the fixed-gate operating points next to the
# freely selected one.
GATE_THRESHOLDS = (0.5, 0.7, 0.8, 0.85, 0.9)
TRUSTED_BOGUS_SOURCES = {
    "auto_verified_clear",
    "manual",
    "manual_field",
    "human_batch_negative",
    # HMT / PSP (SCANN/dataset): labels carried by the dataset's own
    # positive/negative directories.  External provenance, not ours -- the
    # source name says so wherever it is reported -- but it is a deliberate
    # curated set rather than an unreviewed auto label, so it counts as a
    # usable negative instead of a weight-0.3 one.
    "hmt_external",
}
# Negatives a human confirmed by hand; the cases the model gets wrong most often.
HARD_BOGUS_SOURCES = {"manual", "manual_field", "human_batch_negative"}
# REAL samples whose label came from a catalogue POSITION match, and which must
# therefore not teach the model what "real" looks like yet.
#
# The catalogue lanes match a candidate to TNS / VSX / SIMBAD inside 10" / 10" /
# 3", without cross-checking one catalogue against another and -- the part that
# matters here -- *without any test on when the matched object was discovered*.
# A noise spike landing on a supernova from years ago is therefore archived as a
# detection.  Until each of these records has had its discovery date checked, it
# is not evidence that anything is real.
#
# They are deliberately NOT relabelled as bogus.  Reported 2026-09-24, the user
# judges most of them to be genuine transients, and converting a real detection
# into a negative is the most damaging label error a detection model can be
# trained on -- it teaches the model to reject exactly what it exists to find.
# They are simply withheld from training until verified.
UNVERIFIED_REAL_SOURCES = {"auto_tns", "auto_vsx", "auto_mpcorb"}
FALLBACK_MEAN = (0.2601623164967817, 0.2682929013103806, 0.26861570225529907)
FALLBACK_STD = (0.09133092247248126, 0.10773878132887775, 0.10867911864809723)
FILENAME_RE = re.compile(
    r"^(?P<night>\d{8})_(?P<field>.+?)"
    r"(?:__(?P<group>[A-Za-z0-9._-]+))?"
    r"_cand(?P<candidate_id>\d+)_"
    r"(?P<subtype>sn|var|asteroid|bogus)(?:_\d+)?\.png$",
    re.IGNORECASE,
)


@dataclass
class Sample:
    path: str
    binary_label: int
    subtype: str
    night: str
    field: str
    exposure_group: str
    source_id: str
    label_source: str
    sample_weight: float
    group_id: str
    provenance_key: str
    candidate_id: int
    evaluation_eligible: bool = False
    training_eligible: bool = False
    split: str = ""
    # Which rendering domain this sample was drawn from.  NEXT pseudo-flat is
    # the PRODUCTION domain (what the pipeline feeds at inference); HMT is a
    # helper domain that supplies extra positives/negatives in another
    # instrument.  NEXT's original-imagery domain is deliberately absent: the
    # three-domain mixture is what made the previous model unusable.
    domain: str = ""

    def manifest_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["binary_label"] = int(self.binary_label)
        row["sample_weight"] = float(self.sample_weight)
        row["evaluation_eligible"] = int(bool(self.evaluation_eligible))
        row["training_eligible"] = int(bool(self.training_eligible))
        return row


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    requested = str(name).lower()
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"请求设备 {name}，但 CUDA 不可用；不会偷偷改用 CPU")
    return torch.device(name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NEXT-TL v0.1 binary transfer experiment")
    # Triplet dataset root, laid out as <day>/<class>/<file>.png.
    parser.add_argument("--data", default="data/triplets")
    parser.add_argument("--labels", default="")
    parser.add_argument(
        "--train-crop",
        type=int,
        default=80,
        help="每个 panel 的中心裁剪像素数。默认 80，与生产 _patch_with_clip(size=80) "
             "以及全部历史 NEXT-TL checkpoint 一致。180 = 不裁剪（整幅 panel 送进模型），"
             "只用于对照实验：它把视野放大 2.25 倍，与部署口径不符。",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoint.pth",
    )
    parser.add_argument("--out", default="runs")
    parser.add_argument("--arch", choices=["resnet18"], default="resnet18")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0, help="Windows-safe default")
    parser.add_argument("--stage-a-epochs", type=int, default=3)
    parser.add_argument("--stage-b-epochs", type=int, default=9)
    parser.add_argument("--stage-c-epochs", type=int, default=3)
    parser.add_argument("--lr-fc", type=float, default=1e-4)
    parser.add_argument("--lr-layer4", type=float, default=3e-5)
    parser.add_argument("--lr-layer3", type=float, default=1e-5)
    parser.add_argument("--lr-layer2", type=float, default=5e-6)
    parser.add_argument("--lr-layer1", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["ce", "focal"], default="ce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--target-recall", type=float, default=0.98)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--include-unreviewed", action="store_true")
    parser.add_argument(
        "--include-unverified-real",
        action="store_true",
        help=(
            "Train on real samples whose label came from a catalogue POSITION "
            "match (auto_tns/auto_vsx/auto_mpcorb). Off by default: those lanes "
            "do not test when the matched object was discovered, so a noise spike "
            "on an old supernova looks like a detection. Only turn this on after "
            "each record's discovery date has been verified. Such samples are "
            "never relabelled bogus -- they are just withheld from training."
        ),
    )
    parser.add_argument("--min-verified-bogus", type=int, default=100)
    parser.add_argument(
        "--select-metric",
        choices=["pr_auc", "fpr_at_recall"],
        default="pr_auc",
        help="验证集选模型判据；pr_auc 是排序质量（推荐），fpr_at_recall 是旧行为",
    )
    parser.add_argument(
        "--holdout-nights-from",
        default="",
        help="YYYYMMDD；该日期及以后的夜晚从 train/val/test 中整体剔除，"
        "作为独立的漂移区块评估（用于测量跨时间退化）",
    )
    parser.add_argument(
        "--threshold-rule",
        choices=["f2", "youden", "target_recall"],
        default="f2",
        help="checkpoint 存放的 operating threshold 的取法；"
        "f2=验证集 F2 最优（稳健，推荐），target_recall=旧的 98%% 召回规则",
    )
    parser.add_argument("--real-ratio", type=float, default=0.25, help="采样器里 real 的目标占比")
    parser.add_argument("--hard-negative-weight", type=float, default=1.0, help="人工确认负样本的采样权重倍数")
    parser.add_argument("--hmt-root", default=str(_WORKSPACE_ROOT / "SCANN" / "dataset"),
                        help="HMT/PSP 辅助域根目录（标签取自 positive/negative 目录）；传空串关闭")
    parser.add_argument("--no-hmt", dest="hmt_root", action="store_const", const="",
                        help="完全不加载 HMT 辅助域")
    parser.add_argument("--hmt-negatives-only", action="store_true",
                        help="HMT 只提供负样本。HMT 的 _REAL_ 是宿主星系名、另一台望远镜的成像，"
                        "把它当正样本会教出与生产渲染域无关的'真'概念——实测它会把目标域正样本"
                        "压到 0.13 中位数，而 HMT 正样本 0.96，模型退化成 HMT 检测器")
    parser.add_argument("--domain-target", default=NEXT_FLAT_DOMAIN,
                        help=f"目标域（生产推理域）名，默认 {NEXT_FLAT_DOMAIN}")
    parser.add_argument("--domain-balance", type=float, default=0.0,
                        help="目标域在每个类别采样质量里占的份额（0=关闭，0.5=两个域各半）。"
                        "伪平场只有 74 张、HMT 有 4064 张，不开这个开关目标域会被淹没")
    parser.add_argument("--exclude-source-ids", action="append", default=[], metavar="ID[,ID...]",
                        help="整体从 train/val/test 剔除、单独作为验收块打分的 source_id；可重复。"
                        "用于在保留同夜其他样本的同时留出某个天体（如 nova）做验收")
    parser.add_argument(
        "--compare-checkpoint",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="额外 checkpoint（例如当前生产 NEXT 模型），在完全相同的 "
        "val/test/drift 区块上用各自的数据配置评分对比；可重复",
    )
    parser.add_argument(
        "--recompute-stats",
        action="store_true",
        help="从训练集实测 mean/std，覆盖 checkpoint 继承的 PSP 统计量。"
        "换渲染域时必须打开：继承的常数属于旧域，A 通道实测偏离约 2.6σ。",
    )
    parser.add_argument(
        "--align-channel-a",
        action="store_true",
        help="按域给 A 通道一个偏移，把每个域的『无信号』对齐到目标域。A 是 HMT 与伪平场"
        "唯一相差 2.2-2.5σ 的通道（B/C 只差 0.3-0.4σ）；标准差两边几乎相同（0.089 vs 0.102），"
        "所以只需要偏移，不能按域重标定（那会改掉 SNR 线索）",
    )
    parser.add_argument(
        "--allow-legacy-generation",
        action="store_true",
        help="允许 --data 里出现伪平场改造之前（< 2026-09-23，next-triplet-v1-scann-snr）的夜。"
        "默认拒绝：v1 与 v2 是两个渲染域，混训会直接毁掉模型。真要这么做就显式写这个开关。",
    )
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--finalize-run", default="", help="finish scorer reload and SUMMARY for an already completed run")
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(_native(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10)
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _record_source_id(record: dict[str, Any], subtype: str) -> str:
    """Build a conservative stable real-object id from the available RA/Dec."""
    try:
        ra = float(record["ra_deg"])
        dec = float(record["dec_deg"])
    except (KeyError, TypeError, ValueError):
        return ""
    if not (math.isfinite(ra) and math.isfinite(dec)):
        return ""
    # Over-grouping is safer than allowing the same object to cross a split.
    return f"{subtype}:coord:{ra:.3f}:{dec:.3f}"


def _find_labels_path(data_root: Path, explicit: str) -> Path:
    """Resolve the label-provenance JSON.

    The archive root and the label file drifted apart once: the PNG archive
    moved from ``MHP/outputs/next_review_dataset`` to ``MHP/dataset_auto``
    while the labels stayed in ``MHP/outputs``.  Assuming
    ``data_root.parent`` therefore aborted a launch before it read a single
    sample, so probe the known layouts instead.  An explicit ``--labels``
    always wins and is never guessed.
    """
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"--labels 指定的 NEXT label provenance JSON 不存在: {path}")
        return path
    candidates: list[Path] = []
    for anchor in (data_root, *data_root.parents):
        candidates.append(anchor / "next_review_labels.json")
        candidates.append(anchor / "outputs" / "next_review_labels.json")
    probed: list[Path] = []
    for candidate in candidates:
        if candidate in probed:
            continue
        probed.append(candidate)
        if candidate.is_file():
            print(f"[DATA] labels file resolved automatically: {candidate.resolve()}")
            return candidate
    raise FileNotFoundError(
        "没有找到 NEXT label provenance JSON（已探测 "
        + ", ".join(str(item) for item in probed[:6])
        + " ...）; 请用 --labels 显式指定；不会根据文件名猜 "
        "auto_verified_clear/auto_unreviewed"
    )


def scan_samples(data_root: Path, labels_path: Path) -> tuple[list[Sample], dict[str, Any]]:
    """Resolve every sample from the label JSON; reject unsafe provenance."""
    if not data_root.is_dir():
        raise FileNotFoundError(f"数据目录不存在: {data_root}")
    payload = _load_json(labels_path)
    raw_labels = payload.get("labels") if isinstance(payload.get("labels"), dict) else {}
    # Provenance identity is (day, field, exposure group, candidate).  One field
    # report aggregates every exposure of a night and each exposure numbers its
    # candidates from 1, so without the group a real target's image matches an
    # unrelated bogus record and is rejected as a conflict.
    by_identity: dict[tuple[str, str, str, int], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for key, record in raw_labels.items():
        if not isinstance(record, dict):
            continue
        try:
            identity = (
                str(record.get("day") or ""),
                str(record.get("field") or ""),
                group_token(record.get("session"), record.get("field")),
                int(float(record.get("candidate_id") or 0)),
            )
        except (TypeError, ValueError):
            continue
        if identity[0] and identity[1] and identity[3] > 0:
            by_identity[identity].append((str(key), record))

    samples: list[Sample] = []
    rejected = Counter()
    rejected_examples: dict[str, list[str]] = defaultdict(list)
    for path in sorted(data_root.rglob("*.png")):
        match = FILENAME_RE.match(path.name)
        if not match:
            rejected["filename_schema"] += 1
            continue
        night, field = match.group("night"), match.group("field")
        group = match.group("group") or ""
        candidate_id, subtype = int(match.group("candidate_id")), match.group("subtype").lower()
        records = by_identity.get((night, field, group, candidate_id), [])
        matching = [(key, record) for key, record in records if str(record.get("label") or "").strip().lower() == subtype]
        if not records:
            reason = "missing_provenance"
        elif not matching:
            reason = "provenance_label_conflict"
        elif len({str(record.get("source") or "") for _, record in matching}) != 1:
            reason = "ambiguous_label_source"
        elif subtype in REAL_SUBTYPES and any(not _record_source_id(record, subtype) for _, record in matching):
            reason = "real_source_id_missing"
        else:
            reason = ""
        if reason:
            rejected[reason] += 1
            if len(rejected_examples[reason]) < 8:
                rejected_examples[reason].append(str(path))
            continue
        provenance_key, record = matching[0]
        label_source = str(record.get("source") or "").strip()
        source_id = _record_source_id(record, subtype) if subtype in REAL_SUBTYPES else ""
        binary_label = 1 if subtype in REAL_SUBTYPES else 0
        samples.append(Sample(
            path=str(path), binary_label=binary_label, subtype=subtype,
            night=night, field=field, exposure_group=group,
            source_id=source_id, label_source=label_source,
            sample_weight=0.3 if label_source == "auto_unreviewed" else 1.0,
            group_id=f"real:{source_id}" if binary_label else f"bogus:{night}:{field}",
            provenance_key=provenance_key, candidate_id=candidate_id,
        ))
    if not samples:
        raise RuntimeError("没有找到带有可靠 NEXT label provenance 的样本")
    counts = Counter(sample.subtype for sample in samples)
    source_counts = Counter(sample.label_source for sample in samples)
    summary = {
        "labels_path": str(labels_path.resolve()), "scanned_files": len(samples) + sum(rejected.values()),
        "usable_files": len(samples), "rejected_files": dict(rejected),
        "rejected_examples": dict(rejected_examples), "counts_by_subtype": dict(counts),
        "counts_by_label_source": dict(source_counts), "nights": sorted({s.night for s in samples}),
        "fields": sorted({s.field for s in samples}), "source_ids": len({s.source_id for s in samples if s.source_id}),
    }
    print(f"[DATA] usable={len(samples)} rejected={sum(rejected.values())} " + " ".join(f"{n}={counts.get(n, 0)}" for n in ["bogus", "sn", "var", "asteroid"]))
    print(f"[DATA] label_source={dict(source_counts)} nights={len(summary['nights'])} fields={len(summary['fields'])}")
    print(f"[DATA] root={data_root.resolve()}  domain={_dataset_domain(data_root)}")
    if rejected:
        print(f"[DATA] excluded for provenance safety: {dict(rejected)}")
    return samples, summary


def _dataset_domain(data_root: Path) -> str:
    """Which render domain the samples in this root were written in.

    The trainers learn the picture the reviewer judged, so a run pointed at the
    wrong domain is not a smaller run -- it is a different problem.  The domain is
    recorded per night by the dataset builder (``render_version`` in the manifest),
    so it can be reported instead of assumed.  ``dataset_auto`` is called out by
    name: it is the science-domain archive whose identity provenance was found
    broken on 2026-09-24.
    """
    name = data_root.name
    days = sorted(
        path.name for path in data_root.iterdir()
        if path.is_dir() and path.name.isdigit()
    ) if data_root.is_dir() else []
    inventory = None
    for anchor in (data_root, *data_root.parents):
        candidate = anchor / "outputs" / "_dataset_inventory"
        if candidate.is_dir():
            inventory = candidate
            break
    versions: set[str] = set()
    verified: list[str] = []
    unverified: list[str] = []
    for day in days:
        manifest = (inventory / f"flat_dataset_manifest_{day}.csv") if inventory else None
        if manifest is None or not manifest.is_file():
            unverified.append(day)
            continue
        try:
            with manifest.open(encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    version = str(row.get("render_version") or "").strip()
                    if version:
                        versions.add(version)
        except OSError:
            unverified.append(day)
            continue
        verified.append(day)
    if versions:
        label = ", ".join(sorted(versions))
        if unverified:
            # Skipping manifest-less nights silently is how a cross-generation
            # mix gets through: the run then reports one clean version while a
            # chunk of nights was never checked.  Name them instead -- the
            # pseudo-flat cutover (next-triplet-v1-scann-snr -> v2) happened on
            # 2026-09-23, so any night before that date is a different
            # generation and must not be pooled with these.
            return (f"{label} (VERIFIED {len(verified)}/{len(days)} nights; "
                    f"UNVERIFIED {len(unverified)}: {','.join(unverified)})")
        return label
    if name == "dataset_auto":
        return ("UNKNOWN (science-domain archive; its identity provenance is "
                "known-bad -- do not train on it without deciding why)")
    return "UNKNOWN (no manifest for these nights)"


# Pseudo-flat cutover: every night up to 20260922 renders
# ``next-triplet-v1-scann-snr``, every night from 20260923 renders
# ``next-triplet-v2-frame-pair-display``.  Recorded per night in
# ``MHP/outputs/_dataset_inventory/flat_dataset_manifest_<night>.csv``.
LEGACY_NEXT_CUTOFF = "20260923"


def assert_next_generation(samples: Sequence[Sample], allow_legacy: bool = False) -> None:
    """Refuse to train on NEXT samples rendered before the pseudo-flat cutover.

    The two generations are different input domains -- channel A sits ~2.5 sigma
    apart -- and the label archive still carries ~3881 rows for the v1 nights, so
    a ``--data`` that still contains them would silently mix domains instead of
    failing.  The v1 images were archived to
    ``_archive/dataset_auto_legacy_v1_20261102`` on 2026-11-02; this gate is what
    stops them (or a future re-export) from walking back in by accident.
    """
    if allow_legacy:
        print("[DATA] WARNING: --allow-legacy-generation 已打开，允许伪平场改造之前的样本进训练")
        return
    legacy = [s for s in samples
              if s.domain == NEXT_FLAT_DOMAIN and s.night and s.night < LEGACY_NEXT_CUTOFF]
    if not legacy:
        return
    nights = sorted({s.night for s in legacy})
    shown = ",".join(nights[:6]) + (" ..." if len(nights) > 6 else "")
    raise RuntimeError(
        f"NEXT 目标域里混进了伪平场改造之前（< {LEGACY_NEXT_CUTOFF}，next-triplet-v1-scann-snr）"
        f"的样本：{len(legacy)} 张 / {len(nights)} 夜（{shown}）。"
        "v1 与 v2 是两个渲染域，混训会毁掉模型。把 --data 指到 MHP\\dataset_next_flat；"
        "确要认真做跨世代训练时显式加 --allow-legacy-generation。"
    )


# ---------------------------------------------------------------------------
# HMT / PSP helper domain (SCANN/dataset)
# ---------------------------------------------------------------------------
HMT_DOMAIN = "hmt_psp"
NEXT_FLAT_DOMAIN = "next_pseudoflat"

# Four name generations, all in service (the last one carries NO date):
#   A  20260208_BOGUS_PGC 19744.fts6_cand1_S1.4.png
#   B  2026-01-20-BOGUS_MANUAL_IC 1711.fts2_cand1_S9.9.png
#   C  A or B plus a trailing "_N" copy suffix
#   D  BOGUS_IC 1228.fts4_cand10_S1.3.png          (1746 files -- no day at all)
# A parser covering only A and B reaches 2277 of 4064 files, so it must never be
# the source of truth for how much data exists.
HMT_NAME_RE = re.compile(
    r"^(?P<day>\d{4}-?\d{2}-?\d{2})[-_](?P<cls>REAL|BOGUS|SN|VAR)(?P<manual>_MANUAL)?_"
    r"(?P<host>.+?)\.fts(?P<fits>\d+)_cand(?P<cand>\d+)_S(?P<s>[0-9.]+)"
    r"(?:_(?P<copy>\d+))?\.png$",
    re.IGNORECASE,
)
# Generation D: no day prefix, so it can only match after HMT_NAME_RE fails.
HMT_UNDATED_NAME_RE = re.compile(
    r"^(?P<cls>REAL|BOGUS)(?P<manual>_MANUAL)?_"
    r"(?P<host>.+?)\.fts(?P<fits>\d+)_cand(?P<cand>\d+)_S(?P<s>[0-9.]+)"
    r"(?:_(?P<copy>\d+))?\.png$",
    re.IGNORECASE,
)
# Generation E: host name only, no class token and no day
# (``NGC 1003.fts2_cand1_S2.1.png``).  Deliberately last: it would otherwise
# swallow every other generation, whose host names merely start further in.
HMT_HOSTONLY_NAME_RE = re.compile(
    r"^(?P<host>.+?)\.fts(?P<fits>\d+)_cand(?P<cand>\d+)_S(?P<s>[0-9.]+)"
    r"(?:_(?P<copy>\d+))?\.png$",
    re.IGNORECASE,
)


def scan_hmt_samples(hmt_root: Path) -> tuple[list[Sample], dict[str, Any]]:
    """Load the HMT / PSP helper domain.

    Provenance comes from the DATASET'S OWN DIRECTORY, which is the only
    authority that exists: ``SCANN/dataset`` ships no manifest at all (not one
    non-PNG file in the whole tree), the names carry no coordinates, and the
    ``_REAL_``/``_BOGUS_`` token appears in three different name generations.
    Where both are available the directory and the name agree -- 2318 files
    checked, zero conflicts -- but the name alone reaches under 60% of the
    corpus, so trusting a name parser would silently shrink the dataset from
    4064 to 2277.

    ``source_id`` is the HOST OBJECT NAME, not a coordinate.  The ``_REAL_``
    entries name host galaxies (``NGC 2275``, ``IC 454``), so the name groups a
    host's candidates together and keeps them inside one split.  Nothing is
    invented here: in particular no RA/Dec is fabricated to satisfy NEXT's
    coordinate contract, because HMT has none and does not need any.
    """
    if not hmt_root.is_dir():
        raise FileNotFoundError(f"HMT 数据目录不存在: {hmt_root}")
    samples: list[Sample] = []
    rejected: Counter[str] = Counter()
    notes: Counter[str] = Counter()
    generations: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for path in sorted(hmt_root.rglob("*.png")):
        parent = path.parent.name.lower()
        if parent == "positive":
            binary_label, subtype = 1, "sn"
        elif parent == "negative":
            binary_label, subtype = 0, "bogus"
        else:
            rejected["unknown_directory"] += 1
            if len(examples["unknown_directory"]) < 8:
                examples["unknown_directory"].append(str(path))
            continue
        match = HMT_NAME_RE.match(path.name)
        generation = "dated"
        if match:
            night = match.group("day").replace("-", "")
            host = match.group("host").strip()
            candidate_id = int(match.group("cand"))
            name_class = match.group("cls").upper()
        else:
            undated = HMT_UNDATED_NAME_RE.match(path.name)
            hostonly = HMT_HOSTONLY_NAME_RE.match(path.name) if not undated else None
            if undated or hostonly:
                found = undated or hostonly
                generation = "undated" if undated else "host_only"
                night = ""          # generations D and E carry no day at all
                host = found.group("host").strip()
                candidate_id = int(found.group("cand"))
                name_class = (undated.group("cls").upper() if undated else "")
            else:
                # Last resort: the directory still carries the class, so keep
                # the sample rather than dropping it over a name we do not need.
                generation = "unparsed"
                night, host, candidate_id, name_class = "", "", 0, ""
                notes["name_unparsed_directory_used"] += 1
        generations[generation] += 1
        if name_class and name_class != ("REAL" if binary_label else "BOGUS"):
            # The name and the directory disagree: never seen on this corpus,
            # but if it ever happens the sample is unsafe and must not train.
            rejected["name_directory_conflict"] += 1
            if len(examples["name_directory_conflict"]) < 8:
                examples["name_directory_conflict"].append(
                    f"{path.name} (dir says {'positive' if binary_label else 'negative'})")
            continue
        # Group every candidate of one host together regardless of class or
        # night: a host's real and bogus entries are usually the same field on
        # the same night, so splitting them apart would leak the field's
        # appearance across train and test.
        host_slug = group_slug(host) or group_slug(path.stem)
        samples.append(Sample(
            path=str(path), binary_label=binary_label, subtype=subtype,
            night=night, field=host_slug, exposure_group=host_slug,
            source_id=f"hmt:{host_slug}" if binary_label else "",
            label_source="hmt_external", sample_weight=1.0,
            group_id=f"hmt:{host_slug}",
            provenance_key=f"hmt:{path.name}", candidate_id=candidate_id,
            domain=HMT_DOMAIN,
        ))
    if not samples:
        raise RuntimeError(f"HMT 目录里没有找到任何 positive/negative 下的 PNG: {hmt_root}")
    counts = Counter(sample.subtype for sample in samples)
    hosts = {sample.source_id for sample in samples if sample.source_id}
    summary = {
        "root": str(hmt_root.resolve()),
        "scanned_files": len(samples) + sum(rejected.values()),
        "usable_files": len(samples),
        "rejected_files": {key: value for key, value in rejected.items()},
        "rejected_examples": {key: value[:8] for key, value in examples.items()},
        "notes": {key: value for key, value in notes.items()},
        "name_generations": {key: value for key, value in generations.items()},
        "counts_by_subtype": dict(counts),
        "counts_by_label_source": {"hmt_external": len(samples)},
        "nights": sorted({sample.night for sample in samples}),
        "fields": sorted({sample.field for sample in samples}),
        "source_ids": len(hosts),
        "domain": HMT_DOMAIN,
    }
    print(f"[HMT] usable={len(samples)} "
          + " ".join(f"{name}={counts.get(name, 0)}" for name in ("bogus", "sn")))
    print(f"[HMT] hosts(real source_ids)={len(hosts)} nights={len(summary['nights'])} "
          f"groups={len({sample.group_id for sample in samples})}")
    print(f"[HMT] name generations: {dict(generations)}")
    if rejected:
        print(f"[HMT] REJECTED: {dict(rejected)}")
        for name in examples.get("name_directory_conflict", [])[:4]:
            print(f"[HMT]        {name}")
    if notes:
        print(f"[HMT] info: {dict(notes)}")
    return samples, summary


def configure_eligibility(
    samples: list[Sample],
    include_unreviewed: bool,
    min_verified_bogus: int,
    include_unverified_real: bool = False,
) -> dict[str, Any]:
    verified_count = sum(s.binary_label == 0 and s.label_source == "auto_verified_clear" for s in samples)
    trusted_count = sum(
        s.binary_label == 0 and s.label_source in TRUSTED_BOGUS_SOURCES
        for s in samples
    )
    use_unreviewed = bool(include_unreviewed)
    if trusted_count < min_verified_bogus:
        use_unreviewed = True
        print(f"[WARN] trusted bogus={trusted_count} < {min_verified_bogus};启用 auto_unreviewed weight=0.3")
    withheld: Counter = Counter()
    for sample in samples:
        trusted_bogus = sample.binary_label == 0 and sample.label_source in TRUSTED_BOGUS_SOURCES
        unverified_real = (
            sample.binary_label == 1
            and sample.label_source in UNVERIFIED_REAL_SOURCES
        )
        sample.evaluation_eligible = sample.binary_label == 1 or trusted_bogus
        if unverified_real and not include_unverified_real:
            # Withheld from TRAINING only; still evaluated, and still labelled
            # real.  See UNVERIFIED_REAL_SOURCES for why it is not made bogus.
            sample.training_eligible = False
            withheld[sample.label_source] += 1
        else:
            sample.training_eligible = (
                sample.binary_label == 1 or trusted_bogus
                or (use_unreviewed and sample.label_source == "auto_unreviewed")
            )
    print(
        "[DATA] policy: real=all reliable, bogus=trusted reviewed sources "
        f"({','.join(sorted(TRUSTED_BOGUS_SOURCES))})"
        + (" + auto_unreviewed(0.3)" if use_unreviewed else "")
    )
    if withheld:
        print(
            "[DATA] withheld from TRAINING (catalogue position match, discovery "
            f"date unverified): {dict(withheld)} = {sum(withheld.values())} real "
            "samples. They stay labelled real and stay in evaluation; relabelling "
            "them bogus is forbidden (they are mostly genuine). "
            "Pass --include-unverified-real once the dates are checked."
        )
    return {"verified_bogus": verified_count, "trusted_bogus": trusted_count,
            "trusted_bogus_sources": sorted(TRUSTED_BOGUS_SOURCES), "include_unreviewed": use_unreviewed,
            "unverified_real_sources": sorted(UNVERIFIED_REAL_SOURCES),
            "include_unverified_real": bool(include_unverified_real),
            "unverified_real_withheld": dict(withheld),
            "unverified_real_withheld_count": int(sum(withheld.values())),
            "strong_eval_count": sum(s.evaluation_eligible for s in samples),
            "training_count": sum(s.training_eligible for s in samples)}


def _split_cost(assignments: dict[str, str], groups: dict[str, list[Sample]], ratios: tuple[float, float, float]) -> float:
    names = ("train", "val", "test")
    total = sum(len(items) for items in groups.values())
    strong_total = sum(s.evaluation_eligible for items in groups.values() for s in items)
    real_total = sum(s.evaluation_eligible and s.binary_label == 1 for items in groups.values() for s in items)
    cost = 0.0
    for name, ratio in zip(names, ratios):
        items = [s for gid, group in groups.items() if assignments[gid] == name for s in group]
        target = max(1.0, total * ratio)
        cost += 1.5 * ((len(items) - target) / target) ** 2
        strong = sum(s.evaluation_eligible for s in items)
        cost += 2.0 * ((strong - max(1.0, strong_total * ratio)) / max(1.0, strong_total * ratio)) ** 2
        real = sum(s.evaluation_eligible and s.binary_label == 1 for s in items)
        real_target = max(1.0, real_total * ratio)
        cost += 8.0 * ((real - real_target) / real_target) ** 2
        if name in {"val", "test"} and real == 0:
            cost += 1000.0
        nights = len({s.night for s in items})
        if name in {"val", "test"} and nights < 2:
            cost += 100.0 * (2 - nights)
    return cost


def split_by_group(samples: list[Sample], val_ratio: float, test_ratio: float, seed: int) -> tuple[list[Sample], list[Sample], list[Sample], dict[str, Any]]:
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.group_id].append(sample)
    if len(groups) < 3:
        raise RuntimeError(f"安全 group split 至少需要 3 个 group，当前只有 {len(groups)}")
    ratios = (1.0 - val_ratio - test_ratio, val_ratio, test_ratio)
    group_ids = sorted(groups)
    best: tuple[float, dict[str, str]] | None = None
    for attempt in range(max(512, min(10000, len(group_ids) * 20))):
        shuffled = list(group_ids)
        random.Random(seed + attempt * 104729).shuffle(shuffled)
        assignment: dict[str, str] = {}
        for index, gid in enumerate(shuffled):
            value = random.Random(seed + attempt * 1009 + index).random()
            assignment[gid] = "train" if value < ratios[0] else ("val" if value < ratios[0] + ratios[1] else "test")
        if set(assignment.values()) != {"train", "val", "test"}:
            continue
        score = _split_cost(assignment, groups, ratios)
        if best is None or score < best[0]:
            best = (score, assignment)
    if best is None:
        raise RuntimeError("无法构造安全 grouped split；没有 fallback random split")
    assignment = best[1]
    for sample in samples:
        sample.split = assignment[sample.group_id]
    splits = tuple([s for s in samples if s.split == name] for name in ("train", "val", "test"))
    group_sets = [{s.group_id for s in split} for split in splits]
    source_sets = [{s.source_id for s in split if s.source_id} for split in splits]
    group_leakage = bool((group_sets[0] & group_sets[1]) or (group_sets[0] & group_sets[2]) or (group_sets[1] & group_sets[2]))
    source_leakage = bool((source_sets[0] & source_sets[1]) or (source_sets[0] & source_sets[2]) or (source_sets[1] & source_sets[2]))
    if group_leakage or source_leakage:
        raise AssertionError(f"split leakage: group={group_leakage} source={source_leakage}")
    train, val, test = splits
    real_val = sum(s.evaluation_eligible and s.binary_label == 1 for s in val)
    real_test = sum(s.evaluation_eligible and s.binary_label == 1 for s in test)
    if real_val < 10 or real_test < 15:
        print(f"[WARN] grouped split real counts below guidance: val={real_val}, test={real_test}")
    split_summary = {
        "group_count": len(groups), "group_leakage": False, "source_leakage": False,
        "split_counts": {n: len(split) for n, split in zip(("train", "val", "test"), splits)},
        "split_strong_counts": {n: sum(s.evaluation_eligible for s in split) for n, split in zip(("train", "val", "test"), splits)},
        "split_real_counts": {n: sum(s.evaluation_eligible and s.binary_label == 1 for s in split) for n, split in zip(("train", "val", "test"), splits)},
        "split_nights": {n: sorted({s.night for s in split}) for n, split in zip(("train", "val", "test"), splits)},
    }
    print(f"[SPLIT] group-safe train={len(train)} val={len(val)} test={len(test)} | real(strong)={split_summary['split_real_counts']}")
    print(f"[SPLIT] nights={ {name: len(days) for name, days in split_summary['split_nights'].items()} }")
    return train, val, test, split_summary


def save_manifest(samples: Iterable[Sample], path: Path) -> None:
    fields = ["split", "path", "binary_label", "subtype", "night", "field", "exposure_group", "source_id", "label_source", "sample_weight", "group_id", "provenance_key", "candidate_id", "evaluation_eligible", "training_eligible", "domain"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for sample in samples:
            row = sample.manifest_row(); writer.writerow({field: row.get(field, "") for field in fields})


def build_model(arch: str = "resnet18", num_classes: int = 2) -> nn.Module:
    if arch != "resnet18":
        raise ValueError("本轮只允许 resnet18，以确保完整继承 HMT/PSP checkpoint")
    model = models.resnet18(weights=None); model.fc = nn.Linear(model.fc.in_features, num_classes); return model


def _checkpoint_state(checkpoint: Any) -> dict[str, Any]:
    if not isinstance(checkpoint, dict):
        return checkpoint
    return checkpoint.get("state") or checkpoint.get("model_state") or checkpoint


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {path}")
    try:
        payload = torch.load(str(path), map_location=device, weights_only=True)
    except TypeError as exc:
        raise RuntimeError("当前 PyTorch 不支持安全的 weights_only checkpoint 加载；请升级 PyTorch") from exc
    return payload if isinstance(payload, dict) else {"state": payload}


def load_hmt_backbone(model: nn.Module, checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = load_checkpoint(checkpoint_path, device)
    raw_state = _checkpoint_state(checkpoint)
    clean = {(key[7:] if str(key).startswith("module.") else str(key)): value for key, value in raw_state.items()}
    model_state = model.state_dict()
    missing = sorted(set(model_state) - set(clean))
    unexpected = sorted(set(clean) - set(model_state))
    mismatch = [key for key in model_state if key in clean and tuple(model_state[key].shape) != tuple(clean[key].shape)]
    if missing or unexpected or mismatch:
        raise RuntimeError(f"HMT checkpoint 不能完整继承 ResNet18: missing={missing[:8]} unexpected={unexpected[:8]} shape_mismatch={mismatch[:8]}")
    if not any(key.startswith("fc.") for key in clean):
        raise RuntimeError("HMT checkpoint 缺少 fc，拒绝静默随机初始化")
    model.load_state_dict(clean, strict=True)
    print(f"[LOAD] strict=True complete ResNet18 inherited from {checkpoint_path}")
    print("[LOAD] FC inherited: fc.weight and fc.bias loaded; no random head warmup")
    return checkpoint


def checkpoint_data_config(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        args = vars(args) if hasattr(args, "__dict__") else {}
    data = args.get("data") or {}
    if not isinstance(data, dict):
        data = {}
    if not data.get("mean") or not data.get("std"):
        print("[WARN] checkpoint.args.data 缺失 mean/std，使用现有 fallback；不得重新计算 NEXT 统计量")
    mean = tuple(float(value) for value in data.get("mean", FALLBACK_MEAN))
    std = tuple(float(value) for value in data.get("std", FALLBACK_STD))
    order = tuple(int(value) for value in data.get("channel_order", (0, 1, 2)))
    if sorted(order) != [0, 1, 2]:
        raise ValueError(f"checkpoint channel_order 非法: {order}")
    resize = int(data.get("resize", 224) or 224)
    result = {"mean": mean, "std": std, "channel_order": order, "resize": resize}
    offsets = data.get("channel_a_offset_by_domain")
    if isinstance(offsets, dict) and offsets:
        # Round-tripped so re-scoring this checkpoint applies the same
        # per-domain channel-A alignment it was trained with.  Inference feeds
        # the target domain only, whose offset is absent (i.e. zero).
        result["channel_a_offset_by_domain"] = {
            str(key): float(value) for key, value in offsets.items()}
    print(f"[CFG] checkpoint args.data: mean={mean} std={std} channel_order={order} resize={resize}")
    return result


def _channel_a_offsets_from_train(
    train_samples: Sequence[Sample], target_domain: str, run_dir: Path
) -> tuple[dict[str, float], dict[str, Any]]:
    """Measure how far each domain's channel A sits from the target domain's.

    Channel A is the only channel the two domains genuinely disagree about.
    Measured means over the corpus (in 0-1 units): HMT 0.263, pseudo-flat 0.487,
    while B/C agree to within 0.05 (0.282/0.284 vs 0.239/0.244).  Under the
    checkpoint's inherited constants that puts pseudo-flat's A at +2.48 sigma and
    HMT's at 0.00; under stats recomputed on the target domain it puts HMT's A at
    -2.21 sigma and the target's at 0.00.  Whichever constants are chosen, one
    domain's A is stranded 2.2-2.5 sigma away, and the model then performs on one
    domain only -- which is exactly what every retrain so far has done.

    The spread is NOT the problem: A's standard deviation is 0.089 for HMT and
    0.102 for the target.  Only the zero point differs, so a per-domain OFFSET is
    the smallest change that aligns them, and it leaves the contrast (the SNR cue)
    untouched -- unlike standardising A per domain, which would rescale it.

    The offset is applied at load time, so no dataset is rewritten.  Inference
    only ever feeds the target domain, whose offset is zero by construction, so
    training and serving stay identical.
    """
    from PIL import Image

    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for sample in train_samples:
        try:
            with Image.open(sample.path) as image:
                gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        except Exception:
            continue
        if gray.ndim != 2 or gray.shape[1] % 3:
            continue
        width = gray.shape[1] // 3
        offset, size = (gray.shape[0] - 80) // 2, 80
        if offset < 0:
            continue
        panel = gray[offset:offset + size, 0:width]
        sums[sample.domain] += float(panel.mean())
        counts[sample.domain] += 1
    means = {domain: sums[domain] / counts[domain] for domain in sums if counts[domain]}
    if target_domain not in means:
        raise RuntimeError(f"--align-channel-a 需要目标域 {target_domain!r} 的训练样本，但一个都没有")
    reference = means[target_domain]
    offsets = {domain: (reference - value) * 255.0
               for domain, value in means.items() if domain != target_domain}
    report = {
        "reference_domain": target_domain,
        "channel_a_mean": {domain: round(value, 5) for domain, value in means.items()},
        "samples_per_domain": dict(counts),
        "offset_grey_levels": {domain: round(value, 3) for domain, value in offsets.items()},
        "note": "channel A only; B/C are left on the shared constants because they agree within 0.05",
    }
    print("[ALIGN] channel A reference "
          f"({target_domain}) mean={reference:.5f} over {counts[target_domain]} triplets")
    for domain, value in sorted(means.items()):
        if domain == target_domain:
            continue
        print(f"[ALIGN]   {domain:16} mean={value:.5f} -> A shifted by "
              f"{offsets[domain]:+.2f} grey levels to match")
    _write_json(run_dir / "channel_a_alignment.json", report)
    return offsets, report


def _override_stats_from_training_set(data_cfg: dict[str, Any], train_samples: Sequence[Sample], run_dir: Path, only_domain: str = "") -> dict[str, Any]:
    """Measure mean/std on the real training triplets instead of inheriting PSP's.

    The inherited constants describe the PSP/HMT rendering domain.  Once the
    production domain changes, carrying them over leaves every channel wrongly
    centred: measured on the shipped pseudo-flat data, the A channel sits about
    2.6 sigma away from the constant it is normalised by.

    ``only_domain`` restricts the measurement to ONE domain, and it matters as
    soon as a helper domain is in the mix: measured over a combined set the
    statistics are dominated by whichever domain has more files, which would
    hand back roughly the inherited constants and change nothing about the
    domain that production actually feeds.  Measuring the target domain alone
    puts it at zero mean / unit variance, and -- because the checkpoint stores
    these very constants for inference -- keeps training and serving identical.

    Statistics are taken from TRAIN only, so validation and test stay unseen.
    """
    from PIL import Image
    considered = [s for s in train_samples if not only_domain or s.domain == only_domain]
    if only_domain and not considered:
        raise RuntimeError(
            f"--recompute-stats 指定了 domain={only_domain!r}，但训练集里一个这样的样本都没有")
    channels: list[list[np.ndarray]] = [[], [], []]
    for sample in considered:
        try:
            with Image.open(sample.path) as image:
                gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        except Exception:
            continue
        if gray.ndim != 2 or gray.shape[1] % 3:
            continue
        width = gray.shape[1] // 3
        # Both sheet shapes land here: 540x180 crops the centre 80 of each 180
        # panel, 240x80 has 80-wide panels so the offset is 0 (identity).
        offset, size = (gray.shape[0] - 80) // 2, 80
        if offset < 0:
            continue
        for index in range(3):
            crop = gray[:, index * width:(index + 1) * width]
            channels[index].append(crop[offset:offset + size, offset:offset + size].ravel())
    if not channels[0]:
        raise RuntimeError("--recompute-stats: no training pixels could be read")
    mean: list[float] = []
    std: list[float] = []
    for index in range(3):
        values = np.concatenate(channels[index])
        mean.append(float(values.mean()))
        std.append(float(values.std()) or 1e-6)
    print(f"[CFG] recomputed from {len(channels[0])} training triplets "
          f"(centre 80x80 of each panel)")
    print(f"      inherited mean={[round(v, 4) for v in data_cfg['mean']]}"
          f" std={[round(v, 4) for v in data_cfg['std']]}")
    print(f"      measured  mean={[round(v, 4) for v in mean]}"
          f" std={[round(v, 4) for v in std]}")
    _write_json(run_dir / "recomputed_stats.json", {
        "source": "train split, centre 80x80 of each panel",
        "n_triplets": len(channels[0]),
        "inherited": {"mean": list(data_cfg["mean"]), "std": list(data_cfg["std"])},
        "measured": {"mean": mean, "std": std},
    })
    return {**data_cfg, "mean": tuple(mean), "std": tuple(std)}


class NextTripletDataset(Dataset):
    """One three-panel sheet -> three ``crop``-sized panels -> checkpoint resize.

    Panel geometry is derived from the sheet instead of being pinned to
    ``540x180``.  Two shapes are in service:

    * ``540x180`` -- NEXT machine-domain triplets.  Each 180x180 panel is
      cropped to its centre 80x80 (offset 50).
    * ``240x80`` -- HMT / PSP (``SCANN/dataset``).  The panels *are* 80x80, so
      the crop is the identity (offset 0): left=diff, middle=new, right=ref,
      the same channel order NEXT uses, so no remap is needed.

    The second shape is not a convenience.  The HMT/PSP checkpoint this model
    descends from (``shared/model/scann/scann_hmt_psp_*.pth``) was trained on
    exactly these ``240x80`` triplets -- its ``args.data.root_dir`` is
    ``dataset`` -- with ``resize=224`` and ``channel_order=[0, 1, 2]``.  Reading
    them at native size therefore reproduces the backbone's original input.

    Never upscale them to ``540x180`` instead: the 180-panel centre crop would
    then land on the middle ``80 / 2.25 ~ 36`` native pixels, reframing the
    field and changing the PSF scale by 2.25x.
    """

    def __init__(self, samples: Sequence[Sample], data_cfg: dict[str, Any], split: str, augmentation: bool = False, adapter: bool = False):
        self.samples, self.split = list(samples), split
        self.resize, self.channel_order = int(data_cfg["resize"]), tuple(data_cfg["channel_order"])
        self.mean, self.std = tuple(data_cfg["mean"]), tuple(data_cfg["std"])
        self.augmentation, self.adapter = bool(augmentation), bool(adapter)
        # Centre crop, in pixels per panel.  80 is the contract shared with
        # production (``candidate_review._patch_with_clip`` defaults to size=80)
        # and with every NEXT-TL checkpoint so far; 180 disables the crop and
        # feeds the whole panel, which reframes the field by 2.25x.  Read from the
        # train config so every call site -- training, validation, scoring,
        # baselines -- uses one value instead of each hardcoding its own.
        self.crop = int(data_cfg.get("train_crop", 80) or 80)
        # Per-domain offset applied to channel A at load time (see
        # _channel_a_offsets_from_train).  Empty when alignment is off.
        self.channel_a_offsets = dict(data_cfg.get("channel_a_offset_by_domain") or {})
        self.resize_tf = transforms.Resize((self.resize, self.resize))
        self.normalize = transforms.Normalize(list(self.mean), list(self.std))

    def __len__(self) -> int:
        return len(self.samples)

    def _read_triplet(self, path: str, domain: str = "") -> list[Image.Image]:
        with Image.open(path) as image:
            gray = image.convert("L")
            width, height = gray.size
            panel = width // 3
            if panel * 3 != width or height != panel:
                raise ValueError(
                    "期望三联图（三格等宽的正方形面板，如 540x180 或 240x80），"
                    f"实际 {gray.size}: {path}"
                )
            # The crop never exceeds one panel.  HMT/PSP panels ARE 80x80, so their
            # crop is the identity by construction; a train_crop larger than the
            # panel must leave them alone rather than fail a size check.
            crop = min(int(self.crop), panel)
            offset = (panel - crop) // 2
            parts = []
            for index in range(3):
                part = gray.crop((index * panel, 0, (index + 1) * panel, panel))
                parts.append(
                    part.crop((offset, offset, offset + crop, offset + crop)).copy()
                )
        shift = self.channel_a_offsets.get(domain, 0.0) if domain else 0.0
        if shift:
            # Panel 0 is channel A by the render contract; the offset aligns this
            # domain's "no signal" level with the target domain's.  Applied before
            # channel_order reorders the panels.
            values = np.asarray(parts[0], dtype=np.float32) + float(shift)
            parts[0] = Image.fromarray(
                np.rint(np.clip(values, 0.0, 255.0)).astype(np.uint8), mode="L")
        return [parts[index] for index in self.channel_order]

    def _adapt_image(self, image: Image.Image, channel: int) -> Image.Image:
        values = np.asarray(image, dtype=np.float32) / 255.0
        source_mean, source_std = float(values.mean()), max(float(values.std()), 1.0 / 255.0)
        mapped = (values - source_mean) * (float(self.std[channel]) / source_std) + float(self.mean[channel])
        return Image.fromarray(np.rint(np.clip(mapped, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        parts = self._read_triplet(sample.path, sample.domain)
        if self.adapter:
            parts = [self._adapt_image(part, channel) for channel, part in enumerate(parts)]
        x = torch.cat([TF.to_tensor(self.resize_tf(part)) for part in parts], dim=0)
        if self.augmentation and self.split == "train":
            # One 3-channel tensor guarantees synchronous spatial transforms.
            if random.random() < 0.5: x = TF.hflip(x)
            if random.random() < 0.5: x = TF.vflip(x)
            k = random.randint(0, 3)
            if k: x = torch.rot90(x, k, dims=[1, 2])
            x = TF.adjust_brightness(x, random.uniform(0.8, 1.2))
            x = TF.adjust_contrast(x, random.uniform(0.8, 1.2))
        return self.normalize(x), torch.tensor(sample.binary_label, dtype=torch.long)


class DatasetWithIndex(Dataset):
    def __init__(self, dataset: NextTripletDataset): self.dataset = dataset
    def __len__(self) -> int: return len(self.dataset)
    def __getitem__(self, index: int):
        tensor, label = self.dataset[index]; return tensor, label, index


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0): super().__init__(); self.gamma = float(gamma)
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logp, p = torch.log_softmax(logits, dim=1), torch.softmax(logits, dim=1)
        logp_t, p_t = logp.gather(1, targets[:, None]).squeeze(1), p.gather(1, targets[:, None]).squeeze(1)
        return (-((1.0 - p_t) ** self.gamma) * logp_t).mean()


def apply_domain_balance(samples: Sequence[Sample], target_domain: str, share: float) -> dict[str, Any]:
    """Give the target domain a fixed share of each class's sampling mass.

    ``build_sampler`` sets the real:bogus ratio from ``target_probability`` and
    then lets ``sample_weight`` decide the split *inside* each class, so leaving
    weights at 1.0 makes every domain's share proportional to its file count.
    With 74 pseudo-flat samples against 4064 HMT ones the production domain
    would receive about 1% of the gradient -- the model would learn HMT's
    artifacts and the target domain would barely move, which is the whole point
    of the run.

    Solving the two constraints together -- target share ``= s`` and the class
    total left at ``M`` -- gives ``scale_target = s*M/Bt`` and
    ``scale_other = (1-s)*M/Bo``.  Scaling BOTH sides is what keeps the
    real:bogus ratio the sampler was configured with exactly intact; scaling
    only the target side silently moves it (measured: a 0.25 request landed at
    0.202).

    Returns a per-class report; a class that exists in only one domain is left
    alone, because there is nothing to balance.
    """
    share = min(max(float(share), 0.0), 1.0)
    report: dict[str, Any] = {"target_domain": target_domain, "requested_share": share}
    if share <= 0.0:
        report["applied"] = False
        print("[DOMAIN] --domain-balance 未开启；目标域占比将只由文件数决定")
        for label, name in ((1, "real"), (0, "bogus")):
            group = [s for s in samples if s.binary_label == label]
            if group:
                hit = sum(1 for s in group if s.domain == target_domain)
                report[f"{name}_target_share_before"] = hit / len(group)
                print(f"[DOMAIN] {name:5} n={len(group):5} target-domain={hit:5} "
                      f"({100.0 * hit / len(group):.2f}%)")
        return report
    per_class: dict[str, Any] = {}
    for label, name in ((1, "real"), (0, "bogus")):
        group = [s for s in samples if s.binary_label == label]
        target = [s for s in group if s.domain == target_domain]
        other = [s for s in group if s.domain != target_domain]
        if not target or not other:
            per_class[name] = {"n": len(group), "target": len(target), "applied": False}
            continue
        mass_target = sum(s.sample_weight for s in target)
        mass_other = sum(s.sample_weight for s in other)
        mass_total = mass_target + mass_other
        scale_target = share * mass_total / max(mass_target, 1e-12)
        scale_other = (1.0 - share) * mass_total / max(mass_other, 1e-12)
        for sample in target:
            sample.sample_weight *= scale_target
        for sample in other:
            sample.sample_weight *= scale_other
        per_class[name] = {
            "n": len(group), "target": len(target), "applied": True,
            "target_weight_scale": scale_target, "other_weight_scale": scale_other,
            "class_mass_before": mass_total,
            "class_mass_after": mass_target * scale_target + mass_other * scale_other,
            "target_share_after": (mass_target * scale_target)
            / (mass_target * scale_target + mass_other * scale_other),
        }
        item = per_class[name]
        print(f"[DOMAIN] {name:5} n={len(group):5} target-domain={len(target):5} "
              f"weight x{item['target_weight_scale']:.3f} (other x{item['other_weight_scale']:.3f}) "
              f"-> target share {100.0 * item['target_share_after']:.1f}%, "
              f"class mass {item['class_mass_before']:.0f} -> {item['class_mass_after']:.0f}")
    report["applied"] = True
    report["per_class"] = per_class
    return report


def build_sampler(samples: Sequence[Sample], batch_size: int, real_ratio: float = 0.25) -> WeightedRandomSampler:
    counts = Counter(sample.binary_label for sample in samples)
    if counts.get(0, 0) == 0 or counts.get(1, 0) == 0:
        raise RuntimeError(f"训练集必须同时包含 bogus/real，当前 {dict(counts)}")
    real_share = min(max(float(real_ratio), 0.01), 0.9)
    target_probability = {1: real_share, 0: 1.0 - real_share}
    weights = [target_probability[sample.binary_label] / counts[sample.binary_label] * sample.sample_weight for sample in samples]
    expected_real = sum(w for s, w in zip(samples, weights) if s.binary_label == 1) / sum(weights)
    print(f"[SAMPLER] target real:bogus={real_share:.2f}:{1 - real_share:.2f}; expected real={expected_real:.3f} (about {round(batch_size * expected_real)}/{batch_size} real); counts={dict(counts)}")
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(samples), replacement=True)


def set_trainable_stage(model: nn.Module, stage: str) -> None:
    """Set gradients and BatchNorm modes together; frozen BN stats never move."""
    prefixes = {
        "A": ("layer4.", "fc."),
        "B": ("layer3.", "layer4.", "fc."),
        "C": ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.", "layer4.", "fc."),
    }[stage]
    for name, parameter in model.named_parameters():
        parameter.requires_grad = any(name.startswith(prefix) for prefix in prefixes)
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(parameter.requires_grad for parameter in module.parameters(recurse=False)):
                module.eval()
    frozen_bn = sum(isinstance(m, nn.modules.batchnorm._BatchNorm) and not m.training for m in model.modules())
    print(f"[STAGE {stage}] trainable_params={sum(p.numel() for p in model.parameters() if p.requires_grad)} frozen_BN={frozen_bn}")


def make_optimizer(model: nn.Module, stage: str, args: argparse.Namespace) -> optim.Optimizer:
    set_trainable_stage(model, stage)
    groups = {
        "A": [("layer4.", args.lr_layer4), ("fc.", args.lr_fc)],
        "B": [("layer3.", args.lr_layer3), ("layer4.", args.lr_layer4), ("fc.", args.lr_fc)],
        "C": [("conv1.", args.lr_layer1), ("bn1.", args.lr_layer1), ("layer1.", args.lr_layer1), ("layer2.", args.lr_layer2), ("layer3.", args.lr_layer3), ("layer4.", args.lr_layer4), ("fc.", args.lr_fc / 2.0)],
    }[stage]
    parameter_groups = []
    for prefix, lr in groups:
        parameters = [p for name, p in model.named_parameters() if name.startswith(prefix) and p.requires_grad]
        if parameters: parameter_groups.append({"params": parameters, "lr": float(lr)})
    if not parameter_groups: raise RuntimeError(f"stage {stage} 没有可训练参数")
    return optim.AdamW(parameter_groups, weight_decay=float(args.weight_decay))


def autocast_context(enabled: bool):
    if not enabled: return nullcontext()
    try: return torch.amp.autocast(device_type="cuda", enabled=True)
    except (AttributeError, TypeError): return torch.cuda.amp.autocast(enabled=True)


def grad_scaler(enabled: bool):
    try: return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError): return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def collect_model_outputs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval(); probabilities, labels, indices = [], [], []
    for x, y, index in loader:
        probabilities.append(torch.softmax(model(x.to(device, non_blocking=True)), dim=1).cpu().numpy())
        labels.append(y.numpy()); indices.append(index.numpy())
    if not probabilities: raise RuntimeError("评估 DataLoader 为空")
    return np.concatenate(probabilities), np.concatenate(labels), np.concatenate(indices)


def scores_for_samples(model: nn.Module, samples: Sequence[Sample], data_cfg: dict[str, Any], device: torch.device, batch_size: int, adapter: bool = False) -> tuple[np.ndarray, np.ndarray]:
    dataset = NextTripletDataset(samples, data_cfg, split="eval", augmentation=False, adapter=adapter)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    model.eval(); score_parts, probability_parts = [], []
    with torch.no_grad():
        for x, _ in loader:
            probabilities = torch.softmax(model(x.to(device, non_blocking=True)), dim=1).cpu().numpy()
            probability_parts.append(probabilities); score_parts.append(probabilities[:, 1])
    if not score_parts: raise RuntimeError("没有可推理样本")
    return np.concatenate(score_parts), np.concatenate(probability_parts)


def _confusion(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    prediction, real = scores >= threshold, labels.astype(bool)
    return int(np.sum(~prediction & ~real)), int(np.sum(prediction & ~real)), int(np.sum(~prediction & real)), int(np.sum(prediction & real))


def _basic_rates(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    real_count, bogus_count = tp + fn, tn + fp
    recall, precision, fpr = tp / max(real_count, 1), tp / max(tp + fp, 1), fp / max(bogus_count, 1)
    return {"real_recall": float(recall), "real_precision": float(precision), "bogus_fpr": float(fpr), "bogus_rejection_rate": float(tn / max(bogus_count, 1)), "bogus_fp_per_1000": float(1000 * fpr), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def select_threshold(scores: np.ndarray, labels: np.ndarray, target_recall: float) -> dict[str, Any]:
    thresholds = np.unique(np.concatenate([scores.astype(np.float64), np.asarray([0.0, 1.0])]))
    records = []
    for threshold in thresholds:
        records.append({"threshold": float(threshold), **_basic_rates(*_confusion(scores, labels, float(threshold)))})
    eligible = [record for record in records if record["real_recall"] + 1e-12 >= target_recall]
    if eligible:
        selected, mode = min(eligible, key=lambda item: (item["bogus_fpr"], -item["threshold"])), "target_recall_met"
    else:
        selected, mode = min(records, key=lambda item: (-item["real_recall"], item["bogus_fpr"], -item["threshold"])), "target_recall_unmet_max_recall_fallback"
    return {"mode": mode, "target_recall": float(target_recall), "selected": selected, "candidates": records}


def metrics_at_threshold(scores: np.ndarray, labels: np.ndarray, samples: Sequence[Sample], threshold: float) -> dict[str, Any]:
    metrics = {"threshold": float(threshold), **_basic_rates(*_confusion(scores, labels, threshold))}
    metrics["pr_auc"] = float(average_precision_score(labels, scores)) if average_precision_score is not None and len(np.unique(labels)) > 1 else float("nan")
    # Fixed deployment gates: what the review/alerts pipeline actually uses.
    metrics["gate_metrics"] = {
        f"{gate:.2f}": {"threshold": float(gate), **_basic_rates(*_confusion(scores, labels, gate))}
        for gate in GATE_THRESHOLDS
    }
    predictions = scores >= threshold
    subtype_metrics, per_night = {}, {}
    for subtype in ["sn", "var", "asteroid"]:
        mask = np.asarray([s.subtype == subtype for s in samples], dtype=bool); total = int(mask.sum()); hit = int(np.sum(predictions[mask]))
        subtype_metrics[subtype] = {"count": total, "recall": float(hit / total) if total else None, "predicted_real": hit}
    for night in sorted({s.night for s in samples}):
        mask = np.asarray([s.night == night for s in samples], dtype=bool)
        item = _basic_rates(*_confusion(scores[mask], labels[mask], threshold))
        item["bogus_count"], item["real_count"] = int(np.sum(labels[mask] == 0)), int(np.sum(labels[mask] == 1)); per_night[night] = item
    metrics["subtype_metrics"], metrics["per_night"] = subtype_metrics, per_night
    return metrics


def operating_points(scores: np.ndarray, labels: np.ndarray, target_recalls: Sequence[float]) -> dict[str, Any]:
    return {str(target): select_threshold(scores, labels, float(target))["selected"] for target in target_recalls}


def choose_threshold(scores: np.ndarray, labels: np.ndarray, rule: str, target_recall: float) -> float:
    """Stored operating threshold of a checkpoint.

    ``target_recall`` is the historical rule: the lowest threshold that still
    reaches the recall target, which on a handful of validation reals collapses
    onto the single lowest real score (run_20260914_113040 stored 0.0015 and
    therefore flagged every candidate).  ``f2`` and ``youden`` pick a balanced
    point that stays meaningful in the review report.
    """
    if rule == "target_recall":
        return float(select_threshold(scores, labels, target_recall)["selected"]["threshold"])
    thresholds = np.unique(np.concatenate([scores.astype(np.float64), np.asarray([0.0, 1.0])]))
    best_threshold, best_key = 0.5, None
    for threshold in thresholds:
        tn, fp, fn, tp = _confusion(scores, labels, float(threshold))
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        if rule == "f2":
            key = 0.0 if (recall <= 0.0 or precision <= 0.0) else 5.0 * precision * recall / (4.0 * precision + recall)
        else:
            specificity = tn / max(tn + fp, 1)
            key = recall + specificity - 1.0
        if best_key is None or key > best_key + 1e-12:
            best_key, best_threshold = key, float(threshold)
    return best_threshold


def _better(metrics: dict[str, Any], best: dict[str, Any] | None, target_recall: float, min_delta: float, metric: str = "pr_auc") -> bool:
    """Is ``metrics`` a better validation model than ``best``?

    ``pr_auc`` (default) ranks models by average precision over the whole score
    range.  The legacy ``fpr_at_recall`` rule only looks at the single
    threshold that happens to reach the target recall on a handful of
    validation reals; in run_20260914_111835 that rule selected an epoch with
    val PR-AUC 0.349 while a much better ranking epoch (0.571) was discarded.
    """
    if best is None: return True
    current_met = metrics["real_recall"] + 1e-12 >= target_recall
    best_met = best["real_recall"] + 1e-12 >= target_recall
    current_fpr, best_fpr = float(metrics["bogus_fpr"]), float(best["bogus_fpr"])
    if metric == "pr_auc":
        # Ranking quality alone decides.  The recall target must NOT act as a
        # wildcard here: an epoch that happens to touch 98% recall on a handful
        # of validation reals used to outrank a far better ranking epoch (seed
        # 44: PR-AUC 0.496 beat 0.615 and stored threshold 0.112).
        current_pr, best_pr = _finite(metrics.get("pr_auc"), -1.0), _finite(best.get("pr_auc"), -1.0)
        if abs(current_pr - best_pr) > min_delta: return current_pr > best_pr
        if current_met != best_met: return current_met
        return current_fpr < best_fpr - min_delta
    if current_met != best_met: return current_met
    if current_met: return current_fpr < best_fpr - min_delta
    return metrics["real_recall"] > best["real_recall"] + min_delta or (abs(metrics["real_recall"] - best["real_recall"]) <= min_delta and current_fpr < best_fpr - min_delta)


def _finite(value: Any, default: float = 0.0) -> float:
    """Float value that never returns NaN/inf (NaN is truthy and poisons `or`)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _strong_samples(samples: Sequence[Sample]) -> list[Sample]: return [sample for sample in samples if sample.evaluation_eligible]


def run_baseline(name: str, model: nn.Module, val_samples: Sequence[Sample], test_samples: Sequence[Sample], data_cfg: dict[str, Any], device: torch.device, batch_size: int, adapter: bool, target_recall: float, run_dir: Path, threshold_rule: str = "f2") -> dict[str, Any]:
    val, test = _strong_samples(val_samples), _strong_samples(test_samples)
    val_scores, _ = scores_for_samples(model, val, data_cfg, device, batch_size, adapter=adapter)
    test_scores, test_probabilities = scores_for_samples(model, test, data_cfg, device, batch_size, adapter=adapter)
    val_labels, test_labels = np.asarray([s.binary_label for s in val]), np.asarray([s.binary_label for s in test])
    threshold = choose_threshold(val_scores, val_labels, threshold_rule, target_recall)
    selected = select_threshold(val_scores, val_labels, target_recall)
    payload = {"model": name, "adapter": "candidate_patch_moment_match_v2" if adapter else "none", "threshold_selection": selected,
               "validation_metrics_at_selected_threshold": metrics_at_threshold(val_scores, val_labels, val, threshold),
               "test_metrics": metrics_at_threshold(test_scores, test_labels, test, threshold), "test_count": len(test)}
    _write_json(run_dir / ("baseline_hmt_adapter_on.json" if adapter else "baseline_hmt_adapter_off.json"), payload)
    return {"payload": payload, "test_samples": test, "test_scores": test_scores, "test_probabilities": test_probabilities}


def smoke_test(model: nn.Module, train_loader: DataLoader, criterion: nn.Module, device: torch.device, amp: bool) -> None:
    set_trainable_stage(model, "A")
    batch = next(iter(train_loader), None)
    if batch is None: raise RuntimeError("smoke test: train loader 为空")
    x, labels = batch; x, labels = x.to(device), labels.to(device); model.zero_grad(set_to_none=True)
    with autocast_context(amp): loss = criterion(model(x), labels)
    loss.backward(); model.zero_grad(set_to_none=True); print(f"[SMOKE] 1 batch forward/backward OK; batch={len(labels)} loss={float(loss.item()):.5f}")


def _checkpoint_payload(model: nn.Module, threshold: float, val_metrics: dict[str, Any], epoch: int, stage: str, args: argparse.Namespace, data_cfg: dict[str, Any], checkpoint_path: Path, split_manifest: Path, dataset_fingerprint: str) -> dict[str, Any]:
    return {"state": {key: value.detach().cpu() for key, value in model.state_dict().items()}, "threshold": float(threshold), "num_classes": 2, "class_names": list(CLASS_NAMES), "metrics": _native(val_metrics), "epoch": int(epoch), "stage": stage,
            "model_role": "next", "model_family": "NEXT-TL", "task": "real_vs_bogus", "input_domain": "next_machine_80x80", "input_adapter": "none", "base_checkpoint": str(checkpoint_path), "base_checkpoint_sha256": _sha256(checkpoint_path), "git_commit": _git_commit(), "dataset_fingerprint": dataset_fingerprint, "split_manifest": str(split_manifest), "created_utc": datetime.now(timezone.utc).isoformat(),
            "args": {"data": {
                "mean": list(data_cfg["mean"]),
                "std": list(data_cfg["std"]),
                "channel_order": list(data_cfg["channel_order"]),
                "resize": int(data_cfg["resize"]),
                # Recorded so a later reader can tell which crop produced this
                # checkpoint; production does not read it (it crops on its own).
                "train_crop": int(data_cfg.get("train_crop", 80) or 80),
                **({"channel_a_offset_by_domain": {
                    str(k): float(v) for k, v in data_cfg["channel_a_offset_by_domain"].items()}}
                   if data_cfg.get("channel_a_offset_by_domain") else {}),
            }, "finetune": vars(args)}}


def train_next_tl(model: nn.Module, args: argparse.Namespace, train_samples: list[Sample], val_samples: list[Sample], data_cfg: dict[str, Any], device: torch.device, run_dir: Path, checkpoint_path: Path, split_manifest: Path, dataset_fingerprint: str) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    train_set = NextTripletDataset(train_samples, data_cfg, "train", augmentation=True, adapter=False)
    val_eval = _strong_samples(val_samples); val_set = DatasetWithIndex(NextTripletDataset(val_eval, data_cfg, "val", augmentation=False, adapter=False))
    sampler = build_sampler(train_samples, args.batch_size, getattr(args, "real_ratio", 0.25))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    criterion = (FocalLoss(args.focal_gamma) if args.loss == "focal" else nn.CrossEntropyLoss()).to(device)
    use_amp = bool(args.amp) and device.type == "cuda"; smoke_test(model, train_loader, criterion, device, use_amp)
    if args.smoke_only: return run_dir / "best_next_tl.pth", {}, []
    history, best_metrics, best_path, best_epoch, best_stage, stale_epochs = [], None, None, -1, "", 0
    scaler, epoch_number = grad_scaler(use_amp), 0
    for stage, stage_epochs in (("A", args.stage_a_epochs), ("B", args.stage_b_epochs), ("C", args.stage_c_epochs)):
        if stage_epochs <= 0: continue
        optimizer = make_optimizer(model, stage, args); scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
        for _ in range(stage_epochs):
            set_trainable_stage(model, stage); total_loss, seen = 0.0, 0
            for x, labels in train_loader:
                x, labels = x.to(device, non_blocking=True), labels.to(device, non_blocking=True); optimizer.zero_grad(set_to_none=True)
                with autocast_context(use_amp): loss = criterion(model(x), labels)
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); total_loss += float(loss.item()) * len(labels); seen += len(labels)
            probabilities, labels_np, index_np = collect_model_outputs(model, val_loader, device); order = np.argsort(index_np); scores, labels_np = probabilities[order, 1], labels_np[order]
            threshold = choose_threshold(scores, labels_np, getattr(args, "threshold_rule", "f2"), args.target_recall); val_metrics = metrics_at_threshold(scores, labels_np, val_eval, threshold)
            selection_score = -float(val_metrics["bogus_fpr"]) if val_metrics["real_recall"] + 1e-12 >= args.target_recall else float(val_metrics["real_recall"]); scheduler.step(selection_score)
            gate = val_metrics.get("gate_metrics", {}).get("0.85", {})
            row = {"epoch": epoch_number, "stage": stage, "train_loss": total_loss / max(seen, 1), "val_threshold": threshold, "val_real_recall": val_metrics["real_recall"], "val_real_precision": val_metrics["real_precision"], "val_bogus_fpr": val_metrics["bogus_fpr"], "val_bogus_rejection_rate": val_metrics["bogus_rejection_rate"], "val_fp_per_1000_bogus": val_metrics["bogus_fp_per_1000"], "val_pr_auc": val_metrics["pr_auc"], "val_recall_at_085": gate.get("real_recall"), "val_fp_at_085": gate.get("fp"), "selection_score": selection_score, "learning_rates": [float(group["lr"]) for group in optimizer.param_groups]}; history.append(row)
            print(f"Ep {epoch_number:03d} [{stage}] loss={row['train_loss']:.4f} PR-AUC={row['val_pr_auc']:.4f} recall={row['val_real_recall']:.3f} bogus_FPR={row['val_bogus_fpr']:.4f} T={threshold:.5f} | gate0.85 recall={gate.get('real_recall')} FP={gate.get('fp')}")
            payload = _checkpoint_payload(model, threshold, val_metrics, epoch_number, stage, args, data_cfg, checkpoint_path, split_manifest, dataset_fingerprint)
            if _better(val_metrics, best_metrics, args.target_recall, args.min_delta, args.select_metric):
                best_metrics, best_epoch, best_stage, best_path, stale_epochs = deepcopy(val_metrics), epoch_number, stage, run_dir / "best_next_tl.pth", 0; torch.save(payload, str(best_path)); print(f"  --> best_next_tl.pth saved (epoch={epoch_number}, stage={stage})")
            else: stale_epochs += 1
            torch.save(payload, str(run_dir / "last.pth")); epoch_number += 1
            if stale_epochs >= args.patience: print(f"[EARLY] stop after epoch {epoch_number - 1}; patience={args.patience}"); break
        if stale_epochs >= args.patience: break
    if best_path is None or best_metrics is None: raise RuntimeError("训练没有产生 best_next_tl.pth")
    _write_json(run_dir / "training_history.json", history)
    with (run_dir / "training_history.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["epoch", "stage", "train_loss", "val_threshold", "val_real_recall", "val_real_precision", "val_bogus_fpr", "val_bogus_rejection_rate", "val_fp_per_1000_bogus", "val_pr_auc", "val_recall_at_085", "val_fp_at_085", "selection_score", "learning_rates"]; writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(history)
    return best_path, {"best_epoch": best_epoch, "best_stage": best_stage, "last_epoch": history[-1]["epoch"], "last_stage": history[-1]["stage"], "best_metrics": best_metrics}, history


def write_predictions(path: Path, samples: Sequence[Sample], scores: np.ndarray, probabilities: np.ndarray, threshold: float, baseline_on: np.ndarray | None = None, baseline_off: np.ndarray | None = None) -> list[dict[str, Any]]:
    rows = []
    for index, sample in enumerate(samples):
        predicted = int(scores[index] >= threshold)
        rows.append({"path": sample.path, "night": sample.night, "field": sample.field, "source_id": sample.source_id, "subtype": sample.subtype, "label_source": sample.label_source, "true_binary_label": int(sample.binary_label), "real_probability": float(probabilities[index, 1]), "bogus_probability": float(probabilities[index, 0]), "predicted_label": predicted, "threshold": float(threshold), "correct": int(predicted == sample.binary_label), "baseline_adapter_on_score": "" if baseline_on is None else float(baseline_on[index]), "baseline_adapter_off_score": "" if baseline_off is None else float(baseline_off[index]), "next_tl_score": float(scores[index])})
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as handle: writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return rows


def write_ranked_csv(path: Path, rows: Sequence[dict[str, Any]], sort_key: str, reverse: bool, limit: int | None = None) -> None:
    output = sorted(rows, key=lambda row: float(row.get(sort_key) or 0.0), reverse=reverse); output = output[:limit] if limit is not None else output
    if not output: path.write_text("path\n", encoding="utf-8-sig"); return
    with path.open("w", newline="", encoding="utf-8-sig") as handle: writer = csv.DictWriter(handle, fieldnames=list(output[0])); writer.writeheader(); writer.writerows(output)


def write_metric_detail_files(run_dir: Path, metrics: dict[str, Any]) -> None:
    _write_json(run_dir / "subtype_metrics.json", metrics.get("subtype_metrics", {}))
    per_night = metrics.get("per_night", {})
    rows = [{"night": night, **values} for night, values in sorted(per_night.items())]
    if rows:
        with (run_dir / "per_night_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    else:
        (run_dir / "per_night_metrics.csv").write_text("night\n", encoding="utf-8-sig")


def compare_payloads(baselines: dict[str, dict[str, Any]], next_test_metrics: dict[str, Any], next_val_metrics: dict[str, Any], target_recall: float, run_dir: Path) -> dict[str, Any]:
    rows = []
    for model_name, payload in (("HMT + adapter ON", baselines["on"]["payload"]), ("HMT raw NEXT", baselines["off"]["payload"]), ("NEXT-TL", {"test_metrics": next_test_metrics, "validation_metrics_at_selected_threshold": next_val_metrics, "adapter": "none"})):
        test, val = payload["test_metrics"], payload["validation_metrics_at_selected_threshold"]; sub = test.get("subtype_metrics", {})
        rows.append({"model": model_name, "adapter": payload.get("adapter", "none"), "threshold": test.get("threshold"), "val_real_recall": val.get("real_recall"), "test_real_recall": test.get("real_recall"), "test_real_precision": test.get("real_precision"), "SN_recall": sub.get("sn", {}).get("recall"), "VAR_recall": sub.get("var", {}).get("recall"), "asteroid_recall": sub.get("asteroid", {}).get("recall"), "bogus_fpr": test.get("bogus_fpr"), "bogus_rejection": test.get("bogus_rejection_rate"), "bogus_fp_per_1000": test.get("bogus_fp_per_1000"), "pr_auc": test.get("pr_auc"), "target_recall": target_recall})
    _write_json(run_dir / "comparison.json", {"target_recall": target_recall, "rows": rows})
    with (run_dir / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle: writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return {"target_recall": target_recall, "rows": rows}


def make_summary(run_dir: Path, args: argparse.Namespace, data_summary: dict[str, Any], split_summary: dict[str, Any], policy: dict[str, Any], training_summary: dict[str, Any], comparison: dict[str, Any], test_metrics: dict[str, Any], unreviewed_count: int, false_negative_count: int, false_positive_count: int, hard_bogus: Sequence[dict[str, Any]], drift_metrics: dict[str, Any] | None = None, block_rows: Sequence[dict[str, Any]] | None = None) -> str:
    rows = comparison["rows"]; next_row = next(row for row in rows if row["model"] == "NEXT-TL"); baselines = [row for row in rows if row["model"] != "NEXT-TL"]; best_baseline = min(baselines, key=lambda row: float(row["bogus_fp_per_1000"] or float("inf")))
    next_recall, next_fp, baseline_fp = float(next_row["test_real_recall"] or 0), float(next_row["bogus_fp_per_1000"] or float("inf")), float(best_baseline["bogus_fp_per_1000"] or float("inf"))
    recommendation = "A. NEXT-TL 明显改善，可进入 shadow test" if next_recall >= args.target_recall and next_fp < baseline_fp * 0.8 else ("B. 有改善但真实源召回不稳定，需要继续收集/清洗" if next_fp < baseline_fp else "C. 没有可靠改善，不建议进入 shadow test")
    def fmt(value: Any, digits: int = 4) -> str:
        return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{float(value):.{digits}f}"
    trusted_sources = ",".join(policy.get("trusted_bogus_sources", []))
    _withheld = int(policy.get("unverified_real_withheld_count", 0) or 0)
    _withheld_note = (
        f"; withheld from TRAINING (catalogue position match, discovery date "
        f"unverified): **{_withheld}** real samples "
        f"`{policy.get('unverified_real_withheld')}` — kept labelled real, still "
        f"evaluated, never relabelled bogus"
        if _withheld else ""
    )
    lines = ["# NEXT-TL v0.1a Summary", "", "## Dataset", "", f"- Usable images: **{data_summary['usable_files']}**; excluded for provenance safety: **{sum(data_summary['rejected_files'].values())}**.", f"- Subtypes: `{data_summary['counts_by_subtype']}`; label sources: `{data_summary['counts_by_label_source']}`.", f"- Nights: **{len(data_summary['nights'])}**; fields: **{len(data_summary['fields'])}**; derived real source IDs: **{data_summary['source_ids']}**.", f"- Training policy: real=all reliable; bogus=trusted reviewed sources ({trusted_sources}){'+ auto_unreviewed(weight=0.3)' if policy['include_unreviewed'] else ''}{_withheld_note}.", f"- Split counts: `{split_summary['split_counts']}`; strong evaluation counts: `{split_summary['split_strong_counts']}`; real counts: `{split_summary['split_real_counts']}`.", "", "## Split safety", "", f"- group leakage: **{split_summary['group_leakage']}**; source leakage: **{split_summary['source_leakage']}**.", f"- Nights by split: `{ {name: len(days) for name, days in split_summary['split_nights'].items()} }`.", "", "## Training", "", f"- Base checkpoint: `{args.checkpoint}`; best epoch: **{training_summary.get('best_epoch', '-')}**, stage `{training_summary.get('best_stage', '-')}`.", f"- Configured stages: A={args.stage_a_epochs} (layer4+fc), B={args.stage_b_epochs} (layer3+layer4+fc), C={args.stage_c_epochs} (full); actually stopped at epoch {training_summary.get('last_epoch', '-')} stage {training_summary.get('last_stage', '-')}; target real recall={args.target_recall}.", f"- NEXT-TL validation threshold: **{fmt(test_metrics.get('threshold'))}**; selected on validation only.", "", "## Final comparison", "", "| model | test real recall | SN recall | VAR recall | asteroid recall | bogus FPR | bogus rejection | FP/1000 bogus | PR-AUC |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows: lines.append(f"| {row['model']} | {fmt(row['test_real_recall'])} | {fmt(row['SN_recall'])} | {fmt(row['VAR_recall'])} | {fmt(row['asteroid_recall'])} | {fmt(row['bogus_fpr'])} | {fmt(row['bogus_rejection'])} | {fmt(row['bogus_fp_per_1000'], 2)} | {fmt(row['pr_auc'])} |")
    lines += ["", "Thresholds are selected on validation at the 98% real-recall rule; displayed test recall is the independent-test result. Asteroid has only two samples and is descriptive only.", "", "The checkpoint threshold is what the review report stores.  MONITOR pushes an alert only at `ai_score >= 0.85` and the daily launcher starts immediate catalogue verification at `>= 0.8`, so both gates are reported below next to the freely selected threshold.", ""]
    if drift_metrics is not None:
        gate = drift_metrics.get("gate_metrics", {}).get("0.85", {})
        drift_real = int(_finite(drift_metrics.get("tp")) + _finite(drift_metrics.get("fn")))
        drift_bogus = int(_finite(drift_metrics.get("tn")) + _finite(drift_metrics.get("fp")))
        lines += ["## Held-out drift block (nights never trained on)", "",
                  f"- `--holdout-nights-from {args.holdout_nights_from}`; nights `{split_summary.get('drift_counts', {}).get('nights')}`.",
                  f"- Block size: **{drift_real + drift_bogus}** strong samples ({drift_real} real / {drift_bogus} bogus).",
                  f"- At the checkpoint threshold: recall **{fmt(drift_metrics.get('real_recall'))}** ({drift_metrics.get('tp')}/{drift_real}), bogus FPR **{fmt(drift_metrics.get('bogus_fpr'))}**, PR-AUC **{fmt(drift_metrics.get('pr_auc'))}**.",
                  f"- At the live alert gate `ai_score >= 0.85`: recall **{fmt(gate.get('real_recall'))}** ({gate.get('tp')}/{drift_real}), false positives **{gate.get('fp')}**.",
                  f"- Subtype recall at the checkpoint threshold: SN **{fmt(drift_metrics.get('subtype_metrics', {}).get('sn', {}).get('recall'))}**, VAR **{fmt(drift_metrics.get('subtype_metrics', {}).get('var', {}).get('recall'))}**.", ""]
    if block_rows:
        lines += ["## Checkpoint head-to-head (identical blocks)", "",
                  "| checkpoint | block | n | real | recall@own threshold | FPR@own threshold | PR-AUC | recall@0.85 | fp@0.85 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in block_rows:
            lines.append(f"| {row['checkpoint']} | {row['block']} | {row['samples']} | {row['real']} | {fmt(row['recall_at_baked'], 3)} | {fmt(row['fpr_at_baked'], 3)} | {fmt(row['pr_auc'], 4)} | {fmt(row.get('recall@0.85'), 3)} | {row.get('fp@0.85')} |")
        lines += ["", "All checkpoints are scored on byte-identical sample sets; each uses its own `args.data` normalization.", ""]
    lines += ["## Failure analysis", "", f"- false negatives: **{false_negative_count}**; false positives: **{false_positive_count}**.", f"- unreviewed scored separately: **{unreviewed_count}**; hard bogus export: **{len(hard_bogus)}** rows.", "- See `false_negatives.csv`, `false_positives.csv`, `unreviewed_predictions.csv`, and `hard_bogus_top100.csv`.", "", "## Recommendation", "", recommendation, "", "No production model, SCANN config, notification path, or deployment target was changed."]
    text = "\n".join(lines) + "\n"; (run_dir / "SUMMARY.md").write_text(text, encoding="utf-8"); return text


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def finalize_existing_run(run_dir: Path) -> int:
    """Complete post-processing after an otherwise successful training run."""
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    best_path = run_dir / "best_next_tl.pth"
    data_summary = _load_json(run_dir / "dataset_summary.json")
    comparison = _load_json(run_dir / "comparison.json")
    test_metrics = _load_json(run_dir / "test_metrics.json")
    write_metric_detail_files(run_dir, test_metrics)
    checkpoint = load_checkpoint(best_path, torch.device("cpu"))
    raw_args = _load_json(run_dir / "config_used.json")
    defaults = vars(parse_args())
    defaults.update(raw_args)
    args = argparse.Namespace(**defaults)
    reloaded = load_checkpoint(best_path, torch.device("cpu"))
    if not reloaded:
        raise RuntimeError("existing checkpoint could not be reloaded")
    data_summary["checkpoint_reload_ok"] = True
    _write_json(run_dir / "dataset_summary.json", data_summary)
    prediction_rows = _read_csv_rows(run_dir / "test_predictions.csv")
    fn_rows = _read_csv_rows(run_dir / "false_negatives.csv")
    fp_rows = _read_csv_rows(run_dir / "false_positives.csv")
    hard_rows = _read_csv_rows(run_dir / "hard_bogus_top100.csv")
    history = _read_csv_rows(run_dir / "training_history.csv")
    training_summary = {"best_epoch": checkpoint.get("epoch", "-"), "best_stage": checkpoint.get("stage", "-"), "last_epoch": history[-1].get("epoch", "-") if history else "-", "last_stage": history[-1].get("stage", "-") if history else "-"}
    summary_text = make_summary(
        run_dir, args, data_summary, data_summary["split"], data_summary["policy"],
        training_summary, comparison, test_metrics,
        len(_read_csv_rows(run_dir / "unreviewed_predictions.csv")), len(fn_rows), len(fp_rows), hard_rows,
    )
    print("\n" + summary_text)
    print(f"RUN_DIR={run_dir.resolve()}")
    print(f"BEST_CHECKPOINT={best_path.resolve()}")
    print(f"BASELINE_COMPARISON={(run_dir / 'comparison.csv').resolve()}")
    print(f"TEST_METRICS={(run_dir / 'test_metrics.json').resolve()}")
    print(f"SUMMARY={(run_dir / 'SUMMARY.md').resolve()}")
    return 0


def parse_compare_specs(specs: Sequence[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for spec in specs:
        label, separator, raw_path = str(spec).partition("=")
        if not separator or not label.strip() or not raw_path.strip():
            raise ValueError(f"--compare-checkpoint 需要 LABEL=PATH 形式，收到: {spec!r}")
        path = Path(raw_path.strip())
        if not path.is_file():
            raise FileNotFoundError(f"--compare-checkpoint 文件不存在: {path}")
        parsed.append((label.strip(), path))
    return parsed


def score_blocks_with_checkpoint(checkpoint_path: Path, blocks: dict[str, list[Sample]], device: torch.device, batch_size: int) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Score every block with one checkpoint, using that checkpoint's own data config."""
    checkpoint = load_checkpoint(checkpoint_path, device)
    model = build_model("resnet18", 2).to(device)
    model.load_state_dict(_checkpoint_state(checkpoint), strict=True)
    data_cfg = checkpoint_data_config(checkpoint)
    scored: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, samples in blocks.items():
        if not samples:
            continue
        scores, _ = scores_for_samples(model, samples, data_cfg, device, batch_size)
        scored[name] = (scores, np.asarray([s.binary_label for s in samples]))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scored, {"threshold": float(checkpoint.get("threshold", 0.5) or 0.5),
                    "model_role": checkpoint.get("model_role"), "model_family": checkpoint.get("model_family"),
                    "created_utc": checkpoint.get("created_utc"), "epoch": checkpoint.get("epoch")}


def block_summary_rows(label: str, checkpoint_path: Path, blocks: dict[str, list[Sample]], scored: dict[str, tuple[np.ndarray, np.ndarray]], meta: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, (scores, labels) in scored.items():
        metrics = metrics_at_threshold(scores, labels, blocks[name], meta["threshold"])
        row: dict[str, Any] = {
            "checkpoint": label, "path": str(checkpoint_path), "block": name,
            "samples": int(len(labels)), "real": int(labels.sum()), "bogus": int((labels == 0).sum()),
            "baked_threshold": metrics["threshold"],
            "recall_at_baked": metrics["real_recall"], "precision_at_baked": metrics["real_precision"],
            "fpr_at_baked": metrics["bogus_fpr"], "pr_auc": metrics["pr_auc"],
            "tp": metrics["tp"], "fp": metrics["fp"], "fn": metrics["fn"],
            "sn_recall": metrics["subtype_metrics"]["sn"]["recall"],
            "var_recall": metrics["subtype_metrics"]["var"]["recall"],
        }
        for gate in GATE_THRESHOLDS:
            gate_metrics = metrics["gate_metrics"][f"{gate:.2f}"]
            row[f"recall@{gate:.2f}"] = gate_metrics["real_recall"]
            row[f"fp@{gate:.2f}"] = gate_metrics["fp"]
        rows.append(row)
    return rows


def write_block_comparison(run_dir: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    _write_json(run_dir / "checkpoint_block_comparison.json", {"rows": list(rows)})
    fields = list(rows[0])
    with (run_dir / "checkpoint_block_comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if args.finalize_run:
        return finalize_existing_run(Path(args.finalize_run))
    if args.batch_size <= 0 or args.num_workers < 0: raise ValueError("batch-size 必须 >0，num-workers 必须 >=0")
    set_seed(args.seed); device = resolve_device(args.device); use_amp = bool(args.amp) and device.type == "cuda"; data_root = Path(args.data); checkpoint_path = Path(args.checkpoint); labels_path = _find_labels_path(data_root, args.labels)
    run_dir = Path(args.out) / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"; run_dir.mkdir(parents=True, exist_ok=True); _write_json(run_dir / "config_used.json", vars(args)); print(f"[SYS] device={device} amp={use_amp} run_dir={run_dir}")
    print("[SAFE] production checkpoint is read-only; experiment outputs are isolated")
    samples, data_summary = scan_samples(data_root, labels_path)
    # The --data root IS the production (target) domain; every sample from it is
    # labelled as such so weighting and reporting can tell the domains apart.
    for sample in samples:
        sample.domain = args.domain_target
    target_counts = Counter(sample.subtype for sample in samples)
    domains_summary: dict[str, Any] = {
        args.domain_target: {
            "root": str(data_root.resolve()), "usable_files": len(samples),
            "counts_by_subtype": dict(target_counts),
        }
    }
    print(f"[DATA] target domain '{args.domain_target}': usable={len(samples)} "
          + " ".join(f"{name}={target_counts.get(name, 0)}"
                     for name in ("bogus", "sn", "var", "asteroid")))
    hmt_root_arg = str(getattr(args, "hmt_root", "") or "").strip()
    if hmt_root_arg:
        hmt_root = Path(hmt_root_arg)
        if not hmt_root.is_absolute():
            hmt_root = _WORKSPACE_ROOT / hmt_root
        if hmt_root.is_dir():
            hmt_samples, hmt_summary = scan_hmt_samples(hmt_root)
            if getattr(args, "hmt_negatives_only", False):
                dropped = sum(1 for s in hmt_samples if s.binary_label == 1)
                hmt_samples = [s for s in hmt_samples if s.binary_label == 0]
                hmt_summary["negatives_only"] = True
                hmt_summary["dropped_real"] = dropped
                print(f"[DOMAIN] --hmt-negatives-only: 剔除 HMT 正样本 {dropped} 个，"
                      f"只留 {len(hmt_samples)} 个负样本做正则化。"
                      f"目标域必须自己教会模型'真'长什么样")
            samples.extend(hmt_samples)
            domains_summary[HMT_DOMAIN] = {
                "root": hmt_summary["root"],
                "usable_files": hmt_summary["usable_files"],
                "counts_by_subtype": hmt_summary["counts_by_subtype"],
                "name_generations": hmt_summary["name_generations"],
            }
            data_summary["hmt"] = hmt_summary
        else:
            print(f"[DOMAIN] WARNING: --hmt-root 不存在，只训练目标域: {hmt_root}")
    else:
        print("[DOMAIN] HMT 辅助域已关闭（--no-hmt）")
    # Combined view: the downstream summary reads these keys.
    combined_counts = Counter(sample.subtype for sample in samples)
    combined_sources = Counter(sample.label_source for sample in samples)
    data_summary.update({
        "usable_files": len(samples),
        "counts_by_subtype": dict(combined_counts),
        "counts_by_label_source": dict(combined_sources),
        "nights": sorted({sample.night for sample in samples}),
        "fields": sorted({sample.field for sample in samples}),
        "source_ids": len({sample.source_id for sample in samples if sample.source_id}),
        "domains": domains_summary,
    })
    domain_counts = {name: sum(1 for s in samples if s.domain == name) for name in domains_summary}
    print(f"[DATA] domains={domain_counts} total={len(samples)}")
    assert_next_generation(samples, allow_legacy=bool(getattr(args, "allow_legacy_generation", False)))
    policy = configure_eligibility(
        samples,
        args.include_unreviewed,
        args.min_verified_bogus,
        include_unverified_real=bool(getattr(args, "include_unverified_real", False)),
    )
    hard_weight = float(getattr(args, "hard_negative_weight", 1.0) or 1.0)
    if hard_weight != 1.0:
        boosted = 0
        for sample in samples:
            if sample.binary_label == 0 and sample.label_source in HARD_BOGUS_SOURCES:
                sample.sample_weight *= hard_weight; boosted += 1
        print(f"[DATA] hard-negative sample weight x{hard_weight} applied to {boosted} human-confirmed bogus")
    # Domain balancing happens AFTER the split, on the training subset only:
    # the sampler never sees val/test, and the domain mix of the train split
    # differs from the whole dataset, so balancing the full set would leave the
    # effective share short of what was asked for.
    data_summary["domain_balance"] = {"deferred_to_train_split": True}

    # Acceptance block: whole objects pulled out of train/val/test but still
    # scored, so a retrain can be judged on an object it has never seen.  These
    # are excluded by OBJECT, not by night -- a night-level holdout would take
    # every sample of a single-night target domain with it.
    exclude_ids: list[str] = []
    for raw in (getattr(args, "exclude_source_ids", None) or []):
        exclude_ids.extend(part.strip() for part in str(raw).split(",") if part.strip())
    acceptance_samples: list[Sample] = []
    pool: list[Sample] = []
    for sample in samples:
        if sample.source_id and sample.source_id in set(exclude_ids):
            sample.split = "acceptance"; acceptance_samples.append(sample)
        else:
            pool.append(sample)
    if exclude_ids and not acceptance_samples:
        raise RuntimeError(
            "--exclude-source-ids 没有匹配任何样本；检查 source_id 是否写对 "
            f"（请求={exclude_ids}，样本里共有 {len({s.source_id for s in samples if s.source_id})} 个 source_id）")
    if acceptance_samples:
        acc_real = sum(1 for s in acceptance_samples if s.binary_label == 1)
        print(f"[SPLIT] acceptance block (excluded by source_id): samples={len(acceptance_samples)} "
              f"real={acc_real} bogus={len(acceptance_samples) - acc_real} "
              f"source_ids={sorted({s.source_id for s in acceptance_samples})}")
    elif exclude_ids:
        print("[SPLIT] acceptance block 为空")

    holdout_from = str(args.holdout_nights_from or "").strip()
    drift_samples: list[Sample] = []
    if holdout_from:
        fit_samples = [s for s in pool if s.night < holdout_from]
        for sample in pool:
            if sample.night >= holdout_from:
                sample.split = "drift"; drift_samples.append(sample)
        if not drift_samples: raise RuntimeError(f"--holdout-nights-from {holdout_from} 没有匹配任何夜晚")
        if not fit_samples: raise RuntimeError(f"--holdout-nights-from {holdout_from} 把全部样本都留出了")
        print(f"[SPLIT] drift block nights>={holdout_from}: samples={len(drift_samples)} strong={sum(s.evaluation_eligible for s in drift_samples)} real={sum(1 for s in drift_samples if s.evaluation_eligible and s.binary_label == 1)}")
    else:
        fit_samples = pool
    train, val, test, split_summary = split_by_group(fit_samples, args.val_ratio, args.test_ratio, args.seed); split_summary["holdout_nights_from"] = holdout_from; split_summary["drift_counts"] = {"samples": len(drift_samples), "strong": sum(s.evaluation_eligible for s in drift_samples), "real": sum(1 for s in drift_samples if s.evaluation_eligible and s.binary_label == 1), "nights": sorted({s.night for s in drift_samples})}; split_summary["acceptance_counts"] = {"samples": len(acceptance_samples), "strong": sum(s.evaluation_eligible for s in acceptance_samples), "real": sum(1 for s in acceptance_samples if s.evaluation_eligible and s.binary_label == 1), "source_ids": sorted({s.source_id for s in acceptance_samples})}; split_summary["domain_counts"] = {name: sum(1 for s in fit_samples if s.domain == name) for name in sorted({s.domain for s in fit_samples})}; split_manifest = run_dir / "split_manifest.csv"; save_manifest(samples, split_manifest); dataset_fingerprint = hashlib.sha256(split_manifest.read_bytes()).hexdigest(); split_summary["dataset_fingerprint"] = dataset_fingerprint; data_summary.update({"policy": policy, "split": split_summary}); _write_json(run_dir / "dataset_summary.json", data_summary)
    if split_summary["group_leakage"] or split_summary["source_leakage"]: raise RuntimeError("dataset leakage detected; training terminated")
    model = build_model(args.arch, 2).to(device); hmt_checkpoint = load_hmt_backbone(model, checkpoint_path, device); data_cfg = checkpoint_data_config(hmt_checkpoint)
    # One place decides the crop; everything downstream reads it from the config.
    data_cfg = {**data_cfg, "train_crop": int(getattr(args, "train_crop", 80) or 80)}
    print(f"[CFG] train_crop = {data_cfg['train_crop']} px per panel "
          f"(80 = production parity, 180 = whole panel)")
    # Collected unconditionally: leaving this inside the --recompute-stats
    # branch made the very next assertion a NameError without that flag.
    strong_val, strong_test = _strong_samples(val), _strong_samples(test)
    strong_drift = _strong_samples(drift_samples)
    strong_acceptance = _strong_samples(acceptance_samples)
    if args.recompute_stats:
        data_cfg = _override_stats_from_training_set(
            data_cfg, train, run_dir, only_domain=args.domain_target)
    if getattr(args, "align_channel_a", False):
        a_offsets, a_report = _channel_a_offsets_from_train(train, args.domain_target, run_dir)
        data_cfg = {**data_cfg, "channel_a_offset_by_domain": a_offsets}
        data_summary["channel_a_alignment"] = a_report
    if not strong_val or not strong_test: raise RuntimeError(f"strong validation/test 为空: val={len(strong_val)} test={len(strong_test)}")
    if strong_drift: print(f"[SPLIT] drift block strong={len(strong_drift)} real={sum(s.binary_label for s in strong_drift)} bogus={sum(1 for s in strong_drift if s.binary_label == 0)}")
    baseline_model = build_model(args.arch, 2).to(device); load_hmt_backbone(baseline_model, checkpoint_path, device)
    baseline_on = run_baseline("HMT + adapter ON", baseline_model, val, test, data_cfg, device, args.batch_size, True, args.target_recall, run_dir, args.threshold_rule); baseline_off = run_baseline("HMT raw NEXT", baseline_model, val, test, data_cfg, device, args.batch_size, False, args.target_recall, run_dir, args.threshold_rule); print("[SMOKE] baseline validation metric pipeline OK")
    train_samples = [s for s in train if s.training_eligible]
    data_summary["domain_balance"] = apply_domain_balance(
        train_samples, args.domain_target, float(getattr(args, "domain_balance", 0.0) or 0.0))
    best_path, training_summary, _ = train_next_tl(model, args, train_samples, val, data_cfg, device, run_dir, checkpoint_path, split_manifest, dataset_fingerprint)
    if args.smoke_only: print(f"[SMOKE] completed; RUN_DIR={run_dir.resolve()}"); return 0
    best_checkpoint = load_checkpoint(best_path, device); model.load_state_dict(_checkpoint_state(best_checkpoint), strict=True); threshold = float(best_checkpoint["threshold"]); next_val_scores, _ = scores_for_samples(model, strong_val, data_cfg, device, args.batch_size); next_test_scores, next_test_probs = scores_for_samples(model, strong_test, data_cfg, device, args.batch_size); val_labels, test_labels = np.asarray([s.binary_label for s in strong_val]), np.asarray([s.binary_label for s in strong_test]); next_val_metrics, next_test_metrics = metrics_at_threshold(next_val_scores, val_labels, strong_val, threshold), metrics_at_threshold(next_test_scores, test_labels, strong_test, threshold)
    _write_json(run_dir / "threshold_operating_points.json", {"selected_from": "validation", "threshold": threshold, "validation_operating_points": operating_points(next_val_scores, val_labels, [0.95, 0.975, 0.98]), "test_diagnostic_operating_points_not_used_for_selection": operating_points(next_test_scores, test_labels, [0.95, 0.975, 0.98])}); _write_json(run_dir / "test_metrics.json", next_test_metrics); write_metric_detail_files(run_dir, next_test_metrics)
    next_drift_metrics: dict[str, Any] | None = None; drift_scores = None; drift_labels = None
    if strong_drift:
        drift_scores, drift_probs = scores_for_samples(model, strong_drift, data_cfg, device, args.batch_size); drift_labels = np.asarray([s.binary_label for s in strong_drift])
        next_drift_metrics = metrics_at_threshold(drift_scores, drift_labels, strong_drift, threshold)
        _write_json(run_dir / "drift_metrics.json", next_drift_metrics)
        write_predictions(run_dir / "drift_predictions.csv", strong_drift, drift_scores, drift_probs, threshold)
        gate = next_drift_metrics["gate_metrics"]["0.85"]
        print(f"[DRIFT] nights>={holdout_from} n={len(drift_labels)} real={int(drift_labels.sum())} recall(baked)={next_drift_metrics['real_recall']:.3f} FPR(baked)={next_drift_metrics['bogus_fpr']:.3f} PR-AUC={next_drift_metrics['pr_auc']:.4f} | gate0.85 recall={gate['real_recall']:.3f} fp={gate['fp']}")
    # Acceptance block: objects held out by source_id.  This is the number the
    # retrain is judged on, so it is scored and reported in the same shape as
    # the recorded baseline (score spread + real count at the baked threshold
    # and at the 0.85 alert gate).
    next_acceptance_metrics: dict[str, Any] | None = None
    acceptance_scores = acceptance_labels = None
    if strong_acceptance:
        acceptance_scores, _acceptance_probs = scores_for_samples(model, strong_acceptance, data_cfg, device, args.batch_size)
        acceptance_labels = np.asarray([s.binary_label for s in strong_acceptance])
        next_acceptance_metrics = metrics_at_threshold(acceptance_scores, acceptance_labels, strong_acceptance, threshold)
        _write_json(run_dir / "acceptance_metrics.json", {
            "purpose": "held-out objects, excluded by source_id, never trained on",
            "source_ids": sorted({s.source_id for s in strong_acceptance if s.source_id}),
            "baked_threshold": float(threshold), **next_acceptance_metrics,
        })
        write_predictions(run_dir / "acceptance_predictions.csv", strong_acceptance,
                          acceptance_scores, _acceptance_probs, threshold)
        real_mask = acceptance_labels == 1
        n_real = int(real_mask.sum())
        real_scores = acceptance_scores[real_mask]
        if n_real:
            baked_real = int(np.sum(real_scores >= threshold))
            gate_real = int(np.sum(real_scores >= 0.85))
            print(f"[ACCEPT] n={len(acceptance_labels)} real={n_real} | 判 real "
                  f"{baked_real}/{n_real} ({100.0 * baked_real / n_real:.1f}%) @T={threshold:.4f} | "
                  f"{gate_real}/{n_real} @门0.85")
            print(f"[ACCEPT] real score mean={real_scores.mean():.5f} median={np.median(real_scores):.5f} "
                  f"range={real_scores.min():.5f}-{real_scores.max():.5f}")
    elif exclude_ids:
        print("[ACCEPT] acceptance block 为空，跳过打分")

    prediction_rows = write_predictions(run_dir / "test_predictions.csv", strong_test, next_test_scores, next_test_probs, threshold, baseline_on["test_scores"], baseline_off["test_scores"]); false_negatives = [r for r in prediction_rows if r["true_binary_label"] == 1 and r["predicted_label"] == 0]; false_positives = [r for r in prediction_rows if r["true_binary_label"] == 0 and r["predicted_label"] == 1]; hard_bogus = [r for r in prediction_rows if r["true_binary_label"] == 0]; write_ranked_csv(run_dir / "false_negatives.csv", false_negatives, "real_probability", False); write_ranked_csv(run_dir / "false_positives.csv", false_positives, "real_probability", True); write_ranked_csv(run_dir / "hard_bogus_top100.csv", hard_bogus, "real_probability", True, 100)
    all_unreviewed = [s for s in samples if s.label_source == "auto_unreviewed"]; unreviewed_scores, unreviewed_probs = scores_for_samples(model, all_unreviewed, data_cfg, device, args.batch_size) if all_unreviewed else (np.empty(0), np.empty((0, 2))); unreviewed_rows = [{"path": all_unreviewed[int(i)].path, "night": all_unreviewed[int(i)].night, "field": all_unreviewed[int(i)].field, "real_probability": float(unreviewed_probs[i, 1]), "bogus_probability": float(unreviewed_probs[i, 0]), "rank": rank} for rank, i in enumerate(np.argsort(-unreviewed_scores), 1)]; write_ranked_csv(run_dir / "unreviewed_predictions.csv", unreviewed_rows, "rank", False); write_ranked_csv(run_dir / "top_unreviewed_real_like.csv", unreviewed_rows, "real_probability", True, 100)
    comparison = compare_payloads({"on": baseline_on, "off": baseline_off}, next_test_metrics, next_val_metrics, args.target_recall, run_dir)
    blocks: dict[str, list[Sample]] = {"val": strong_val, "test": strong_test}
    fresh: dict[str, tuple[np.ndarray, np.ndarray]] = {"val": (next_val_scores, val_labels), "test": (next_test_scores, test_labels)}
    if strong_drift and drift_scores is not None and drift_labels is not None:
        blocks["drift"] = strong_drift; fresh["drift"] = (drift_scores, drift_labels)
    if strong_acceptance and acceptance_scores is not None and acceptance_labels is not None:
        blocks["acceptance"] = strong_acceptance; fresh["acceptance"] = (acceptance_scores, acceptance_labels)
    block_rows = block_summary_rows("NEXT-TL (this run)", best_path, blocks, fresh, {"threshold": threshold})
    for label, path in parse_compare_specs(args.compare_checkpoint):
        scored, meta = score_blocks_with_checkpoint(path, blocks, device, args.batch_size)
        print(f"[COMPARE] {label}: baked threshold={meta['threshold']:.6f}")
        block_rows += block_summary_rows(label, path, blocks, scored, meta)
    write_block_comparison(run_dir, block_rows)
    print("[COMPARE] checkpoint x block table -> checkpoint_block_comparison.csv")
    try:
        reloaded = load_checkpoint(best_path, torch.device("cpu"))
        if not reloaded: raise RuntimeError("empty checkpoint")
        print("[SMOKE] checkpoint reloaded"); data_summary["checkpoint_reload_ok"] = True
    except Exception as exc: raise RuntimeError(f"checkpoint cannot be reloaded: {exc}") from exc
    _write_json(run_dir / "dataset_summary.json", data_summary); summary_text = make_summary(run_dir, args, data_summary, split_summary, policy, training_summary, comparison, next_test_metrics, len(all_unreviewed), len(false_negatives), len(false_positives), hard_bogus, next_drift_metrics, block_rows); print("\n" + summary_text); print(f"RUN_DIR={run_dir.resolve()}"); print(f"BEST_CHECKPOINT={best_path.resolve()}"); print(f"BASELINE_COMPARISON={(run_dir / 'comparison.csv').resolve()}"); print(f"TEST_METRICS={(run_dir / 'test_metrics.json').resolve()}"); print(f"SUMMARY={(run_dir / 'SUMMARY.md').resolve()}"); return 0


if __name__ == "__main__": raise SystemExit(main())
