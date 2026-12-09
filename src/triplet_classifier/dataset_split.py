from __future__ import annotations

"""Leakage-safe train/validation/test splitting for nightly survey images."""

from collections import Counter, defaultdict
from pathlib import Path
import random
import re
from typing import Iterable


Sample = tuple[str, int]
_NIGHT_RE = re.compile(r"^20\d{6}$")
_FILENAME_NIGHT_RE = re.compile(r"(?:^|[_-])(20\d{6})(?:[_-]|$)")


def observing_night_from_path(path: str | Path) -> str | None:
    """Extract YYYYMMDD from a day directory or, secondarily, a filename."""

    item = Path(path)
    for part in reversed(item.parts[:-1]):
        if _NIGHT_RE.fullmatch(part):
            return part
    match = _FILENAME_NIGHT_RE.search(item.stem)
    return match.group(1) if match else None


def _split_cost(
    splits: tuple[list[Sample], list[Sample], list[Sample]],
    *,
    total_labels: Counter[int],
    ratios: tuple[float, float, float],
) -> float:
    total = max(1, sum(total_labels.values()))
    score = 0.0
    for samples, ratio in zip(splits, ratios):
        size_target = max(1.0, total * ratio)
        score += ((len(samples) - size_target) / size_target) ** 2
        counts = Counter(label for _path, label in samples)
        for label, label_total in total_labels.items():
            target = max(0.5, label_total * ratio)
            score += 0.35 * ((counts[label] - target) / target) ** 2
    return score


def split_samples_by_observing_night(
    samples: Iterable[Sample],
    *,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Assign whole observing nights to one split, minimizing imbalance."""

    items = list(samples)
    by_night: dict[str, list[Sample]] = defaultdict(list)
    missing: list[str] = []
    for sample in items:
        night = observing_night_from_path(sample[0])
        if night is None:
            missing.append(sample[0])
        else:
            by_night[night].append(sample)
    if missing:
        examples = ", ".join(missing[:3])
        raise ValueError(
            "observing_night split requires YYYYMMDD in a parent directory or "
            f"filename; missing for {len(missing)} sample(s): {examples}"
        )
    nights = sorted(by_night)
    if len(nights) < 3:
        raise ValueError(
            "observing_night split requires at least 3 distinct nights; "
            f"found {len(nights)}"
        )

    train_ratio = 1.0 - float(val_ratio) - float(test_ratio)
    ratios = (train_ratio, float(val_ratio), float(test_ratio))
    n_test = max(1, int(round(len(nights) * float(test_ratio))))
    n_val = max(1, int(round(len(nights) * float(val_ratio))))
    while n_test + n_val >= len(nights):
        if n_test >= n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            raise ValueError("not enough nights to keep train/val/test non-empty")

    total_labels = Counter(label for _path, label in items)
    best: tuple[float, tuple[list[Sample], list[Sample], list[Sample]]] | None = None
    attempts = min(512, max(32, len(nights) * 16))
    for attempt in range(attempts):
        shuffled = list(nights)
        random.Random(int(seed) + attempt * 104729).shuffle(shuffled)
        test_nights = set(shuffled[:n_test])
        val_nights = set(shuffled[n_test : n_test + n_val])
        train_nights = set(shuffled[n_test + n_val :])
        train = [sample for night in sorted(train_nights) for sample in by_night[night]]
        val = [sample for night in sorted(val_nights) for sample in by_night[night]]
        test = [sample for night in sorted(test_nights) for sample in by_night[night]]
        split = (train, val, test)
        score = _split_cost(split, total_labels=total_labels, ratios=ratios)
        candidate = (score, split)
        if best is None or candidate[0] < best[0]:
            best = candidate
    assert best is not None
    return best[1]


def assert_no_night_leakage(
    train: Iterable[Sample],
    val: Iterable[Sample],
    test: Iterable[Sample],
) -> None:
    """Raise when any observing night appears in more than one split."""

    groups = [
        {observing_night_from_path(path) for path, _label in split}
        for split in (train, val, test)
    ]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise AssertionError("observing-night leakage detected across dataset splits")
