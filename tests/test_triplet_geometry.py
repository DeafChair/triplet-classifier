"""Geometry contract for :class:`NextTripletDataset`, on synthetic sheets.

The 540x180 path is the production layout: three 180x180 panels, each centre
cropped to 80x80.  Reading 240x80 HMT sheets at native panel size must not move
a single pixel of the 540x180 path, so both are pinned against a verbatim copy
of the old logic.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from triplet_classifier.training import NextTripletDataset

DATA_CFG = {
    "resize": 224,
    "channel_order": (0, 1, 2),
    "mean": (0.267, 0.291, 0.288),
    "std": (0.088, 0.133, 0.130),
}


def _dataset() -> NextTripletDataset:
    return NextTripletDataset([], DATA_CFG, "test")


def _sheet(path, height: int, panel: int) -> Image.Image:
    rng = np.random.default_rng(7)
    array = rng.integers(0, 256, size=(height, panel * 3), dtype=np.uint8)
    image = Image.fromarray(array, mode="L")
    image.save(path)
    return image


def _old_540_logic(path) -> list[Image.Image]:
    offset, crop = (180 - 80) // 2, 80
    with Image.open(path) as image:
        gray = image.convert("L")
        assert gray.size == (540, 180), gray.size
        parts = []
        for index in range(3):
            panel = gray.crop((index * 180, 0, (index + 1) * 180, 180))
            parts.append(panel.crop((offset, offset, offset + crop, offset + crop)).copy())
    return parts


def _pixels(images) -> list[list[int]]:
    return [list(image.tobytes()) for image in images]


def test_540x180_is_bit_identical_to_the_old_logic(tmp_path):
    path = tmp_path / "next.png"
    _sheet(path, 180, 180)
    dataset = _dataset()
    assert _pixels(dataset._read_triplet(str(path))) == _pixels(_old_540_logic(path))


def test_240x80_is_the_whole_panel_untouched(tmp_path):
    path = tmp_path / "hmt.png"
    image = _sheet(path, 80, 80)
    expected = [
        image.crop((0, 0, 80, 80)).copy(),
        image.crop((80, 0, 160, 80)).copy(),
        image.crop((160, 0, 240, 80)).copy(),
    ]
    dataset = _dataset()
    assert _pixels(dataset._read_triplet(str(path))) == _pixels(expected)


def test_channel_order_is_applied(tmp_path):
    path = tmp_path / "next.png"
    _sheet(path, 180, 180)
    cfg = dict(DATA_CFG, channel_order=(2, 1, 0))
    dataset = NextTripletDataset([], cfg, "test")
    natural = _pixels(_dataset()._read_triplet(str(path)))
    reversed_order = _pixels(dataset._read_triplet(str(path)))
    assert reversed_order == natural[::-1]
