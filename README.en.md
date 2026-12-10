# triplet-classifier

[简体中文](README.md) · **English**

A training toolkit for transient-triplet classification: ResNet18 from
scratch plus transfer learning.

Three entry points:

| Entry point | Purpose |
|---|---|
| `triplet-train` | train from scratch (augmentation, FocalLoss, day/field splits, PR-AUC early stopping) |
| `triplet-train-next` | NEXT-domain binary transfer fine-tune (bogus vs real), three-stage unfreezing |
| `triplet-train-hmt` | HMT-domain three-class fine-tune (sn / var / bogus) |

Plus `triplet-mean-std`: compute the training set's three-channel mean/std.

## Data layout

```
<data>/
  20260803/
    sn/    *.png   # 180x540 machine-domain triplet (three 180x180 panels in a row)
    var/   *.png
    bogus/ *.png
  20260804/ ...
```

- 240x80 triplets (three 80x80 panels) are supported too: read at native panel
  size, no centre crop;
- 540x180 is split into three 180x180 panels, each centre cropped to 80x80,
  then resized to 224;
- labels are directory names only: `sn` / `var` / `bogus` (for binary training,
  sn+var count as real).

## Install

```bash
pip install -e .
pip install -e ".[test]"
```

PyTorch is required. CPU works; CUDA is faster. `--device auto` picks
automatically; explicitly requesting `cuda` when it is unavailable fails with a
clear error instead of silently switching devices.

## Quick start

```bash
# normalisation statistics
triplet-mean-std --data ./data/triplets --out mean_std.json

# train from scratch
triplet-train --config config.yaml

# NEXT binary transfer fine-tune
triplet-train-next --data ./data/triplets --checkpoint ./checkpoint.pth --out ./runs/next

# HMT three-class fine-tune
triplet-train-hmt --data ./data/hmt_snvar --checkpoint ./checkpoint.pth --out ./runs/hmt
```

## Principles

- **Training input must be in the same domain as inference**: feed machine-domain
  panels only, never previews with crosshairs, titles or borders;
- **Split to prevent leakage**: when there is enough data use
  `--split-mode day` or `field` instead of a random split;
- model weights and datasets are **not** published with the repository; prepare
  or train your own.

## Tests

```bash
pytest
```

The geometry tests use synthetic triplets against the old implementation,
pinning both the 540x180 and 240x80 read paths.

## Provenance

Extracted from the SCANN/MHP workspace's `psptrain/` and `shared/model/`, with
workspace paths and production-pipeline dependencies removed. Contains no
observation data, model weights or credentials.

## License

MIT. See [LICENSE](LICENSE).
