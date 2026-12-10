# triplet-classifier

**简体中文** · [English](README.en.md)

三联图（transient triplet）分类的训练工具箱：ResNet18 从零训练 + 迁移微调。

三个入口：

| 入口 | 用途 |
|---|---|
| `triplet-train` | 从头训练（增强、FocalLoss、按天/按场切分、PR-AUC 早停） |
| `triplet-train-next` | NEXT 图像域的二分类迁移微调（bogus vs real），三阶段解冻 |
| `triplet-train-hmt` | HMT 图像域的三分类微调（sn / var / bogus） |

外加 `triplet-mean-std`：统计训练集三通道 mean/std。

## 数据布局

```
<data>/
  20260803/
    sn/    *.png   # 180x540 机器域三联图（三块 180x180 横排）
    var/   *.png
    bogus/ *.png
  20260804/ ...
```

- 240x80 的三联图（三块 80x80）也支持：按原生 panel 读取，不做中心裁剪；
- 540x180 会先切成三块 180x180，再各裁中心 80x80，resize 到 224；
- 标签只认目录名 `sn` / `var` / `bogus`（二分类时 sn+var 视作 real）。

## 安装

```bash
pip install -e .
pip install -e ".[test]"
```

需要 PyTorch。CPU 可跑，CUDA 更快：`--device auto` 自动选择；显式指定 `cuda` 但不可用时会明确报错，不会偷偷换设备。

## 快速开始

```bash
# 统计归一化参数
triplet-mean-std --data ./data/triplets --out mean_std.json

# 从头训练
triplet-train --config config.yaml

# NEXT 二分类迁移微调
triplet-train-next --data ./data/triplets --checkpoint ./checkpoint.pth --out ./runs/next

# HMT 三分类微调
triplet-train-hmt --data ./data/hmt_snvar --checkpoint ./checkpoint.pth --out ./runs/hmt
```

## 重要原则

- **训练输入必须与推理同域**：只喂机器域面板，不要用带准星/标题/边框的预览图；
- **切分防泄漏**：数据够时用 `--split-mode day` 或 `field`，而不是随机切；
- 模型权重与数据集**不随仓库发布**，需自行训练或准备。

## 测试

```bash
pytest
```

几何测试用合成三联图对照旧实现，钉住 540x180 与 240x80 两条读取路径。

## 来源

从 SCANN/MHP 工作台的 `psptrain/` 与 `shared/model/` 抽出，去掉工作区路径与生产管线依赖。
不包含任何观测数据、模型权重或凭据。

## 许可证

MIT，见 [LICENSE](LICENSE)。
