import argparse
import copy
from pathlib import Path

import yaml


DEFAULT_CONFIG = {
    "data": {
        "root_dir": "dataset",
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "split_strategy": "observing_night",
        "split_strategy": "observing_night",
        "resize": 224,
        "channel_order": [0, 1, 2],
        "mean": [0.26724534465689453, 0.2915637116270847, 0.28881127220598],
        "std": [0.08879441608372413, 0.13329532277997885, 0.1304180339954255],
    },
    "model": {
        "arch": "resnet18",
        "num_classes": 2,
        "class_names": None,
        "pretrained": True,
    },
    "training": {
        "epochs": 30,
        "batch_size": 32,
        "learning_rate": 0.0002,
        "weight_decay": 0.001,
        "seed": 42,
    },
    "loss": {
        "type": "focal",
        "gamma": 2.0,
        "alpha": None,
    },
    "sampler": {
        "enabled": True,
        "replacement": True,
        "num_samples_multiplier": 1.0,
    },
    "augmentation": {
        "hflip": True,
        "vflip": True,
        "rotation": True,
        "brightness": [0.8, 1.2],
        "contrast": [0.8, 1.2],
    },
    "evaluation": {
        "target_recall": 0.98,
        "beta": 2.0,
    },
    "optimizer": {
        "type": "AdamW",
    },
    "scheduler": {
        "type": "ReduceLROnPlateau",
        "mode": "max",
        "monitor": "pr_auc",
        "factor": 0.5,
        "patience": 3,
        "verbose": True,
    },
    "early_stopping": {
        "patience": 10,
        "min_delta": 0.001,
        "monitor": "f2_avg",
    },
    "logging": {
        "tensorboard": True,
        "log_dir": "runs",
        "save_curve": True,
    },
    "system": {
        "num_workers": 4,
        "pin_memory": True,
        "persistent_workers": True,
        "mixed_precision": True,
        "device": "auto",
    },
}


def _deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path="config.yaml"):
    path = Path(config_path)
    if not path.exists():
        print(f"[WARN] 配置文件 {config_path} 不存在，使用内置默认配置")
        return copy.deepcopy(DEFAULT_CONFIG)

    with path.open("r", encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}
    return _deep_merge(DEFAULT_CONFIG, user_config)


def merge_config_with_args(config, args):
    mappings = [
        ("data", "root_dir", "data"),
        ("data", "val_ratio", "val_ratio"),
        ("data", "test_ratio", "test_ratio"),
        ("training", "batch_size", "batch"),
        ("training", "epochs", "epochs"),
        ("training", "learning_rate", "lr"),
        ("model", "arch", "arch"),
        ("loss", "gamma", "gamma"),
        ("evaluation", "target_recall", "target_recall"),
        ("system", "device", "device"),
    ]
    for section, key, arg_name in mappings:
        value = getattr(args, arg_name, None)
        if value is not None:
            config[section][key] = value
    return config


def validate_config(config):
    val_ratio = float(config["data"]["val_ratio"])
    test_ratio = float(config["data"]["test_ratio"])
    if val_ratio <= 0 or test_ratio <= 0 or val_ratio + test_ratio >= 1:
        raise ValueError("data.val_ratio 和 data.test_ratio 必须都大于 0，且两者之和必须小于 1")

    split_strategy = str(config["data"].get("split_strategy") or "").strip().lower()
    if split_strategy not in {"observing_night", "stratified_random"}:
        raise ValueError(
            "data.split_strategy 仅支持 observing_night 或 stratified_random"
        )

    split_strategy = str(config["data"].get("split_strategy") or "").strip().lower()
    if split_strategy not in {"observing_night", "stratified_random"}:
        raise ValueError(
            "data.split_strategy 仅支持 observing_night 或 stratified_random"
        )

    order = list(config["data"]["channel_order"])
    if sorted(order) != [0, 1, 2]:
        raise ValueError("data.channel_order 必须是 [0,1,2] 的一种排列")

    if int(config["data"]["resize"]) <= 0:
        raise ValueError("data.resize 必须为正整数")

    if float(config["sampler"]["num_samples_multiplier"]) <= 0:
        raise ValueError("sampler.num_samples_multiplier 必须大于 0")

    if str(config["loss"]["type"]).lower() not in {"focal", "cross_entropy", "ce"}:
        raise ValueError("loss.type 仅支持 focal 或 cross_entropy")

    return config


def save_config(config, path="config_used.yaml"):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    print(f"[INFO] 实际使用配置已保存到 {path}")


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="配置文件路径")
    parser.add_argument("--data", help="数据集路径")
    parser.add_argument("--epochs", type=int, help="训练轮数")
    parser.add_argument("--batch", type=int, help="批次大小")
    parser.add_argument("--lr", type=float, help="学习率")
    parser.add_argument("--arch", help="模型架构")
    parser.add_argument("--gamma", type=float, help="Focal Loss gamma")
    parser.add_argument("--target_recall", type=float, help="目标召回率")
    parser.add_argument("--val_ratio", type=float, help="验证集比例")
    parser.add_argument("--test_ratio", type=float, help="测试集比例")
    parser.add_argument("--device", help="auto/cpu/cuda/cuda:0")

    args, _ = parser.parse_known_args()
    config = load_config(args.config)
    config = merge_config_with_args(config, args)
    config = validate_config(config)
    save_config(config)
    return config


if __name__ == "__main__":
    cfg = get_config()
    print(yaml.safe_dump(cfg, default_flow_style=False, allow_unicode=True, sort_keys=False))
