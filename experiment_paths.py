"""MISSFormer 的统一路径与运行目录管理；不改变模型或数据内容。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile

# 项目位置由本文件确定，避免从 sh、IDE 或其他工作目录启动时相对路径漂移。
PROJECT_DIR = Path(__file__).resolve().parent
SHARED_ROOT = (PROJECT_DIR / "../../../..").resolve()
DATA_ROOT = SHARED_ROOT / "data" / "Synapse"
PRETRAINED_ROOT = SHARED_ROOT / "pretrained_pth" / "MISSFormer"
OUTPUT_ROOT = PROJECT_DIR / "model_pth"
LIST_DIR = PROJECT_DIR / "lists" / "lists_Synapse"


def effective_lr(batch_size, base_lr):
    """保留原 train.py 的条件缩放规则，而非假定所有 batch 都线性缩放。"""
    return base_lr * (batch_size / 24) if batch_size != 24 and batch_size % 5 == 0 else base_lr


def reserve_run_dir(output_root, img_size, batch_size, max_epochs, base_lr, seed, deterministic):
    """原子地创建唯一目录；使用实际生效学习率和核心超参数，避免覆盖历史训练。"""
    parent = Path(output_root).expanduser().resolve() / "Synapse" / "dataset_Synapse" / "model_MISSFormer"
    for key, value in (("img", int(img_size)), ("batch", int(batch_size)), ("epochs", int(max_epochs)),
                       ("lr", format(float(base_lr), ".12g")), ("seed", int(seed)), ("deterministic", int(deterministic))):
        parent = parent / ("{}_{}".format(key, value))
    parent.mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d%H%M%S") + "_", dir=str(parent))


def save_config(args, directory):
    """保存实际生效参数，供测试追溯；配置与训练权重位于同一运行目录。"""
    with open(str(Path(directory) / "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2, sort_keys=True, default=str)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root")
    parser.add_argument("img_size", type=int)
    parser.add_argument("batch_size", type=int)
    parser.add_argument("max_epochs", type=int)
    parser.add_argument("base_lr", type=float)
    parser.add_argument("seed", type=int)
    parser.add_argument("deterministic", type=int)
    args = parser.parse_args()
    print(reserve_run_dir(args.output_root, args.img_size, args.batch_size, args.max_epochs,
                          effective_lr(args.batch_size, args.base_lr), args.seed, args.deterministic))
