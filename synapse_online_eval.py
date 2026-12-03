"""Synapse 训练后只读观测：每轮 Dice 筛选，候选轮再次完成12例四指标评估。
历史 test_vol 用于选择权重，不是独立盲测。该模块不接收 optimizer 或训练 loss。
"""
import csv
import json
import logging
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets.dataset_synapse import Synapse_dataset
from utils import test_single_volume
from synapse_candidate_selection import (validate_topk_config, should_enter_topk,
                                         add_topk_entry, candidate_checkpoint_name)


def append_csv(path, row):
    with open(str(path), "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def atomic_json(path, payload):
    temporary = str(path) + ".tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, str(path))


def atomic_checkpoint(model, path):
    # 保存纯 state_dict，兼容原测试入口的 strict=True；不覆盖或回读训练中的模型。
    temporary = str(path) + ".tmp"
    torch.save(model.state_dict(), temporary)
    os.replace(temporary, str(path))


def evaluate_read_only(args, model, epoch, full=False):
    """保留训练状态及 RNG；eval + no_grad；检查参数版本和全部缓冲区未变化。
    参数版本检查能发现通常的原地参数更新；不是任意恶意自定义 forward 的安全沙箱。
    """
    phase = "full_metrics" if full else "dice_only"
    modes = [(module, module.training) for module in model.modules()]
    versions = [(name, parameter, parameter._version) for name, parameter in model.named_parameters()]
    buffers = [(name, buffer, buffer.detach().clone()) for name, buffer in model.named_buffers()]
    py_rng, np_rng = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if next(model.parameters()).is_cuda else []
    started = time.perf_counter()
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            model.eval()
            dataset = Synapse_dataset(base_dir=args.volume_path, list_dir=args.list_dir,
                                      split="test_vol", img_size=args.img_size)
            if len(dataset) != 12:
                raise ValueError("Expected complete Synapse 12-case test_vol, got {}".format(len(dataset)))
            # 不启用训练增强、随机采样或多进程 worker；独立 RNG 防止迭代器改变训练采样序列。
            generator = torch.Generator()
            generator.manual_seed(args.seed)
            loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, generator=generator)
            per_case = []
            for sample in loader:
                case = sample["case_name"][0]
                values = np.asarray(test_single_volume(sample["image"], sample["label"], model,
                                    classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                                    metrics_mode="full" if full else "dice"), dtype=np.float64)
                expected = (args.num_classes - 1, 4) if full else (args.num_classes - 1,)
                if values.shape != expected or not np.isfinite(values).all():
                    raise ValueError("invalid {} metrics for {}".format(phase, case))
                per_case.append({"case": case, "per_class": values.tolist(),
                                 "mean": values.mean(axis=0).tolist()})
                logging.info("SYNAPSE_EVAL_CASE epoch=%d phase=%s case=%s mean=%s",
                             epoch, phase, case, per_case[-1]["mean"])
            per_class = np.mean([row["per_class"] for row in per_case], axis=0)
            overall = per_class.mean(axis=0)
            if full:
                result = dict(zip(("mean_dice", "mean_hd95", "mean_iou", "mean_assd"),
                                  [float(x) for x in overall]))
            else:
                result = {"mean_dice": float(overall)}
            result.update(per_case=per_case, per_class=per_class.tolist(), cases=len(per_case))
    finally:
        # 无论成功或异常都恢复原训练模式，且不触碰 optimizer、已有梯度或学习率。
        for module, training in modes:
            module.training = training
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        changed = [name for name, p, version in versions if p._version != version]
        changed += [name for name, b, old in buffers if not torch.equal(b, old)]
        if changed:
            raise RuntimeError("Evaluation mutated parameters/buffers: " + ", ".join(changed))
    result["elapsed_seconds"] = time.perf_counter() - started
    logging.info("SYNAPSE_EVAL_READ_ONLY_OK epoch=%d phase=%s cases=%d elapsed=%.3f",
                 epoch, phase, result["cases"], result["elapsed_seconds"])
    return result


class OnlineTopN:
    def __init__(self, args, directory):
        self.args = args
        self.root = Path(directory)
        self.board = []
        self.best = float("-inf")
        self.full_count = 0
        self.dice_seconds = 0.0
        self.full_seconds = 0.0
        validate_topk_config(args.synapse_topk_enabled, args.synapse_topk_size,
                             args.synapse_topk_dice_threshold)
        if args.synapse_topk_enabled:
            self.publish()

    def publish(self):
        atomic_json(self.root / "synapse_topk_manifest.json",
                    {"topk_size": self.args.synapse_topk_size,
                     "dice_threshold_percent": self.args.synapse_topk_dice_threshold,
                     "ranking_metric": "rank_dice", "selection_split": "test_vol",
                     "entries": self.board})

    def after_epoch(self, model, epoch):
        args = self.args
        basic = evaluate_read_only(args, model, epoch)
        score = basic["mean_dice"]
        self.dice_seconds += basic["elapsed_seconds"]
        append_csv(self.root / "synapse_epoch_dice.csv",
                   {"epoch": epoch, "mean_dice": score, "dice_percent": score * 100,
                    "cases": basic["cases"], "elapsed_seconds": basic["elapsed_seconds"]})
        logging.info("SYNAPSE_EPOCH_DICE epoch=%d dice=%.4f%%", epoch, score * 100)
        if not args.synapse_topk_enabled:
            # EMCAD 关闭 TopN 时依然做每轮 Dice 筛选，只保存严格刷新榜首的 best.pth。
            if score > self.best:
                atomic_checkpoint(model, self.root / "best.pth")
                self.best = score
            return
        if not should_enter_topk(score, self.board, args.synapse_topk_size, args.synapse_topk_dice_threshold):
            return
        # 候选轮必须再次完整推理，而非从轻量指标伪造 HD95 或复用不完整的病例。
        full = evaluate_read_only(args, model, epoch, full=True)
        self.full_count += 1
        self.full_seconds += full["elapsed_seconds"]
        if not np.isclose(score, full["mean_dice"], atol=1e-7, rtol=0):
            logging.warning("SYNAPSE_RANK_FULL_DICE_MISMATCH epoch=%d rank=%.8f full=%.8f",
                            epoch, score, full["mean_dice"])
        name = candidate_checkpoint_name(epoch, full["mean_dice"], full["mean_hd95"])
        row = {"epoch": epoch, "rank_dice": score, "mean_dice": full["mean_dice"],
               "mean_hd95": full["mean_hd95"], "mean_iou": full["mean_iou"],
               "mean_assd": full["mean_assd"], "cases": full["cases"],
               "selection_split": "test_vol", "checkpoint": name,
               "full_elapsed_seconds": full["elapsed_seconds"]}
        atomic_checkpoint(model, self.root / name)
        append_csv(self.root / "synapse_topk_history.csv", row)
        with open(str(self.root / "synapse_topk_history.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(row, per_case=full["per_case"], per_class=full["per_class"]),
                               ensure_ascii=False, allow_nan=False) + "\n")
        self.board, evicted = add_topk_entry(self.board, row, args.synapse_topk_size)
        # 先原子发布榜单，再删除本次运行中被淘汰的候选权重。保留所有候选历史指标。
        self.publish()
        for item in evicted:
            (self.root / item["checkpoint"]).unlink()
            logging.info("SYNAPSE_TOPN_EVICT %s", item["checkpoint"])
        logging.info("SYNAPSE_TOPN_SAVE %s board=%d/%d", name, len(self.board), args.synapse_topk_size)

    def summarize(self):
        logging.info("SYNAPSE_EVALUATION_SUMMARY dice_seconds=%.3f full_count=%d full_seconds=%.3f",
                     self.dice_seconds, self.full_count, self.full_seconds)
