"""与 EMCAD 相同的在线 TopN 筛选规则；不依赖 PyTorch，可单独验证。"""
import math
from decimal import Decimal


def validate_topk_config(enabled, topk, threshold_percent):
    if isinstance(enabled, bool) or enabled not in (0, 1):
        raise ValueError("synapse_topk_enabled must be 0 or 1")
    if isinstance(topk, bool) or not isinstance(topk, int) or topk < 1:
        raise ValueError("synapse_topk_size must be a positive integer")
    if not math.isfinite(threshold_percent) or not 0 <= threshold_percent <= 100:
        raise ValueError("synapse_topk_dice_threshold must be a finite percentage in [0,100]")


def should_enter_topk(dice_fraction, board, topk, threshold_percent):
    # 门槛使用百分数、内部排序使用0到1的小数；满榜时严格大于末位才进入，平分保留较早轮次。
    validate_topk_config(1, topk, threshold_percent)
    if not math.isfinite(dice_fraction) or not 0 <= dice_fraction <= 1:
        return False
    if Decimal(str(dice_fraction)) * 100 < Decimal(str(threshold_percent)):
        return False
    return len(board) < topk or dice_fraction > min(x["rank_dice"] for x in board)


def add_topk_entry(board, entry, topk):
    ranked = sorted(board + [entry], key=lambda x: (-x["rank_dice"], x["epoch"]))
    return ranked[:topk], ranked[topk:]


def candidate_checkpoint_name(epoch, dice_fraction, hd95):
    if epoch < 1 or not math.isfinite(dice_fraction) or not 0 <= dice_fraction <= 1 or not math.isfinite(hd95) or hd95 < 0:
        raise ValueError("invalid checkpoint metrics")
    return "epoch_{:03d}_dice_{:.4f}_hd95_{:.4f}.pth".format(epoch, dice_fraction * 100, hd95)
