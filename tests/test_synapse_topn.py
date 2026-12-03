"""纯规则测试，不需要 PyTorch；在项目根目录执行 python -m unittest discover -s tests。"""
import unittest
from synapse_candidate_selection import (should_enter_topk, add_topk_entry,
                                         candidate_checkpoint_name, validate_topk_config)


class TopNTests(unittest.TestCase):
    def test_threshold_and_ties(self):
        self.assertFalse(should_enter_topk(.838999, [], 2, 83.9))
        self.assertTrue(should_enter_topk(.839, [], 2, 83.9))
        board = [{"epoch": 1, "rank_dice": .85}, {"epoch": 2, "rank_dice": .84}]
        self.assertFalse(should_enter_topk(.84, board, 2, 0))
        self.assertTrue(should_enter_topk(.840001, board, 2, 0))
        new, removed = add_topk_entry(board, {"epoch": 3, "rank_dice": .86}, 2)
        self.assertEqual([x["epoch"] for x in new], [3,1])
        self.assertEqual(removed[0]["epoch"], 2)

    def test_400_epoch_simulation(self):
        board, history = [], []
        for epoch in range(1,401):
            score = .7 + (epoch * 37 % 101) / 1000
            if should_enter_topk(score, board, 6, 0):
                item = {"epoch":epoch,"rank_dice":score}
                history.append(item)
                board, _ = add_topk_entry(board,item,6)
        self.assertEqual(board, sorted(history,key=lambda x:(-x["rank_dice"],x["epoch"]))[:6])
        self.assertEqual(len(board), 6)

    def test_config_and_name(self):
        for values in [(2,6,0),(1,0,0),(1,6,101),(1,6,float("nan"))]:
            with self.assertRaises(ValueError):
                validate_topk_config(*values)
        self.assertEqual(candidate_checkpoint_name(7,.8421,15.68),
                         "epoch_007_dice_84.2100_hd95_15.6800.pth")
