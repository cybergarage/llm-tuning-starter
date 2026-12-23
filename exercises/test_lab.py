import json
import subprocess
import sys
import unittest
from pathlib import Path
from lab import LABS, strict, score, GOLD, RAW, simulate

class Labs(unittest.TestCase):
    def test_every_chapter_cli(self):
        root=Path(__file__).resolve().parents[1]
        for n in range(1,27):
            with self.subTest(chapter=n):
                args=[sys.executable,str(root/"exercises/lab.py"),str(n)]
                result=json.loads(subprocess.check_output(args))
                self.assertEqual(result["chapter"],n)
                self.assertEqual(result["evidence"],"synthetic_calculation_only")
                self.assertIsInstance(result["result"],dict)
                self.assertEqual(result,json.loads(subprocess.check_output(args)))
    def test_strict_scoring(self):
        for raw in ["{}",'{"category":"billing","category":"access","priority":"normal","evidence":"S1"}',
                    json.dumps(dict(GOLD[0], extra=1)),RAW[1],"NaN"]:
            self.assertIsNone(strict(raw))
        self.assertEqual(score(RAW,GOLD)["denominator"],4)
        self.assertEqual(score(RAW,GOLD)["schema"],3)
        self.assertEqual(score(RAW,GOLD)["all"],2)
        with self.assertRaises(ValueError):
            score([],GOLD)
    def test_leakage(self):
        result=LABS[5]()
        self.assertTrue(result["row_ids_disjoint"])
        self.assertEqual(result["bad_family_overlap"],["A"])
        self.assertEqual(result["good_family_overlap"],[])
    def test_distillation(self):
        self.assertGreater(LABS[7]()["KL_before"],LABS[7]()["KL_after"])
    def test_search_budget(self):
        self.assertEqual(len(LABS[12]()["tested"]),3)
        self.assertEqual(LABS[12]()["final_evaluations"],1)
    def test_moe(self):
        result=LABS[16]()
        self.assertGreater(result["moe_total_weights"],result["moe_active_weights_per_token"])
        self.assertEqual(result["routed_expert_calls"],8)
    def test_corpus_dedup(self):
        self.assertEqual(LABS[18]()["normalized_unique"],2)
    def test_no_reward_variance(self):
        self.assertEqual(LABS[19]()["equal_reward_group"]["advantages"],[0.0,0.0,0.0])
    def test_tool_order(self):
        update={"op":"update","id":"toy-1","classification":"billing"}
        read={"op":"read","id":"toy-1"}
        self.assertFalse(simulate([update])["achieved"])
        self.assertTrue(simulate([read,update])["achieved"])
        self.assertFalse(simulate([read,dict(update,id="forbidden")])["achieved"])

if __name__=="__main__":
    unittest.main()
