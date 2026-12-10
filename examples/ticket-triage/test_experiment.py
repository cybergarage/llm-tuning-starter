import tempfile
import unittest
from pathlib import Path

from experiment import json_object, read_jsonl
from tickets import prepare, records


class ProtocolTest(unittest.TestCase):
    def test_scenario_families_do_not_cross_splits(self):
        own = {}
        ids = set()
        for split, row in records():
            self.assertEqual(own.setdefault(row["family"], split), split)
            self.assertNotIn(row["id"], ids)
            ids.add(row["id"])
        self.assertEqual(len(ids), 81)

    def test_holdout_is_outside_training_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root)
            self.assertEqual(len(read_jsonl(root / "train-data/train.jsonl")), 60)
            self.assertEqual(len(read_jsonl(root / "train-data/valid.jsonl")), 5)
            self.assertEqual(len(read_jsonl(root / "held-out.jsonl")), 16)
            self.assertFalse((root / "train-data/test.jsonl").exists())

    def test_output_is_strict(self):
        self.assertEqual(json_object('{"category":"billing","priority":"normal","evidence":"S1"}')["category"],
                         "billing")
        for raw in ('{}', 'null', '[]', '{"evidence":"S3"}',
                    '{"category":"billing","category":"access","priority":"normal","evidence":"S1"}',
                    '以下です：{"category":"billing","priority":"normal","evidence":"S1"}',
                    '{"category":"billing","priority":"normal","evidence":"S1","extra":1}'):
            with self.subTest(raw=raw):
                self.assertIsNone(json_object(raw))

    def test_excludes_first_padding_from_answer_loss(self):
        import mlx.core as mx
        from experiment import answer_loss_without_padding

        def dummy(inputs):
            return mx.zeros((*inputs.shape, 256))

        batch = mx.array([[101, 102, 201, 202, 203, 0]])
        loss, count = answer_loss_without_padding(dummy, batch, mx.array([[2, 5]]))
        self.assertEqual(count.item(), 3)
        self.assertAlmostEqual(loss.item(), 5.545177, places=5)


if __name__ == "__main__":
    unittest.main()
