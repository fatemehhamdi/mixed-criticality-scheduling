import csv
import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

from generate_tasks import generate_dataset, generate_task_set, load_tasks, uunifast


class TaskGeneratorTests(unittest.TestCase):
    def test_uunifast(self):
        rng = Mock()
        rng.random.side_effect = [0.25, 0.75]
        self.assertEqual(uunifast(3, 1, rng), [0.5, 0.125, 0.375])
        self.assertEqual(uunifast(1, 0.8, random.Random(1)), [0.8])

    def test_seed(self):
        tasks = generate_task_set(100, 1, 1, 28)
        self.assertEqual(tasks, generate_task_set(100, 1, 1, 28))
        self.assertNotEqual(tasks, generate_task_set(100, 1, 1, 29))

    def test_settings(self):
        tasks = generate_task_set(100, 1.5, 2, 1, hi_factor=1.5, periods=(40,))
        for t in tasks:
            self.assertEqual(t.period, 40)
            if t.criticality == "HC":
                self.assertEqual(t.c_hi, t.c_lo * 1.5)

    def test_invalid_inputs(self):
        for inputs in [(1, 1, 1), (100, 0, 1), (100, 1, -1), (2, 2, 1)]:
            with self.assertRaises(ValueError):
                generate_task_set(*inputs, seed=18)
        with self.assertRaises(ValueError):
            generate_task_set(100, 1, 1, 18, hi_factor=1)

    def test_discard(self):
        for seed in range(30):
            tasks = generate_task_set(2, 1.2, 1, seed)
            self.assertAlmostEqual(sum(t.u_lo for t in tasks), 1.2)
            for t in tasks:
                self.assertLessEqual(t.c_hi or t.c_lo, t.deadline)

    def test_full_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(generate_dataset(root), 90)
            with (root / "summary.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(set(r["seed"] for r in rows)), 90)
            self.assertEqual(len(set(r["file"] for r in rows)), 90)
            counts = {0.5: 33, 1.0: 50, 2.0: 67}
            scenarios = Counter()
            for row in rows:
                total, ratio = float(row["target_u"]), float(row["target_ratio"])
                scenarios[total, ratio] += 1
                tasks = load_tasks(root / row["file"])
                self.assertEqual(tasks, generate_task_set(100, total, ratio, int(row["seed"])))
                self.assertEqual(len({t.task_id for t in tasks}), 100)
                self.assertEqual(Counter(t.criticality for t in tasks),
                                 {"LC": counts[ratio], "HC": 100 - counts[ratio]})
                self.assertAlmostEqual(math.fsum(t.c_lo / t.period for t in tasks), total, places=12)
                for t in tasks:
                    self.assertEqual(t.period, t.deadline)
                    self.assertTrue(0 < t.c_lo <= t.deadline)
                    if t.criticality == "HC":
                        self.assertTrue(t.c_lo < t.c_hi <= t.deadline)
                        self.assertEqual(t.c_hi, 2 * t.c_lo)
                    else:
                        self.assertIsNone(t.c_hi)
            self.assertEqual(scenarios, {(u, r): 10 for u in (1, 1.5, 2) for r in counts})


if __name__ == "__main__":
    unittest.main()
