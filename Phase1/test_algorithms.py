import unittest

from generate_tasks import Task
from algorithms.mapping import map_tasks
from algorithms.scheduling import (
    edf_check,
    edf_vd_check,
)
from algorithms.simulator import simulate_core


class AlgorithmTests(unittest.TestCase):

    def test_wfd(self):
        tasks = [
            Task("T1", "LC", 10, 10, 6, None),
            Task("T2", "LC", 10, 10, 4, None),
            Task("T3", "LC", 10, 10, 3, None),
        ]

        assignment, _, _ = map_tasks(
            tasks, 2, "WFD"
        )

        self.assertEqual(
            assignment,
            {"T1": 0, "T2": 1, "T3": 1}
        )

    def test_bfd(self):
        tasks = [
            Task("T1", "LC", 10, 10, 6, None),
            Task("T2", "LC", 10, 10, 4, None),
            Task("T3", "LC", 10, 10, 3, None),
        ]

        assignment, _, _ = map_tasks(
            tasks, 2, "BFD"
        )

        self.assertEqual(
            assignment,
            {"T1": 0, "T2": 0, "T3": 1}
        )

    def test_edf_boundary(self):
        tasks = [
            Task("T1", "LC", 10, 10, 6, None),
            Task("T2", "LC", 10, 10, 4, None),
        ]

        self.assertTrue(edf_check(tasks)[0])

    def test_edf_overload(self):
        tasks = [
            Task("T1", "LC", 10, 10, 7, None),
            Task("T2", "LC", 10, 10, 5, None),
        ]

        self.assertFalse(edf_check(tasks)[0])

    def test_edf_vd_invalid_interval(self):
        tasks = [
            Task("L", "LC", 10, 10, 7, None),
            Task("H", "HC", 10, 10, 3, 6),
        ]

        self.assertFalse(
            edf_vd_check(tasks)[0]
        )

    def test_edf_vd_valid_interval(self):
        tasks = [
            Task("L", "LC", 100, 100, 10, None),
            Task("H", "HC", 100, 100, 45, 90),
        ]

        ok, low, high, x = edf_vd_check(tasks)

        self.assertTrue(ok)
        self.assertAlmostEqual(low, 0.5)
        self.assertAlmostEqual(high, 1.0)
        self.assertAlmostEqual(x, 0.75)

    def test_only_hc(self):
        tasks = [
            Task("H", "HC", 10, 10, 3, 6)
        ]

        self.assertTrue(
            edf_vd_check(tasks)[0]
        )

    def test_only_lc(self):
        tasks = [
            Task("L", "LC", 10, 10, 5, None)
        ]

        self.assertTrue(
            edf_vd_check(tasks)[0]
        )

    def test_empty_core(self):
        self.assertTrue(edf_check([])[0])
        self.assertTrue(edf_vd_check([])[0])

    def test_edf_execution(self):
        tasks = [
            Task("L", "LC", 6, 6, 1, None),
            Task("H", "HC", 10, 10, 2, 4),
        ]

        result = simulate_core(
            tasks,
            algorithm="EDF",
            record_trace=True
        )

        self.assertTrue(result["schedulable"])

        self.assertEqual(
            result["trace"][0]["task_id"], "L"
        )

    def test_virtual_deadline(self):
        tasks = [
            Task("L", "LC", 6, 6, 1, None),
            Task("H", "HC", 10, 10, 2, 4),
        ]

        result = simulate_core(
            tasks,
            algorithm="EDF-VD",
            x=0.5,
            record_trace=True
        )

        self.assertEqual(
            result["trace"][0]["task_id"], "H"
        )

    def test_mode_switch(self):
        tasks = [
            Task("L", "LC", 6, 6, 1, None),
            Task("H", "HC", 10, 10, 2, 4),
        ]

        result = simulate_core(
            tasks,
            algorithm="EDF-VD",
            x=0.5,
            overrun_jobs={("H", 0)},
            record_trace=True
        )

        self.assertEqual(
            result["final_mode"], "HI"
        )

        self.assertAlmostEqual(
            result["switch_time"], 2.0
        )

        self.assertGreater(
            result["dropped_jobs"], 0
        )

        self.assertTrue(
            result["schedulable"]
        )

    def test_deadline_miss(self):
        tasks = [
            Task("T1", "LC", 10, 10, 7, None),
            Task("T2", "LC", 10, 10, 5, None),
        ]

        result = simulate_core(tasks)

        self.assertFalse(
            result["schedulable"]
        )

    def test_preemption(self):
        tasks = [
            Task("A", "LC", 4, 4, 1, None),
            Task("B", "LC", 10, 10, 6, None),
        ]

        result = simulate_core(
            tasks,
            record_trace=True
        )

        order = [
            job["task_id"]
            for job in result["trace"]
        ]

        self.assertEqual(
            order[:3], ["A", "B", "A"]
        )


if __name__ == "__main__":
    unittest.main()