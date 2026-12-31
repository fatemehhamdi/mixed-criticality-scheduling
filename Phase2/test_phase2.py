import unittest

from Phase1.generate_tasks import Task
from Phase1.algorithms.scheduling import edf_vd_check
from .policy import Agent, Reclaimer, hi_actions, lo_actions
from .run import partition, trace
from .simulator import Job, simulate


class Phase2Tests(unittest.TestCase):
    def setUp(self):
        self.h = Task("H", "HC", 10, 10, 1, 2)
        self.l = Task("L", "LC", 10, 10, 1, None)
        self.tasks = [self.h, self.l]
        self.x = edf_vd_check(self.tasks)[-1]

    def test_no_overrun(self):
        result = simulate(self.tasks, self.x, 10, set(), 0.1)
        self.assertEqual(result["energy"], 14)
        self.assertEqual(result["lc_done"], 1)
        self.assertEqual(result["switches"], 0)

    def test_switch_after_lo_budget(self):
        events = {("H", 0)}
        base = simulate(self.tasks, self.x, 10, events, 0.1)
        rl = simulate(self.tasks, self.x, 10, events, 0.1, Agent(18))
        self.assertEqual(base["switch_time"], 1)
        self.assertEqual(base["lc_done"], 0)
        self.assertEqual(rl["lc_done"], 1)
        self.assertEqual(rl["hc_done"], 1)
        self.assertLess(rl["energy"], base["energy"])

    def test_energy_at_quarter_speed(self):
        result = simulate([self.l], 1, 10, set(), 0.1, Agent(1))
        self.assertEqual(result["busy"], 4)
        self.assertAlmostEqual(result["energy"], 10 + 2 * 0.25 ** 2)

    def test_masks(self):
        self.assertNotIn((0.25, 1.0), lo_actions(self.tasks, self.x))
        pending = {"H": Job(self.h, 10, 2, 1), "L": Job(self.l, 10, 1)}
        choices, _ = hi_actions(self.tasks, pending, 9, 10)
        self.assertEqual(choices, [(1.0, 0.0)])

    def test_worst_case_and_frozen_evaluation(self):
        tasks = self.tasks + [Task("B", "HC", 20, 20, 2, 4)]
        x = edf_vd_check(tasks)[-1]
        events = trace(tasks, 20, 18, 1.0)
        agent = Agent(18)
        for _ in range(20):
            result = simulate(tasks, x, 20, events, 1.0, agent, training=True)
            self.assertEqual(result["hc_done"], 3)
        before = agent.q.copy()
        self.assertTrue(before)
        simulate(tasks, x, 20, events, 1.0, agent)
        self.assertEqual(before, agent.q)

    def test_infeasible_mapping(self):
        tasks = [Task(str(i), "HC", 10, 10, 3, 6) for i in range(2)]
        self.assertIsNone(partition(tasks, 1, "WFD"))

    def test_nested_traces(self):
        self.assertLessEqual(trace(self.tasks, 1000, 18, 0.1),
                             trace(self.tasks, 1000, 18, 0.3))

    def test_reserve_future_work(self):
        h = Task("H", "HC", 10, 10, 2, 4)
        l = Task("L", "LC", 20, 20, 4, None)
        guard = Reclaimer([h, l], 20, 0.1, 0.625)
        ready = [(10, "H", Job(h, 10, 2)), (20, "L", Job(l, 20, 4))]
        # 12 units due by 20, only 6.25 can be deferred to the second interval.
        self.assertAlmostEqual(guard.speed(ready, 0, 10), 0.575)
        second = [(20, "H", Job(h, 20, 2))]
        self.assertAlmostEqual(guard.speed(second, 10, 20), 0.42)

    def test_all_overrun_patterns(self):
        from itertools import combinations
        tasks = self.tasks + [Task("B", "HC", 20, 20, 2, 4)]
        x = edf_vd_check(tasks)[-1]
        events = [("H", 0), ("H", 10), ("B", 0)]
        for size in range(4):
            for pattern in combinations(events, size):
                result = simulate(tasks, x, 20, set(pattern), 0.1, Agent(18))
                self.assertEqual(result["hc_done"], 3)
                if pattern:
                    self.assertLessEqual(result["alpha_hi"], result["reservation"] + 1e-10)
