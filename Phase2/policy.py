"""Tabular Q-learning with analytical action masks."""
from collections import defaultdict
from random import Random

from Phase1.algorithms.scheduling import utilization_terms

SPEEDS = (0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
EPS = 1e-12


def lo_actions(tasks, x):
    lc, hc, hi = utilization_terms(tasks)
    # Both EDF-VD inequalities at the selected constant LO speed.
    minimum = max(lc + hc / x, x * lc + hi)
    return [(a, 1.0) for a in SPEEDS if a + EPS >= minimum]


def hi_actions(tasks, pending, now, horizon):
    """Return safe (speed, retained fraction) choices and the LC priority order."""
    order = sorted((t for t in tasks if t.criticality == "LC"),
                   key=lambda t: (t.c_lo, t.task_id))
    demand = defaultdict(float)
    utilization = 0.0

    def reserve(task):
        nonlocal utilization
        budget = task.c_hi if task.criticality == "HC" else task.c_lo
        utilization += budget / task.period
        job = pending.get(task.task_id)
        if job is not None:
            demand[job.deadline] += max(0.0, budget - job.executed)
        # A release at the switch instant has not yet entered the queue.
        first = (int(now // task.period) + 1) * task.period
        if now % task.period == 0:
            first = int(now)
        for release in range(first, horizon, task.period):
            demand[release + task.period] += budget

    for task in tasks:
        if task.criticality == "HC":
            reserve(task)

    actions = []
    count = 0
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        target = int(fraction * len(order))
        if target == count and fraction:
            continue
        for task in order[count:target]:
            reserve(task)
        count = target
        # Intervals starting later than now contain only new implicit-deadline
        # jobs, bounded by utilization. Check every prefix for carry-in jobs.
        required = utilization
        work = 0.0
        for deadline in sorted(demand):
            work += demand[deadline]
            required = max(required, work / (deadline - now))
        # At fixed retention a larger reservation is unnecessary for feasibility.
        for a in SPEEDS:
            if a + EPS >= required:
                actions.append((a, fraction))
                break
    if not actions:
        raise RuntimeError("No safe HI action, even at full speed with HC only")
    return actions, order


class Reclaimer:
    """Reclaim unused HC budgets without changing the admitted task set."""

    def __init__(self, tasks, horizon, probability, reservation):
        self.reservation = reservation
        lc, lo, hi = utilization_terms(tasks)
        self.target = max(0.25, lc + lo + probability * (hi - lo))
        self.future = defaultdict(list)
        for task in tasks:
            budget = task.c_hi if task.criticality == "HC" else task.c_lo
            for release in range(0, horizon, task.period):
                self.future[release].append((release + task.period, budget))
        self.demand = defaultdict(float)
        self.times = sorted(self.future, reverse=True)
        for jobs in self.future.values():
            for deadline, work in jobs:
                self.demand[deadline] += work

    def speed(self, ready, now, end):
        # Called after releases at now. Only future releases remain in demand.
        while self.times and self.times[-1] <= now:
            for deadline, work in self.future[self.times.pop()]:
                self.demand[deadline] -= work
        demand = self.demand.copy()
        for _, _, job in ready:
            t = job.task
            budget = t.c_hi if t.criticality == "HC" else t.c_lo
            demand[job.deadline] += budget - job.executed
        # No release or deadline strictly inside this interval (D = T).
        # Reserve enough capacity for every prefix if nominal speed resumes at end.
        work = 0.0
        minimum = self.target
        for deadline in sorted(demand):
            if deadline <= now:
                continue
            work += demand[deadline]
            need = work - self.reservation * (deadline - end)
            minimum = max(minimum, need / (end - now))
        return min(self.reservation, minimum + 1e-10)


class Agent:
    def __init__(self, seed, weight=1.0):
        self.weight = weight
        self.rng = Random(seed)
        self.q = {}
        self.visits = defaultdict(int)

    def choose(self, state, actions, training):
        if training:
            unseen = [a for a in actions if (state, a) not in self.q]
            if unseen:
                return self.rng.choice(unseen)
            if self.rng.random() < 0.25:
                return self.rng.choice(actions)
        # Prefer service, then lower speed on ties or in unseen states.
        known = [a for a in actions if (state, a) in self.q]
        return max(known or actions,
                   key=lambda a: (self.q.get((state, a), 0.0), a[1], -a[0]))

    def update(self, state, action, reward, next_state=None, actions=()):
        key = state, action
        self.visits[key] += 1
        future = max((self.q.get((next_state, a), 0.0) for a in actions), default=0.0)
        old = self.q.get(key, 0.0)
        self.q[key] = old + (reward + 0.98 * future - old) / self.visits[key] ** 0.65
