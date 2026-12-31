"""One synchronous hyperperiod, with an independent mode switch on each core."""
import heapq
from dataclasses import dataclass

from Phase1.algorithms.scheduling import utilization_terms
from .policy import Reclaimer, hi_actions, lo_actions


@dataclass
class Job:
    task: object
    deadline: int
    actual: float
    executed: float = 0.0


def simulate(tasks, x, horizon, overruns, probability, agent=None, training=False):
    if any(t.deadline != t.period or horizon % t.period for t in tasks):
        raise ValueError("Expected implicit deadlines and a whole hyperperiod")
    lc, _, hi = utilization_terms(tasks)
    lc_total = sum(horizon // t.period for t in tasks if t.criticality == "LC")
    hc_total = sum(horizon // t.period for t in tasks if t.criticality == "HC")
    releases = [(r, t.task_id, t) for t in tasks for r in range(0, horizon, t.period)]
    heapq.heapify(releases)
    ready = []
    now = dynamic = busy = weighted_speed = 0.0
    lc_done = hc_done = 0
    switch = None
    controller = None
    review = hi_busy = hi_weighted = 0.0
    reservation = None
    unseen = 0
    retained = set()
    options = lo_actions(tasks, x)
    if not options:
        raise ValueError("Infeasible EDF-VD mapping")
    state = ("LO", probability, round(lc * 10), round(hi * 10), options[0][0])
    if agent and not training:
        unseen += int(not any((state, a) in agent.q for a in options))
    action = agent.choose(state, options, training) if agent else (1.0, 1.0)
    speed = initial_speed = action[0]
    phase_energy = phase_done = 0

    def reward():
        service = (lc_done - phase_done) / max(1, lc_total)
        energy = (dynamic - phase_energy) / (2 * horizon)
        return agent.weight * service - energy

    while ready or releases:
        if not ready:
            now = max(now, releases[0][0])
        while releases and releases[0][0] <= now:
            release, tid, task = heapq.heappop(releases)
            if switch is not None and task.criticality == "LC" and tid not in retained:
                continue
            deadline = release + task.period
            priority = deadline
            actual = task.c_lo
            if task.criticality == "HC":
                if switch is None:
                    priority = release + x * task.period
                if (tid, release) in overruns:
                    actual = task.c_hi
            heapq.heappush(ready, (priority, tid, Job(task, deadline, actual)))
        if not ready:
            continue

        next_event = releases[0][0] if releases else horizon
        if controller and now >= review:
            speed = controller.speed(ready, now, next_event)
            review = next_event
        priority, tid, job = heapq.heappop(ready)
        is_hc = job.task.criticality == "HC"
        limit = job.task.c_lo if is_hc and switch is None else job.actual
        finish = now + (limit - job.executed) / speed
        end = min(finish, next_event)
        reached = finish <= next_event + 1e-12
        if end > job.deadline + 1e-9 or (not reached and end >= horizon):
            raise RuntimeError(f"Deadline miss: {tid} at {job.deadline}, speed={speed}")
        duration = end - now
        dynamic += 2 * speed ** 3 * duration
        busy += duration
        weighted_speed += duration * speed
        if switch is not None:
            hi_busy += duration
            hi_weighted += duration * speed
        job.executed = limit if reached else job.executed + duration * speed
        now = end

        if not reached:
            heapq.heappush(ready, (priority, tid, job))
        elif job.executed >= job.actual:
            hc_done += int(is_hc)
            lc_done += int(not is_hc)
        else:
            # First unfinished HC at C_LO. Only executed work is visible to the mask.
            switch = now
            reservation = 1.0
            pending = {key: j for _, key, j in ready}
            if any(j.deadline <= now for j in pending.values()):
                raise RuntimeError("Unfinished job at its deadline during mode switch")
            pending[tid] = job
            if agent:
                choices, order = hi_actions(tasks, pending, now, horizon)
                next_state = ("HI", probability, round(hi * 10), round(lc * 10),
                              choices[0][0], int(4 * now / horizon))
                if training:
                    agent.update(state, action, reward(), next_state, choices)
                phase_energy, phase_done = dynamic, lc_done
                state = next_state
                if not training:
                    unseen += int(not any((state, a) in agent.q for a in choices))
                action = agent.choose(state, choices, training)
                speed, fraction = action
                retained = {t.task_id for t in order[:int(fraction * len(order))]}
                reservation = speed
                admitted = [t for t in tasks if t.criticality == "HC" or t.task_id in retained]
                controller = Reclaimer(admitted, horizon, probability, reservation)
            ready = [(j.deadline, key, j) for key, j in pending.items()
                     if j.task.criticality == "HC" or key in retained]
            heapq.heapify(ready)

    if hc_done != hc_total or now > horizon + 1e-9:
        raise RuntimeError("Incomplete hyperperiod or missing HC jobs")
    if training:
        agent.update(state, action, reward())
    return dict(lc_total=lc_total, lc_done=lc_done, hc_total=hc_total, hc_done=hc_done,
                dynamic=dynamic, energy=horizon + dynamic, busy=busy,
                speed_time=weighted_speed, switches=int(switch is not None),
                alpha_lo=initial_speed, alpha_hi=hi_weighted / hi_busy if hi_busy else None,
                reservation=reservation, unseen=unseen,
                switch_time=switch, retained_tasks=len(retained))
