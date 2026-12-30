import heapq
import math
from dataclasses import dataclass, field


EPS = 1e-10


@dataclass(order=True)
class Job:
    effective_deadline: float
    task_id: str
    release: float

    deadline: float = field(compare=False)
    criticality: str = field(compare=False)
    remaining: float = field(compare=False)
    c_lo: float = field(compare=False)
    executed: float = field(
        default=0.0, compare=False
    )


def simulate_core(
    tasks,
    algorithm="EDF",
    x=1.0,
    horizon=None,
    overrun_jobs=None,
    record_trace=False,
):
    tasks = list(tasks)

    if algorithm not in {"EDF", "EDF-VD"}:
        raise ValueError("Invalid scheduling algorithm")

    if not 0 < x <= 1:
        raise ValueError("x must be in (0, 1]")

    if horizon is None:
        horizon = math.lcm(
            *(t.period for t in tasks)
        ) if tasks else 0

    if horizon < 0:
        raise ValueError("Invalid horizon")

    overrun_jobs = set(overrun_jobs or ())

    releases = []
    ready = []
    trace = []
    misses = []

    mode = "LO"
    time = 0.0
    switch_time = None

    completed = 0
    dropped = 0

    for index, task in enumerate(tasks):
        heapq.heappush(
            releases, (0.0, index)
        )

    while True:

        # Check real deadline misses
        for job in ready:
            if (
                job.deadline <= time + EPS
                and job.remaining > EPS
            ):
                misses.append(
                    (job.task_id, job.release)
                )

        if misses or time >= horizon - EPS:
            break

        # Release new jobs
        while (
            releases
            and releases[0][0] <= time + EPS
        ):
            release, index = heapq.heappop(
                releases
            )

            task = tasks[index]

            next_release = release + task.period

            if next_release < horizon - EPS:
                heapq.heappush(
                    releases,
                    (next_release, index)
                )

            if (
                mode == "HI"
                and task.criticality == "LC"
            ):
                dropped += 1
                continue

            deadline = release + task.deadline

            effective_deadline = deadline

            if (
                algorithm == "EDF-VD"
                and mode == "LO"
                and task.criticality == "HC"
            ):
                effective_deadline = (
                    release + x * task.deadline
                )

            execution = task.c_lo

            if (
                task.criticality == "HC"
                and (task.task_id, release)
                in overrun_jobs
            ):
                execution = task.c_hi

            job = Job(
                effective_deadline=effective_deadline,
                task_id=task.task_id,
                release=release,
                deadline=deadline,
                criticality=task.criticality,
                remaining=execution,
                c_lo=task.c_lo,
            )

            heapq.heappush(ready, job)

        next_release = (
            releases[0][0]
            if releases else horizon
        )

        # Idle processor
        if not ready:
            time = min(next_release, horizon)
            continue

        # Select earliest deadline
        job = heapq.heappop(ready)

        duration = min(
            job.remaining,
            next_release - time,
            horizon - time,
            job.deadline - time,
        )

        # Detect deadlines of waiting jobs
        if ready:
            duration = min(
                duration,
                min(j.deadline for j in ready)
                - time
            )

        # Stop exactly at the LO budget
        if (
            algorithm == "EDF-VD"
            and mode == "LO"
            and job.criticality == "HC"
        ):
            duration = min(
                duration,
                max(0.0, job.c_lo - job.executed)
            )

        start = time

        job.remaining -= duration
        job.executed += duration
        time += duration

        if record_trace and duration > EPS:
            trace.append({
                "task_id": job.task_id,
                "release": job.release,
                "start": start,
                "end": time,
                "mode": mode,
                "deadline": job.deadline,
                "effective_deadline":
                    job.effective_deadline,
            })

        # Job completion
        if job.remaining <= EPS:
            completed += 1
            continue

        # LO to HI mode switch
        if (
            algorithm == "EDF-VD"
            and mode == "LO"
            and job.criticality == "HC"
            and job.executed >= job.c_lo - EPS
        ):
            mode = "HI"
            switch_time = time

            heapq.heappush(ready, job)

            high_jobs = []

            for waiting in ready:
                if waiting.criticality == "HC":
                    waiting.effective_deadline = (
                        waiting.deadline
                    )
                    high_jobs.append(waiting)
                else:
                    dropped += 1

            ready = high_jobs
            heapq.heapify(ready)

        else:
            heapq.heappush(ready, job)

    return {
        "schedulable": len(misses) == 0,
        "completed_jobs": completed,
        "dropped_jobs": dropped,
        "deadline_misses": misses,
        "final_mode": mode,
        "switch_time": switch_time,
        "trace": trace,
    }