from collections import defaultdict


def map_tasks(tasks, n_cores, strategy):
    if n_cores < 1:
        raise ValueError("n_cores must be positive")
    if strategy not in {"WFD", "BFD"}:
        raise ValueError("strategy must be WFD or BFD")

    ordered = sorted(tasks, key=lambda task: (-task.u_lo, task.task_id))
    loads = [0.0] * n_cores
    assignment = {}
    for task in ordered:
        if strategy == "WFD":
            core = min(range(n_cores), key=lambda index: (loads[index], index))
        else:
            fits = [index for index in range(n_cores)
                    if loads[index] + task.u_lo <= 1.0 + 1e-12]
            if fits:
                core = min(fits, key=lambda index: (-loads[index], index))
            else:
                core = min(range(n_cores), key=lambda index: (loads[index], index))
        assignment[task.task_id] = core
        loads[core] += task.u_lo

    groups = defaultdict(list)
    for task in tasks:
        groups[assignment[task.task_id]].append(task)
    return assignment, dict(groups), loads
