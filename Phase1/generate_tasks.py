import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DATA_DIR = Path(__file__).resolve().parent / "data"
PERIODS = (10, 20, 25, 50, 100, 200)
UTILIZATIONS = (1.0, 1.5, 2.0)
RATIOS = (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class Task:
    task_id: str
    criticality: str
    period: int
    deadline: int
    c_lo: float
    c_hi: Optional[float]

    @property
    def u_lo(self):
        return self.c_lo / self.period


def uunifast(n, total, rng):
    if n < 1 or not math.isfinite(total) or total <= 0:
        raise ValueError("Expected n >= 1 and a positive finite total utilization.")
    remaining = total
    values = []
    for k in range(n - 1, 0, -1):
        next_remaining = remaining * rng.random() ** (1 / k)
        values.append(remaining - next_remaining)
        remaining = next_remaining
    values.append(remaining)
    return values


def generate_task_set(n, total, ratio, seed, hi_factor=2.0, periods=PERIODS):
    if n < 2 or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Expected at least two tasks and a positive finite LC/HC ratio.")
    if not math.isfinite(hi_factor) or hi_factor <= 1:
        raise ValueError("The HC execution multiplier must exceed 1.")
    if not periods or any(not isinstance(t, int) or t <= 0 for t in periods):
        raise ValueError("Periods must be positive integers.")

    n_lc = round(n * (ratio / (1 + ratio)))
    n_hc = n - n_lc
    if not n_lc or not n_hc:
        raise ValueError("Both LC and HC tasks are required.")
    if total >= n_lc + n_hc / hi_factor:
        raise ValueError("Total utilization must be below the sum of individual limits.")

    rng = random.Random(seed)
    levels = ["LC"] * n_lc + ["HC"] * n_hc
    rng.shuffle(levels)
    for _ in range(10000):
        values = uunifast(n, total, rng)
        tasks = []
        for i, (level, u) in enumerate(zip(levels, values), start=1):
            period = rng.choice(periods)
            c_lo = period * u
            c_hi = c_lo * hi_factor if level == "HC" else None
            if not 0 < c_lo <= period or (c_hi is not None and not c_lo < c_hi <= period):
                break
            tasks.append(Task(f"T{i}", level, period, period, c_lo, c_hi))
        if len(tasks) == n:
            return tasks
    raise ValueError("No feasible sample after 10000 attempts. Check the parameters.")


def save_tasks(path, tasks):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["task_id", "criticality", "period", "deadline", "C_LO", "C_HI", "U_LO"])
        for t in tasks:
            writer.writerow([t.task_id, t.criticality, t.period, t.deadline,
                             t.c_lo, t.c_hi, t.u_lo])


def load_tasks(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return [
            Task(row["task_id"], row["criticality"], int(row["period"]), int(row["deadline"]),
                 float(row["C_LO"]), float(row["C_HI"]) if row["C_HI"] else None)
            for row in csv.DictReader(file)
        ]


def generate_dataset(output=DATA_DIR, seed=18, hi_factor=2.0, periods=PERIODS):
    output = Path(output)
    rows = []
    for total in UTILIZATIONS:
        for ratio in RATIOS:
            for run in range(1, 11):
                run_seed = seed + len(rows)
                tasks = generate_task_set(100, total, ratio, run_seed, hi_factor, periods)
                path = output / f"U{total:g}_R{ratio:g}" / f"run{run:02d}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                save_tasks(path, tasks)
                lc = sum(t.criticality == "LC" for t in tasks)
                hc = len(tasks) - lc
                rows.append({
                    "file": path.relative_to(output).as_posix(), "run": run, "seed": run_seed,
                    "n_tasks": len(tasks), "n_lc": lc, "n_hc": hc,
                    "target_ratio": ratio, "actual_ratio": lc / hc,
                    "target_u": total, "actual_u": math.fsum(t.u_lo for t in tasks),
                    "hc_u_hi": math.fsum(t.c_hi / t.period for t in tasks if t.c_hi is not None),
                    "hi_factor": hi_factor, "periods": " ".join(map(str, periods)),
                })
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--hi-factor", type=float, default=2.0)
    parser.add_argument("--periods", type=int, nargs="+", default=PERIODS)
    args = parser.parse_args()
    try:
        count = generate_dataset(args.output, args.seed, args.hi_factor, args.periods)
    except ValueError as error:
        parser.error(str(error))
    print(f"Generated {count} sets of 100 tasks. Summary: {args.output / 'summary.csv'}")
