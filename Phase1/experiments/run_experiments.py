import argparse
import csv
import sys

from collections import defaultdict
from pathlib import Path


PHASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE_DIR))

from generate_tasks import load_tasks
from algorithms.mapping import map_tasks
from algorithms.scheduling import (
    edf_check,
    edf_vd_check,
)
from algorithms.simulator import simulate_core


def save_csv(path, rows):
    if not rows:
        raise ValueError("No experiment data")

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def run(data_dir, output, core_counts=(2, 4, 8)):

    data_dir = Path(data_dir)
    output = Path(output)

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    rows = []
    assignments = []
    core_rows = []

    with (data_dir / "summary.csv").open(
        newline="", encoding="utf-8"
    ) as file:

        for item in csv.DictReader(file):

            tasks = load_tasks(
                data_dir / item["file"]
            )

            for n_cores in core_counts:

                for strategy in ("WFD", "BFD"):

                    assignment, groups, loads = map_tasks(
                        tasks, n_cores, strategy
                    )

                    mapping_success = all(
                        load <= 1.0 + 1e-12
                        for load in loads
                    )

                    for task in tasks:
                        assignments.append({
                            "file": item["file"],
                            "n_cores": n_cores,
                            "mapping": strategy,
                            "task_id": task.task_id,
                            "core": assignment[task.task_id],
                            "u_lo": task.u_lo,
                        })

                    edf_results = []
                    vd_results = []
                    edf_simulations = []
                    vd_simulations = []

                    for core in range(n_cores):

                        core_tasks = groups.get(core, [])

                        edf = edf_check(core_tasks)
                        vd = edf_vd_check(core_tasks)

                        edf_results.append(edf)
                        vd_results.append(vd)

                        edf_sim = simulate_core(
                            core_tasks,
                            algorithm="EDF"
                        )

                        edf_simulations.append(
                            edf_sim["schedulable"]
                        )

                        vd_sim = None

                        if vd[0]:
                            vd_sim = simulate_core(
                                core_tasks,
                                algorithm="EDF-VD",
                                x=vd[3],
                            )

                            vd_simulations.append(
                                vd_sim["schedulable"]
                            )

                        core_rows.append({
                            "file": item["file"],
                            "n_cores": n_cores,
                            "mapping": strategy,
                            "core": core,
                            "n_tasks": len(core_tasks),
                            "u_lo": loads[core],
                            "edf_ok": edf[0],
                            "edf_vd_ok": vd[0],
                            "x_min": vd[1],
                            "x_max": vd[2],
                            "selected_x": vd[3],
                            "edf_sim_lo":
                                edf_sim["schedulable"],
                            "edf_vd_sim_lo":
                                vd_sim["schedulable"]
                                if vd_sim is not None
                                else "NA",
                        })

                    vd_ok = all(
                        r[0] for r in vd_results
                    )

                    mins = [
                        r[1] for r in vd_results
                        if r[1] is not None
                    ]

                    maxes = [
                        r[2] for r in vd_results
                        if r[2] is not None
                    ]

                    xs = [
                        str(r[3])
                        if r[3] is not None
                        else "NA"
                        for r in vd_results
                    ]

                    rows.append({
                        "file": item["file"],
                        "target_u": item["target_u"],
                        "target_ratio": item["target_ratio"],
                        "run": item["run"],
                        "n_cores": n_cores,
                        "mapping": strategy,
                        "mapping_success": mapping_success,

                        "edf_schedulable":
                            all(r[0] for r in edf_results),

                        "edf_overloaded_cores":
                            sum(not r[0] for r in edf_results),

                        "edf_max_core_u": max(loads),

                        "edf_vd_schedulable": vd_ok,

                        "edf_vd_failed_cores":
                            sum(not r[0] for r in vd_results),

                        "edf_vd_max_x_min":
                            max(mins, default=""),

                        "edf_vd_min_x_max":
                            min(maxes, default=""),

                        "edf_vd_selected_x":
                            ";".join(xs),

                        "edf_sim_lo":
                            all(edf_simulations),

                        "edf_vd_sim_lo":
                            all(vd_simulations)
                            if vd_ok else "NA",
                    })

    save_csv(output, rows)

    save_csv(
        output.with_name("phase1_assignments.csv"),
        assignments
    )

    save_csv(
        output.with_name("phase1_core_results.csv"),
        core_rows
    )

    grouped = defaultdict(list)

    for row in rows:
        key = (
            row["target_u"],
            row["target_ratio"],
            row["n_cores"],
            row["mapping"],
        )

        grouped[key].append(row)

    aggregates = []

    for key, group in sorted(
        grouped.items(),
        key=lambda item: (
            float(item[0][0]),
            float(item[0][1]),
            item[0][2],
            item[0][3],
        )
    ):

        total = len(group)

        edf_count = sum(
            r["edf_schedulable"]
            for r in group
        )

        vd_count = sum(
            r["edf_vd_schedulable"]
            for r in group
        )

        mapping_count = sum(
            r["mapping_success"]
            for r in group
        )

        aggregates.append({
            "target_u": key[0],
            "target_ratio": key[1],
            "n_cores": key[2],
            "mapping": key[3],
            "n_sets": total,
            "mapping_success_count": mapping_count,
            "mapping_success_rate": mapping_count / total,
            "edf_success_count": edf_count,
            "edf_success_rate": edf_count / total,
            "edf_vd_success_count": vd_count,
            "edf_vd_success_rate": vd_count / total,
        })

    save_csv(
        output.with_name("phase1_aggregate.csv"),
        aggregates
    )

    print("Experiments:", len(rows))
    print("Assignments:", len(assignments))
    print("Core results:", len(core_rows))
    print("Aggregates:", len(aggregates))

    print(
        "EDF accepted:",
        sum(r["edf_schedulable"] for r in rows)
    )

    print(
        "EDF-VD accepted:",
        sum(r["edf_vd_schedulable"] for r in rows)
    )

    return len(rows)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=PHASE_DIR / "data"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PHASE_DIR / "results"
            / "phase1_results.csv"
        )
    )

    parser.add_argument(
        "--cores",
        type=int,
        nargs="+",
        default=(2, 4, 8)
    )

    args = parser.parse_args()

    run(
        args.data,
        args.output,
        args.cores
    )