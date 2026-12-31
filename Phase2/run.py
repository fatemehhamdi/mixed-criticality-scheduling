"""Train on synthetic task sets and compare frozen Q-learning with EDF-VD."""
import argparse
import csv
import math
import random
from pathlib import Path

from Phase1.algorithms.mapping import map_tasks
from Phase1.algorithms.scheduling import edf_vd_check
from Phase1.generate_tasks import DATA_DIR, RATIOS, UTILIZATIONS, generate_task_set, load_tasks
from .policy import Agent
from .simulator import simulate
from .report import report

OUTPUT = Path(__file__).resolve().parent / "results_v2"
PROBABILITIES = (0.1, 0.3)
CORES = (2, 4, 8)
MAPPINGS = ("WFD", "BFD")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace(tasks, horizon, seed, probability):
    rng = random.Random(seed)
    return {(t.task_id, r) for t in tasks if t.criticality == "HC"
            for r in range(0, horizon, t.period) if rng.random() < probability}


def partition(tasks, cores, mapping):
    _, groups, _ = map_tasks(tasks, cores, mapping)
    result = []
    for core in range(cores):
        group = groups.get(core, [])
        ok, _, _, x = edf_vd_check(group)
        if not ok:
            return None
        result.append((group, x))
    return result


def train(agent, rounds, seed, checkpoint=None):
    rng = random.Random(seed)
    for i in range(rounds):
        for u in UTILIZATIONS:
            for ratio in RATIOS:
                tasks = generate_task_set(100, u, ratio, rng.randrange(10**9, 10**12))
                horizon = math.lcm(*(t.period for t in tasks))
                for cores in CORES:
                    for mapping in MAPPINGS:
                        groups = partition(tasks, cores, mapping)
                        if groups is None:
                            continue
                        for p in PROBABILITIES:
                            events = trace(tasks, horizon, rng.getrandbits(64), p)
                            for group, x in groups:
                                simulate(group, x, horizon, events, p, agent, training=True)
        if checkpoint and (i == 0 or (i + 1) % 5 == 0):
            checkpoint(i + 1)
        print(f"Training {i+1}/{rounds} | {len(agent.q)} state-action pairs", flush=True)


def evaluate(agent, seed):
    rows, details = [], []
    with (DATA_DIR / "summary.csv").open(newline="", encoding="utf-8") as stream:
        items = list(csv.DictReader(stream))
    expected = {(u, r, i) for u in UTILIZATIONS for r in RATIOS for i in range(1, 11)}
    keys = [(float(t["target_u"]), float(t["target_ratio"]), int(t["run"])) for t in items]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Expected the 90 Phase 1 task sets")
    for item, (u, ratio, run) in zip(items, keys):
        tasks = load_tasks(DATA_DIR / item["file"])
        horizon = math.lcm(*(t.period for t in tasks))
        event_seed = f"{seed}-test-{item['file']}"
        traces = {p: trace(tasks, horizon, event_seed, p) for p in PROBABILITIES}
        for cores in CORES:
            for mapping in MAPPINGS:
                groups = partition(tasks, cores, mapping)
                for p, events in traces.items():
                    case = dict(file=item["file"], run=run, u=u, ratio=ratio, cores=cores,
                                mapping=mapping, p=p, horizon=horizon, overruns=len(events))
                    row = dict(**case, accepted=groups is not None)
                    if groups is not None:
                        for name, policy in (("base", None), ("rl", agent)):
                            stats = []
                            for core, (group, x) in enumerate(groups):
                                result = simulate(group, x, horizon, events, p, policy)
                                details.append(dict(**case, method=name, core=core, x=x, **result))
                                stats.append(result)
                            totals = {k: sum(s[k] for s in stats) for k in
                                      ("energy", "dynamic", "lc_done", "lc_total", "hc_done",
                                       "hc_total", "speed_time", "busy", "switches")}
                            totals["qos"] = 100 * totals["lc_done"] / totals["lc_total"]
                            totals["alpha"] = totals["speed_time"] / totals["busy"]
                            totals["hc_misses"] = totals["hc_total"] - totals["hc_done"]
                            row.update({f"{name}_{k}": v for k, v in totals.items()})
                        row["saving_pct"] = 100 * (1 - row["rl_energy"] / row["base_energy"])
                        row["gain_pp"] = row["rl_qos"] - row["base_qos"]
                    rows.append(row)
    if not details:
        raise ValueError("No accepted mappings")
    # A rejected mapping has no measurements, including when it is the first row.
    columns = max(rows, key=len)
    return [{k: row.get(k) for k in columns} for row in rows], details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    agent = Agent(args.seed)
    train(agent, args.rounds, args.seed)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "q_table.csv", [
        dict(seed=args.seed, rounds=args.rounds, state=state, alpha=a, keep=f,
             q=value, visits=agent.visits[state, (a, f)])
        for (state, (a, f)), value in sorted(agent.q.items())])
    rows, details = evaluate(agent, args.seed)
    write_csv(out / "runs.csv", rows)
    write_csv(out / "cores.csv", details)
    decisions = [r for r in details if r["method"] == "rl"]
    total = sum(1 + r["switches"] for r in decisions)
    print(f"Unseen decisions: {sum(r['unseen'] for r in decisions)}/{total}")
    report(rows, out)
    accepted = [r for r in rows if r["accepted"]]
    misses = sum(r["base_hc_misses"] + r["rl_hc_misses"] for r in accepted)
    print(f"{len(accepted)}/{len(rows)} paired cases accepted | HC misses: {misses}")
    print(out)


if __name__ == "__main__":
    main()
