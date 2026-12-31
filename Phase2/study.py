"""Fixed-test comparison. Run as python -m Phase2.study."""
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from .run import (OUTPUT, Agent, evaluate, train, write_csv, generate_task_set,
                  partition, trace, simulate, PROBABILITIES, RATIOS, UTILIZATIONS, CORES)
from math import lcm

OUT = OUTPUT.parent / "study_results"


def validation():
    for i, u in enumerate(UTILIZATIONS):
        for j, ratio in enumerate(RATIOS):
            tasks = generate_task_set(100, u, ratio, 5000 + 3*i + j)
            horizon = lcm(*(t.period for t in tasks))
            for cores in CORES:
                groups = partition(tasks, cores, "WFD")
                if groups:
                    for p in PROBABILITIES:
                        events = trace(tasks, horizon, f"validation-{i}-{j}", p)
                        yield groups, horizon, events, p


def experiment(config):
    seed, weight = config
    name = f"q_{seed}_{weight:g}" if seed else "heuristic"
    agent = Agent(seed, weight)
    history = []
    valid = list(validation())

    def checkpoint(step):
        scores = []
        for groups, horizon, events, p in valid:
            for tasks, x in groups:
                r = simulate(tasks, x, horizon, events, p, agent)
                scores.append(weight*r["lc_done"]/max(r["lc_total"], 1)
                              - r["dynamic"]/(2*horizon))
        history.append(dict(method=name, step=step, score=mean(scores), pairs=len(agent.q)))

    # Empty table selects the largest safe fraction and lowest matching speed.
    if seed:
        checkpoint(0)
        train(agent, 60, seed, checkpoint)
    rows, _ = evaluate(agent, 18)
    pairs = [dict(method=name, file=r["file"], cores=r["cores"], mapping=r["mapping"],
                  p=r["p"], energy=r["rl_energy"], qos=r["rl_qos"], alpha=r["rl_alpha"],
                  saving=r["saving_pct"], misses=r["rl_hc_misses"])
             for r in rows if r["accepted"]]
    write_csv(OUT / f"{name}.csv", pairs)
    if history:
        write_csv(OUT / f"curve_{name}.csv", history)
    print(name, len(pairs), mean(r["saving"] for r in pairs), mean(r["qos"] for r in pairs))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    configs = [(0, 1), (18, 1), (19, 1), (20, 1), (18, 0.5), (18, 2)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(experiment, configs))
    from .study_report import build
    build(OUT)
