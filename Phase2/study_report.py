"""Validate paired inputs and draw the held-out learning curves."""
import csv
from statistics import mean
from .run import OUTPUT, write_csv
from .report import plt


def read(path):
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def key(r):
    return r["file"], r["cores"], r["mapping"], r["p"]


def build(out):
    base = {key(r): r for r in read(OUTPUT / "runs.csv") if r["accepted"] == "True"}
    fig, ax = plt.subplots(figsize=(9, 4.7))
    summary = []
    for name in ("heuristic", "q_18_1", "q_19_1", "q_20_1", "q_18_0.5", "q_18_2"):
        rows = read(out / (name + ".csv"))
        assert len(rows) == len(base) and {key(r) for r in rows} == base.keys()
        assert all(int(r["misses"]) == 0 for r in rows)
        if name == "q_18_1":
            assert all(float(r[k]) == float(base[key(r)]["rl_" + k])
                       for r in rows for k in ("energy", "qos", "alpha"))
        if name == "heuristic":
            reference = {key(r): r for r in rows}
        if name in ("q_18_1", "q_19_1", "q_20_1"):
            curve = read(out / f"curve_{name}.csv")
            ax.plot([int(r["step"]) for r in curve], [float(r["score"]) for r in curve],
                    marker="o", markersize=4, label="Seed " + name.split("_")[1])
        for c in ("all", "2", "4", "8"):
            group = [r for r in rows if c == "all" or r["cores"] == c]
            summary.append(dict(method=name, cores=c, n=len(group),
                energy=mean(float(r["energy"]) for r in group),
                saving=mean(float(r["saving"]) for r in group),
                qos=mean(float(r["qos"]) for r in group),
                vs_heuristic_pct=mean(100*(1-float(r["energy"])/float(reference[key(r)]["energy"]))
                                      for r in group)))
    write_csv(out / "comparison.csv", summary)
    ax.set(xlabel="Training rounds", ylabel="Mean service fraction minus normalized dynamic energy",
           title="Frozen policies on fixed validation workloads")
    ax.grid(alpha=0.18)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "learning.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    build(OUTPUT.parent / "study_results")
