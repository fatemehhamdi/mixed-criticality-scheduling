"""Paired means, with missing measurements kept distinct from zero."""
import csv
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("p", "ratio", "u", "cores", "mapping"))].append(row)
    summary = {}
    for key, group in sorted(groups.items()):
        accepted = [r for r in group if r["accepted"]]
        entry = dict(zip(("p", "ratio", "u", "cores", "mapping"), key))
        entry.update(n=len(group), accepted=len(accepted))
        for metric in ("base_energy", "rl_energy", "base_qos", "rl_qos", "base_alpha",
                       "rl_alpha", "saving_pct", "gain_pp", "base_switches", "rl_switches"):
            entry[metric] = mean(r[metric] for r in accepted) if accepted else None
        summary[key] = entry
    return summary


def report(rows, out):
    summary = aggregate(rows)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        first = next(iter(summary.values()))
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerows(summary.values())

    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    labels = {"energy": "Total energy", "qos": "LC jobs completed (%)",
              "alpha": "Mean active frequency (α)"}
    for p in (0.1, 0.3):
        for metric, label in labels.items():
            fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharey=True)
            for i, ratio in enumerate((0.5, 1.0, 2.0)):
                for j, u in enumerate((1.0, 1.5, 2.0)):
                    ax = axes[i, j]
                    ticks = []
                    for k, cores in enumerate((2, 4, 8)):
                        for m, mapping in enumerate(("WFD", "BFD")):
                            pos = 3 * k + m
                            row = summary[p, ratio, u, cores, mapping]
                            ticks.append(f"{cores} {mapping[0]}\nn={row['accepted']}")
                            if not row["accepted"]:
                                ax.text(pos, 0.04, "N/A", ha="center", fontsize=8,
                                        transform=ax.get_xaxis_transform(), color="#666666")
                    positions = [0, 1, 3, 4, 6, 7]
                    for method, offset, color, name in (
                        ("base", -0.2, "#385777", "EDF-VD"),
                        ("rl", 0.2, "#099482", "Q-learning"),
                    ):
                        values = [summary[p, ratio, u, c, m][method + "_" + metric]
                                  for c in (2, 4, 8) for m in ("WFD", "BFD")]
                        ax.bar([v + offset for v in positions],
                               [v if v is not None else float("nan") for v in values],
                               width=0.39, color=color, label=name)
                    ax.set_xticks(positions, ticks, fontsize=8)
                    ax.set_title(f"LC/HC = {ratio:g}    U = {u:g}", fontsize=11)
                    ax.set_axisbelow(True)
                    ax.grid(axis="y", alpha=0.2)
                    ax.set_ylim(bottom=0)
                    if metric != "energy":
                        ax.set_ylim(0, 105 if metric == "qos" else 1.05)
            fig.suptitle(f"{label}   |   HC overrun probability {p:.0%}", fontsize=16)
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
                       ncol=2, bbox_to_anchor=(0.5, 0.95), frameon=False)
            fig.text(0.5, 0.02, "Cores and mapping (W = WFD, B = BFD)   ·   n = admitted sets out of 10",
                     ha="center")
            fig.tight_layout(rect=(0, 0.045, 1, 0.91))
            fig.savefig(figures / f"{metric}_{int(p*100)}.png", dpi=160)
            plt.close(fig)
