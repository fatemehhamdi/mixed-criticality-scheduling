import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PHASE_DIR = Path(__file__).resolve().parents[1]

RESULTS = PHASE_DIR / "results"
FIGURES = RESULTS / "figures"


def plot_results():

    FIGURES.mkdir(
        parents=True, exist_ok=True
    )

    with (
        RESULTS / "phase1_aggregate.csv"
    ).open(
        newline="", encoding="utf-8"
    ) as file:

        rows = list(csv.DictReader(file))

    scenarios = sorted({
        (
            float(r["target_u"]),
            float(r["target_ratio"])
        )
        for r in rows
    })

    styles = [
        ("WFD", "edf_success_rate",
         "EDF (LO) + WFD", "#2563eb", "o"),

        ("BFD", "edf_success_rate",
         "EDF (LO) + BFD", "#16a34a", "s"),

        ("WFD", "edf_vd_success_rate",
         "EDF-VD + WFD", "#dc2626", "^"),

        ("BFD", "edf_vd_success_rate",
         "EDF-VD + BFD", "#9333ea", "D"),
    ]

    for utilization, ratio in scenarios:

        fig, ax = plt.subplots(
            figsize=(9, 5.5)
        )

        cores = [2, 4, 8]

        positions = list(range(len(cores)))

        width = 0.19

        for index, (
            mapping, metric, label, color, _
        ) in enumerate(styles):

            selected = {
                int(r["n_cores"]):
                float(r[metric]) * 100

                for r in rows

                if float(r["target_u"]) == utilization
                and float(r["target_ratio"]) == ratio
                and r["mapping"] == mapping
            }

            values = [
                selected[c] for c in cores
            ]

            offset = (index - 1.5) * width

            bars = ax.bar(
                [p + offset for p in positions],
                values,
                width=width,
                label=label,
                color=color,
            )

            for bar in bars:
                value = bar.get_height()

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 1,
                    f"{value:.0f}%",
                    ha="center",
                    fontsize=8,
                )

        ax.set_title(
            f"Schedulability | U = {utilization:g}"
            f" | LC/HC = {ratio:g}"
        )

        ax.set_xlabel("Number of cores")
        ax.set_ylabel("Acceptance rate (%)")

        ax.set_xticks(positions)
        ax.set_xticklabels(cores)

        ax.set_ylim(0, 115)

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3
        )

        ax.set_axisbelow(True)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
        )

        fig.tight_layout()

        filename = (
            f"schedulability_U{utilization:g}"
            f"_R{ratio:g}.png"
        )

        fig.savefig(
            FIGURES / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", filename)


if __name__ == "__main__":
    plot_results()