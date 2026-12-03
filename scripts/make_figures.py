"""Figs. 1-2 of the article.

    python scripts/make_figures.py

Writes ``fig1_schedules`` and ``fig2_tradeoffs`` as PDF and
PNG (600 dpi) into figures/ (or ``$OUTAGE_VRPTW_RESULTS/figures``). Style:
journal/cct.mplstyle (serif Times, 7.5-8 pt, full width 16.6 cm). No titles or
free text in the plots; series are named in the legend, panels are (a), (b), (c).

- Fig. 1: final schedules of the 60 outage groups on the three scenario days.
- Fig. 2: paired changes on the moderate day, n = 100, five instances.
  (a) P2, P1w and P2w relative to P1: change in total route duration and in the
  outage-induced stair floors F, %; small hollow markers are the instances
  (100 (x / x_P1 - 1)), large markers the ratio of totals over the instances.
  (b) P2w with stair weight w = 0, 0.1, 0.25, 0.5, 1 min per floor relative to
  w = 0; w = 0 and 0.25 keep the markers of P2 and P2w, other weights are grey
  circles; the line joins the ratios of totals. The panels
  have separate scales.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from outage_vrptw import design, paths  # noqa: E402
from outage_vrptw.model import ScenarioParameters  # noqa: E402
from outage_vrptw.schedules import power_matrix  # noqa: E402

FULL_WIDTH_IN = 6.54
NO_POWER = "0.25"
POWER = "0.92"
SHIFT = "#D55E00"
MARKERS = {"P0": "o", "P1": "o", "P1w": "s", "P2": "^", "P2w": "D", "P3": "v"}
COLORS = {
    "P0": "#000000",
    "P1": "#000000",
    "P1w": "#0072B2",
    "P2": "#009E73",
    "P2w": "#D55E00",
    "P3": "#000000",
}
PLANNERS_WEIGHT = 0.25  # w of P2w, highlighted in Fig. 2b
METADATA = {"pdf": {"CreationDate": None, "ModDate": None}, "png": {"Software": None}}


def save(fig, name: str) -> None:
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(paths.FIGURES / f"{name}.{ext}", metadata=METADATA[ext])
    plt.close(fig)


def panel_label(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom")


def fig1() -> None:
    final = json.loads(paths.SCHEDULES.read_text())["final"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH_IN, 2.6), sharey=True)
    p = ScenarioParameters()
    cmap = matplotlib.colors.ListedColormap([NO_POWER, POWER])
    for ax, letter, day in zip(axes, "abc", design.DAY_ORDER):
        powered = power_matrix(final[design.DAYS[day]])
        n_groups = powered.shape[0]
        ax.imshow(
            powered,
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=1,
            interpolation="nearest",
            extent=(0, 24, n_groups + 0.5, 0.5),
        )
        ax.add_patch(
            plt.Rectangle(
                (p.departure / 60, 0.5),
                (p.return_deadline - p.departure) / 60,
                n_groups,
                fill=False,
                edgecolor=SHIFT,
                linewidth=1.2,
            )
        )
        ax.set_xticks([0, 4, 8.5, 12, 16, 22])
        ax.set_xticklabels(["0:00", "4:00", "8:30", "12:00", "16:00", "22:00"], fontsize=6.5)
        ax.set_yticks([1, 10, 20, 30, 40, 50, 60])
        ax.set_xlabel("Time of day")
        ax.grid(False)
        panel_label(ax, letter)
    axes[0].set_ylabel("Outage group number")
    handles = [
        Patch(facecolor=NO_POWER, edgecolor="none", label="no power"),
        Patch(facecolor=POWER, edgecolor="0.6", linewidth=0.4, label="power on"),
        Patch(facecolor="none", edgecolor=SHIFT, linewidth=1.2, label="delivery shift 08:30–22:00"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig1_schedules")


def read(experiment: str) -> list[dict]:
    path = paths.RESULTS / experiment / "runs.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired_changes(rows, baseline_rows, key):
    """Per-instance and pooled % changes of duration and F relative to the baseline.

    Per instance: 100 (x / x_baseline - 1). Pooled: ratio of totals over the
    instances, the convention of the article.
    """
    base = {key(r): r for r in baseline_rows}
    pairs = sorted(((key(r), r, base[key(r)]) for r in rows), key=lambda t: t[0])

    def change(field):
        each = [100 * (r[field] / b[field] - 1) for _, r, b in pairs]
        pooled = 100 * (sum(r[field] for _, r, _ in pairs) / sum(b[field] for _, _, b in pairs) - 1)
        return np.array(each), pooled

    return change("duration"), change("stair_floors")


def reference_lines(ax) -> None:
    ax.axhline(0, color="0.55", linewidth=0.5, zorder=0)
    ax.axvline(0, color="0.55", linewidth=0.5, zorder=0)
    ax.grid(False)


def legend_below(ax, ncol: int) -> None:
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=ncol,
        handlelength=1.2,
        columnspacing=1.0,
        handletextpad=0.4,
    )


def fig2(size: int) -> None:
    main = [r for r in read("main") if r["n"] == size and r["day"] == design.SENSITIVITY_DAY]
    weights = [r for r in read("sens") if r["factor"] == "weight"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL_WIDTH_IN, 3.0))

    def by_planner(planner):
        return [r for r in main if r["planner"] == planner]

    reference_lines(ax1)
    ax1.plot(
        0, 0, marker="o", color="black", markersize=4, linestyle="none", label="P1 (reference)"
    )
    for planner in ("P2", "P1w", "P2w"):
        (dx, mx), (dy, my) = paired_changes(
            by_planner(planner), by_planner("P1"), lambda r: r["inst"]
        )
        style = {"marker": MARKERS[planner], "color": COLORS[planner], "linestyle": "none"}
        ax1.plot(dx, dy, markersize=3.5, markerfacecolor="white", alpha=0.8, **style)
        ax1.plot(mx, my, markersize=6.5, markeredgecolor="black", label=planner, **style)
    ax1.set_xlabel("Total route duration, change vs P1, %")
    ax1.set_ylabel("Outage-induced stair floors $F$,\nchange vs P1, %")
    legend_below(ax1, 4)
    panel_label(ax1, "a")

    levels = sorted({r["value"] for r in weights})
    zero = [r for r in weights if r["value"] == 0.0]
    changes = [
        paired_changes([r for r in weights if r["value"] == w], zero, lambda r: r["inst"])
        for w in levels
    ]
    reference_lines(ax2)
    ax2.plot(
        [c[0][1] for c in changes],
        [c[1][1] for c in changes],
        color="black",
        linewidth=1.0,
        linestyle="-",
        marker="none",
        zorder=2,
    )
    # w = 0 and w = PLANNERS_WEIGHT are P2 and P2w of panel (a) and keep their markers;
    # the other weights are grey circles, lighter for smaller w.
    others = [w for w in levels if w not in (0.0, PLANNERS_WEIGHT)]
    greys = dict(zip(others, np.linspace(0.75, 0.15, len(others))))
    for w, ((dx, mx), (dy, my)) in zip(levels, changes):
        if w == 0.0:
            marker, color, label = MARKERS["P2"], COLORS["P2"], "$w$ = 0 (P2)"
        elif w == PLANNERS_WEIGHT:
            marker, color, label = MARKERS["P2w"], COLORS["P2w"], f"{w:g} (P2w)"
        else:
            marker, color, label = "o", str(round(float(greys[w]), 2)), f"{w:g}"
        ax2.plot(
            dx,
            dy,
            marker=marker,
            markersize=3.5,
            color=color,
            markerfacecolor="white",
            linestyle="none",
            zorder=2,
        )
        ax2.plot(
            mx,
            my,
            marker=marker,
            markersize=6.5,
            color=color,
            markeredgecolor="black",
            linestyle="none",
            zorder=3,
            label=label,
        )
    ax2.set_xlabel("Total route duration, change vs $w$ = 0, %")
    ax2.set_ylabel("Outage-induced stair floors $F$,\nchange vs $w$ = 0, %")
    legend_below(ax2, 5)
    panel_label(ax2, "b")
    fig.tight_layout()
    save(fig, "fig2_tradeoffs")


def main() -> None:
    plt.style.use(paths.STYLE)
    fig1()
    sizes = sorted({r["n"] for r in read("main")})
    fig2(design.SENSITIVITY_SIZE if design.SENSITIVITY_SIZE in sizes else sizes[0])
    print(f"wrote Figs. 1-2 to {paths.FIGURES}")


if __name__ == "__main__":
    main()
