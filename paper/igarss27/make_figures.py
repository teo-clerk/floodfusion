"""Figures of the IGARSS 2027 paper, drawn from committed reports only; every plotted number is printed and saved.

Run from the repository root::

    uv run --frozen python paper/igarss27/make_figures.py

Figure 1 (exploratory, chosen after both inputs were known): for each seen activation in both reports, the v1.2 model's
IoU at tau* against the agreement of two Copernicus EMS delineations of the same area at most 24 h apart.

Figure 2: the ladder's per-activation scores, R1 (zero-shot) against R3 (fine-tuned on Copernicus labels), from
reports/v13_ladder.json; the count above the diagonal is checked against the report's own verdict. Its JSON also holds
the per-activation change's median and extremes and the per-fold means, which the long paper (paper_v13.tex) cites.
That figure stays as the preprint printed it, with seed 42. The IGARSS paper shows ``ladder_r3_seeds`` instead: the same
plot with the mean of the training seeds 42, 43 and 44 and each activation's range over them.

``scatter_pair_igarss`` is the figure the IGARSS paper prints since 2026-12-26: both IGARSS scatterplots side by side,
drawn at their printed size (one column) so that the text is not scaled down. Same data, same summaries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
OUT = Path(__file__).resolve().parent / "figures"
DPI = 300                   # the preprint's figures, kept as it printed them
DPI_IGARSS = 600            # this paper's: over 300 ppi once cropped and scaled to the column
COLUMN_IN = 3.45            # IEEE two-column width
PAIR_NOTE_PT = 6.5          # the counts printed inside scatter_pair_igarss's panels
BLUE, GREY = "#0072B2", "0.45"


def _style() -> None:
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5,
                         "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def ceiling_pairs(reports: Path = REPORTS) -> dict[str, tuple[float, float]]:
    """``{activation: (Copernicus self-agreement, v1.2 IoU at tau*)}`` over the activations in both reports."""
    table = json.loads((reports / "v12_cems_rebuilt.json").read_text(encoding="utf-8"))["tables"][0]
    if table["unit"] != "activation" or table["gfm_common"]:
        raise ValueError("the first table of v12_cems_rebuilt.json is no longer the per-activation, all-units table")
    model = {k: v["iou_tau"] for k, v in table["models"]["ours"]["per_unit"].items()}
    ceiling = json.loads((reports / "reference_ceiling.json").read_text(encoding="utf-8"))["summary"]["all"]
    pairs = {k: (float(ceiling["per_activation"][k]), float(model[k]))
             for k in sorted(set(model) & set(ceiling["per_activation"]))
             if ceiling["per_activation"][k] is not None and model[k] is not None}
    return {k: v for k, v in pairs.items() if np.isfinite(v).all()}


def ceiling_stats(pairs: dict[str, tuple[float, float]]) -> dict[str, Any]:
    x, y = np.array(list(pairs.values())).T
    rho, p = stats.spearmanr(x, y)
    return {"n": len(pairs), "spearman_rho": round(float(rho), 3), "p_value": round(float(p), 4),
            "model_below_ceiling": int((y < x).sum()), "macro_ceiling": round(float(x.mean()), 3),
            "macro_model": round(float(y.mean()), 3), "activations": sorted(pairs)}


def fig_ceiling(out: Path, stem: str = "ceiling_scatter", model: str = "v1.2 IoU",
                dpi: int = DPI) -> dict[str, Any]:
    """Figure 1. The IGARSS paper never says "v1.2", so it takes its own copy with another y label."""
    pairs = ceiling_pairs()
    summary = ceiling_stats(pairs)
    x, y = np.array(list(pairs.values())).T
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.5))
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls="--", zorder=1)   # equal agreement (in the caption)
    ax.scatter(x, y, s=14, color=BLUE, edgecolor="white", linewidth=0.4, zorder=2)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="IoU between two Copernicus EMS maps, $\\leq$ 24 h apart",
           ylabel=f"{model} at $\\tau^*$ against Copernicus EMS")
    ax.text(0.03, 0.97, f"{summary['n']} activations\nSpearman $\\rho$ = {summary['spearman_rho']:.2f}\n"
            f"model below: {summary['model_below_ceiling']} of {summary['n']}", ha="left", va="top", fontsize=6.5)
    ax.set_aspect("equal")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def ladder_pairs(reports: Path = REPORTS) -> tuple[dict[str, tuple[float, float]], dict[str, Any], dict[str, str]]:
    """``{activation: (R1 IoU, R3 IoU)}`` from the committed ladder report, its R3 verdict, and each activation's fold."""
    ladder = json.loads((reports / "v13_ladder.json").read_text(encoding="utf-8"))
    verdict = ladder["verdicts"]["r3_over_base"]
    if verdict["base"] != "r1":
        raise ValueError("R3 is no longer judged against R1 in v13_ladder.json; the figure would mislabel its axis")
    pairs = {k: (float(ladder["r1"][k]), float(ladder["r3"][k])) for k in sorted(ladder["r1"])}
    if len(pairs) != verdict["n"]:
        raise ValueError(f"{len(pairs)} activations in r1, but the verdict counts {verdict['n']}")
    return pairs, verdict, {k: ladder["fold_of"][k] for k in pairs}


def _fold_summary(pairs: dict[str, tuple[float, float]], fold_of: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Per fold (descriptive, for the long paper): its activations' macro R1 and R3, and how many R3 improves."""
    folds: dict[str, dict[str, Any]] = {}
    for fold in sorted(set(fold_of.values())):
        r1, r3 = np.array([pairs[k] for k in pairs if fold_of[k] == fold]).T
        folds[fold] = {"n": len(r1), "macro_r1": round(float(r1.mean()), 3), "macro_r3": round(float(r3.mean()), 3),
                       "r3_better": int((r3 > r1).sum())}
    return folds


def ladder_stats(pairs: dict[str, tuple[float, float]], verdict: dict[str, Any],
                 fold_of: dict[str, str]) -> dict[str, Any]:
    x, y = np.array(list(pairs.values())).T
    better = int((y > x).sum())
    if better != verdict["better"]:   # the plot must show the report's own count
        raise ValueError(f"{better} activations above the diagonal, but the report says {verdict['better']}")
    change = {k: r3 - r1 for k, (r1, r3) in pairs.items()}
    best, worst = max(change, key=change.__getitem__), min(change, key=change.__getitem__)
    return {"n": len(pairs), "r3_better": better, "macro_r1": round(float(x.mean()), 3),
            "macro_r3": round(float(y.mean()), 3), "gain": round(float(y.mean() - x.mean()), 3),
            "adopted": bool(verdict["adopted"]),
            "change_median": round(float(np.median(list(change.values()))), 3),
            "change_max": {"activation": best, "change": round(change[best], 3)},
            "change_min": {"activation": worst, "change": round(change[worst], 3)},
            "folds": _fold_summary(pairs, fold_of), "activations": sorted(pairs)}


def fig_ladder(out: Path) -> dict[str, Any]:
    pairs, verdict, fold_of = ladder_pairs()
    summary = ladder_stats(pairs, verdict, fold_of)
    x, y = np.array(list(pairs.values())).T
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.5))
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls="--", zorder=1)   # no change (in the caption)
    ax.scatter(x, y, s=14, color=BLUE, edgecolor="white", linewidth=0.4, zorder=2)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="R1, zero-shot: IoU at $\\tau^*$ against Copernicus EMS",
           ylabel="R3, fine-tuned on CEMS labels")
    ax.text(0.03, 0.97, f"{summary['n']} activations\nmacro {summary['macro_r1']:.3f} $\\to$ {summary['macro_r3']:.3f}\n"
            f"R3 better: {summary['r3_better']} of {summary['n']}", ha="left", va="top", fontsize=6.5)
    ax.set_aspect("equal")
    fig.savefig(out / "ladder_r3.pdf", bbox_inches="tight")
    fig.savefig(out / "ladder_r3.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    (out / "ladder_r3.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def ladder_seed_pairs(reports: Path = REPORTS) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """``{activation: IoU per training seed}`` for R1 and for R3; seed 42 must reproduce the committed ladder report."""
    import seed_check

    from floodfusion import ladder

    report = json.loads((reports / "v13_ladder.json").read_text(encoding="utf-8"))
    v12 = ladder.load_scores(reports / "v12_cems_rebuilt_scores.json.gz")
    r1 = {s: ladder.rung1(ladder.unit_histograms(v12, seed=f"seed{s}"), tau=seed_check.TAU) for s in seed_check.SEEDS}
    r3 = {s: seed_check.r3_ious(s, v12, report["fold_of"])[0] for s in seed_check.SEEDS}
    for rung, scores in (("r1", r1[42]), ("r3", r3[42])):
        if any(abs(scores[a] - v) > 1e-9 for a, v in report[rung].items()):
            raise ValueError(f"seed 42 of {rung} no longer matches v13_ladder.json")
    return ({a: np.array([r1[s][a] for s in seed_check.SEEDS]) for a in sorted(r1[42])},
            {a: np.array([r3[s][a] for s in seed_check.SEEDS]) for a in sorted(r1[42])})


def fig_ladder_seeds(out: Path) -> dict[str, Any]:
    r1, r3 = ladder_seed_pairs()
    x, y = np.array(list(r1.values())), np.array(list(r3.values()))     # activations x seeds
    change = y - x
    summary = {"n": len(r1), "seeds": x.shape[1], "macro_r1": round(float(x.mean()), 3),
               "macro_r3": round(float(y.mean()), 3), "r3_better_on_mean": int((change.mean(axis=1) > 0).sum()),
               "r3_worse_in_every_seed": int((change < 0).all(axis=1).sum()),
               "r3_better_in_every_seed": int((change > 0).all(axis=1).sum()), "activations": list(r1)}
    mx, my = x.mean(axis=1), y.mean(axis=1)
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.5))
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.7, ls="--", zorder=1)   # no change (in the caption)
    ax.errorbar(mx, my, xerr=[mx - x.min(axis=1), x.max(axis=1) - mx], yerr=[my - y.min(axis=1), y.max(axis=1) - my],
                fmt="none", ecolor="0.7", elinewidth=0.5, zorder=1.5)
    ax.scatter(mx, my, s=14, color=BLUE, edgecolor="white", linewidth=0.4, zorder=2)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="R1, unadapted: IoU at $\\tau^*$ against Copernicus EMS",
           ylabel="R3, fine-tuned on CEMS labels")
    ax.text(0.03, 0.97, f"{summary['n']} activations, mean of {summary['seeds']} seeds\n"
            f"macro {summary['macro_r1']:.3f} $\\to$ {summary['macro_r3']:.3f}\n"
            f"R3 better: {summary['r3_better_on_mean']} of {summary['n']}", ha="left", va="top", fontsize=6.5)
    ax.set_aspect("equal")
    fig.savefig(out / "ladder_r3_seeds.png", dpi=DPI_IGARSS, bbox_inches="tight")
    plt.close(fig)
    (out / "ladder_r3_seeds.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def _pair_panel(ax: plt.Axes, x: np.ndarray, y: np.ndarray, labels: tuple[str, str], note: str) -> None:
    """One square panel of ``scatter_pair_igarss``: the diagonal, the points, and its counts in the corner."""
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls="--", zorder=1)
    ax.scatter(x, y, s=9, color=BLUE, edgecolor="white", linewidth=0.3, zorder=2)
    ticks = [0, 0.5, 1]
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=labels[0], ylabel=labels[1], xticks=ticks, yticks=ticks)
    ax.text(0.03, 0.98, note, ha="left", va="top", fontsize=PAIR_NOTE_PT, linespacing=1.1)
    ax.set_aspect("equal")


def fig_scatter_pair(out: Path) -> None:
    """(a) the model against the reference's self-agreement; (b) R3 against R1, mean and range of the three seeds."""
    ceiling = ceiling_pairs()
    stats_a = ceiling_stats(ceiling)
    r1, r3 = ladder_seed_pairs()
    x, y = np.array(list(r1.values())), np.array(list(r3.values()))     # activations x seeds
    mx, my = x.mean(axis=1), y.mean(axis=1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN_IN, 1.68), layout="constrained")
    _pair_panel(left, *np.array(list(ceiling.values())).T,
                ("(a) IoU between two CEMS maps", "Our model's IoU at $\\tau^*$"),
                f"$n$ = {stats_a['n']}, $\\rho$ = {stats_a['spearman_rho']:.2f}\n"
                f"model below: {stats_a['model_below_ceiling']}")
    right.errorbar(mx, my, xerr=[mx - x.min(axis=1), x.max(axis=1) - mx], yerr=[my - y.min(axis=1), y.max(axis=1) - my],
                   fmt="none", ecolor="0.7", elinewidth=0.5, zorder=1.5)
    _pair_panel(right, mx, my, ("(b) R1, unadapted: IoU at $\\tau^*$", "R3, fine-tuned: IoU at $\\tau^*$"),
                f"$n$ = {len(r1)}, 3 seeds\nR3 better: {int((my > mx).sum())} of {len(r1)}")
    fig.savefig(out / "scatter_pair_igarss.png", dpi=DPI_IGARSS)
    plt.close(fig)


def main() -> None:
    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    for summary in (fig_ceiling(OUT), fig_ceiling(OUT, "ceiling_scatter_igarss", "Our model's IoU", DPI_IGARSS),
                    fig_ladder(OUT), fig_ladder_seeds(OUT)):
        print(json.dumps({k: v for k, v in summary.items() if k != "activations"}))  # noqa: T201 - the numbers plotted
    fig_scatter_pair(OUT)


if __name__ == "__main__":
    main()
