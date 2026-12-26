"""Seed basis of the IGARSS 2027 paper's ladder numbers, from committed scores only (CPU, seconds).

Run from the repository root::

    uv run --frozen python paper/igarss27/seed_check.py

Protocol v1.3 fixed seed 42 for the ladder's verdicts; they do not change here. This table only shows how R1 (zero-shot)
and R2 (refitted threshold) behave with the other two frozen seeds, and R3 (fine-tuned) with every seed that has been
trained: seed 42 from ``reports/v13_r3_scores.json.gz``, others from ``reports/igarss27_r3_seed<n>.json.gz`` if present.
Intervals are paired bootstraps, chosen after the scores were known: descriptive, not tests.

``iou_threshold_post_hoc`` was added on 2026-12-24 after an independent review of the draft. R2 minimises a pixel cost,
not IoU, so R2 alone cannot say how much of the gap to the per-activation oracle one shared threshold could close.

``r3_detail`` was added on 2026-12-26 with R3's seeds 43 and 44: where R3's loss sits (folds, distance to the oracle),
for every seed and for their mean. Both seeds are reported by a rule committed before they were trained
(``reports/v1_3_deviations.md``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from floodfusion import ladder
from floodfusion.cems_scores import activation_clusters

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
OUT = Path(__file__).resolve().parent / "seed_check.json"
SEEDS = (42, 43, 44)
TAU = 1 / (1 + ladder.COST_RATIO)
N_BOOT = 20_000


def interval(lower: Mapping[str, float], upper: Mapping[str, float], group: Mapping[str, str]) -> list[float]:
    """95 % percentile interval of the mean paired change, resampling groups of activations."""
    members: dict[str, list[float]] = {}
    for name in sorted(lower):
        members.setdefault(group.get(name, name), []).append(upper[name] - lower[name])
    total = np.array([sum(v) for v in members.values()])
    count = np.array([len(v) for v in members.values()])
    pick = np.random.default_rng(0).integers(0, len(total), size=(N_BOOT, len(total)))
    means = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    return [round(float(q), 3) for q in np.quantile(means, [0.025, 0.975])]


def compare(lower: Mapping[str, float], upper: Mapping[str, float], cluster_of: Mapping[str, str]) -> dict[str, Any]:
    verdict = ladder.adopt(lower, upper)
    return {"lower": round(verdict["macro_lower"], 3), "upper": round(verdict["macro_upper"], 3),
            "gain": round(verdict["gain"], 3), "better": verdict["better"], "n": verdict["n"],
            "meets_rule": verdict["adopted"], "ci95_activations": interval(lower, upper, {}),
            "ci95_clusters": interval(lower, upper, cluster_of)}


def best_iou_threshold(units: Mapping[str, Mapping[str, np.ndarray]]) -> tuple[float, float]:
    """The one threshold shared by all these activations with the highest macro IoU, and that macro IoU."""
    from floodfusion import histograms

    taus = [ladder._edge_tau(k) for k in range(len(histograms.EDGES))]
    macro = [float(np.mean(list(ladder.rung1(units, tau=t).values()))) for t in taus]
    best = int(np.argmax(macro))
    return taus[best], macro[best]


def crossfit_iou(units: Mapping[str, Mapping[str, np.ndarray]],
                 fold_of: Mapping[str, str]) -> tuple[dict[str, float], dict[str, float]]:
    """Each activation at the macro-IoU-optimal threshold of the other folds, and those thresholds (post hoc)."""
    folds = sorted(set(fold_of.values()))
    cut = {f: best_iou_threshold({a: h for a, h in units.items() if fold_of[a] != f})[0] for f in folds}
    return {a: ladder.rung1({a: h}, tau=cut[fold_of[a]])[a] for a, h in units.items()}, cut


def r3_scores(seed: int) -> Path:
    return REPORTS / ("v13_r3_scores.json.gz" if seed == 42 else f"igarss27_r3_seed{seed}.json.gz")


def r3_ious(seed: int, v12: Mapping[str, Any],
            fold_of: Mapping[str, str]) -> tuple[dict[str, float], dict[str, dict[str, np.ndarray]]]:
    """R3's IoU per activation, each at the tau* of the fold model that held it out, and the histograms behind it."""
    scores = ladder.load_scores(r3_scores(seed))
    ladder._check_same_stacks(v12, scores)
    tau = {f: float(p["tau"]) for f, p in scores["fold_priors"].items()}
    tuned = ladder.unit_histograms(scores, model=ladder.R3_KEY, seed=f"seed{seed}")
    return {a: ladder.rung1({a: h}, tau=tau[fold_of[a]])[a] for a, h in tuned.items()}, tuned


def r3_detail(r1: Mapping[str, float], r3: Mapping[str, float], free1: Mapping[str, float],
              free3: Mapping[str, float], fold_of: Mapping[str, str]) -> dict[str, Any]:
    """Where R3's change sits: per fold, in the oracle IoU, and in the distance between tau* and that oracle."""
    change = {a: r3[a] - r1[a] for a in sorted(r1)}
    macro1, macro3 = float(np.mean(list(r1.values()))), float(np.mean(list(r3.values())))
    by_fold = {f: [c for a, c in change.items() if fold_of[a] == f] for f in sorted(set(fold_of.values()))}
    return {"change_median": round(float(np.median(list(change.values()))), 3),
            "change_by_fold": {f: round(float(np.mean(c)), 3) for f, c in by_fold.items()},
            "better_by_fold": {f: f"{sum(x > 0 for x in c)} of {len(c)}" for f, c in by_fold.items()},
            "ap": [round(free1["ap"], 3), round(free3["ap"], 3)],
            "oracle_iou": [round(free1["oracle_iou"], 3), round(free3["oracle_iou"], 3)],
            "oracle_change": round(free3["oracle_iou"] - free1["oracle_iou"], 3),
            "below_oracle": [round(free1["oracle_iou"] - macro1, 3), round(free3["oracle_iou"] - macro3, 3)]}


def mean_over(per_seed: Mapping[int, Mapping[str, float]]) -> dict[str, float]:
    return {name: float(np.mean([s[name] for s in per_seed.values()])) for name in next(iter(per_seed.values()))}


def main() -> None:
    v12 = ladder.load_scores(REPORTS / "v12_cems_rebuilt_scores.json.gz")
    fold_of = json.loads((REPORTS / "v13_ladder.json").read_text(encoding="utf-8"))["fold_of"]
    cluster_of = activation_clusters(v12["activations"])
    r1: dict[int, dict[str, float]] = {}
    r2: dict[int, dict[str, float]] = {}
    r3: dict[int, dict[str, float]] = {}
    free: dict[str, Any] = {}
    single: dict[str, Any] = {}
    fitted: dict[int, dict[str, float]] = {}
    free1: dict[int, dict[str, float]] = {}
    free3: dict[int, dict[str, float]] = {}
    for seed in SEEDS:
        units = ladder.unit_histograms(v12, seed=f"seed{seed}")
        r1[seed], (r2[seed], _) = ladder.rung1(units, tau=TAU), ladder.rung2(units, fold_of)
        free1[seed] = ladder._threshold_free(units)
        free[f"r1_seed{seed}"] = {k: round(v, 3) for k, v in free1[seed].items()}
        tau_best, macro_best = best_iou_threshold(units)
        fitted[seed], cuts = crossfit_iou(units, fold_of)
        single[f"seed{seed}"] = {"hindsight_threshold": round(tau_best, 3), "hindsight_macro_iou": round(macro_best, 3),
                                 "crossfit_thresholds": {f: round(c, 3) for f, c in cuts.items()},
                                 "crossfit_over_r1": compare(r1[seed], fitted[seed], cluster_of)}
        if r3_scores(seed).is_file():
            r3[seed], tuned = r3_ious(seed, v12, fold_of)
            free3[seed] = ladder._threshold_free(tuned)
            free[f"r3_seed{seed}"] = {k: round(v, 3) for k, v in free3[seed].items()}
    result = {
        "note": "Protocol v1.3's verdicts use seed 42 only. Other seeds and all intervals are descriptive.",
        "r2_over_r1": {**{f"seed{s}": compare(r1[s], r2[s], cluster_of) for s in SEEDS},
                       "mean_of_seeds": compare(mean_over(r1), mean_over(r2), cluster_of)},
        "r3_over_r1": {f"seed{s}": compare(r1[s], r3[s], cluster_of) for s in r3},
        "r3_detail": {f"seed{s}": r3_detail(r1[s], r3[s], free1[s], free3[s], fold_of) for s in r3},
        "iou_threshold_post_hoc": single, "threshold_free": free, "r3_seeds_available": sorted(r3)}
    single["mean_of_seeds"] = compare(mean_over(r1), mean_over(fitted), cluster_of)
    if len(r3) > 1:
        result["r3_over_r1"]["mean_of_seeds"] = compare(mean_over({s: r1[s] for s in r3}), mean_over(r3), cluster_of)
        result["r3_detail"]["mean_of_seeds"] = r3_detail(
            mean_over({s: r1[s] for s in r3}), mean_over(r3), mean_over({s: free1[s] for s in r3}), mean_over(free3),
            fold_of)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))  # noqa: T201 - the numbers the paper cites


if __name__ == "__main__":
    main()
