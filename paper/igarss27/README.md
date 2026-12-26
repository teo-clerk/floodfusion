# IGARSS 2027 paper (submission copy)

Revised on 2026-12-26 (framing, new Fig. 1): no open TODO, `\reviewfalse`, not submitted yet. State and open items: `FINAL-REPORT.md`.

A 4-page full paper for IGARSS 2027 (Reykjavík, 11–16 July 2027). Read on the official site on 2026-12-24:

- **Deadline:** Monday 11 January 2027, 23:59 AoE. Notifications: 12 March 2027. If accepted: final paper, one paid
  author registration and early-bird prices all close on 30 April 2027.
- **Format:** at most 4 pages with figures; references are not counted (read again on 2026-12-26). The PDF has 4,
  references included. English, two columns, A4 or US Letter, embedded
  fonts, no page numbers, PDF under 15 MB, named `clericijurado.pdf` (first author's surname).
- **AI use** must be disclosed in the acknowledgment: the system, the sections and the level of use (IEEE policy).
- **Sources:** [paper kit](https://2027.ieeeigarss.org/papers/paper_kit.php),
  [submission page](https://2027.ieeeigarss.org/papers.php),
  [dates](https://2027.ieeeigarss.org/important_dates.php).

## Rules of this paper

- **Sources.** Every number comes from a committed report or from `seed_check.json`, named in a `% src:` comment.
- **Seeds.** In the review copy (`\reviewtrue`), each model number carries a tag: **1s** (one training seed) or **3s** (three). R3
  has seeds 42, 43 and 44 since 2026-12-26. The ladder's verdicts are protocol v1.3's, on seed 42, and do not change;
  other seeds and all intervals are descriptive.
- **Submission copy.** `main.tex` is set to `\reviewfalse`: no tags, and the build fails while a `\todo` is open. Set
  `\reviewtrue` to see the tags again.
- **What is public.** The paper says that R3's scores for seeds 43 and 44 and the post hoc threshold analysis are not yet
  released. Once they are pushed, shorten that sentence (end of the Conclusion).
- **Figure 1** is exploratory: the association between the model's score and Copernicus's self-agreement was looked at
  after both were known (`reports/v1_3_deviations.md`).
- **Shared figures.** `ceiling_scatter.png` and `ladder_r3.png` (seed 42) belong to the preprint and stay as it printed
  them. This paper prints `scatter_pair_igarss.png`, which joins the data of `ceiling_scatter_igarss` and
  `ladder_r3_seeds`, and `emsr657_*.png`, copies of the preprint's Fig. 4 panels in `paper/figures/`.

## Build

```bash
uv run --frozen python paper/igarss27/make_figures.py      # figures/ from reports/ (committed)
uv run --frozen python paper/igarss27/seed_check.py        # seed_check.json from reports/ (CPU, seconds)
cd paper/igarss27 && tectonic main.tex                     # main.pdf (not committed)
```

## R3 with seeds 43 and 44

`scripts/igarss27_r3_seeds.sh 43 44` repeats rung 3 with the v1.3 recipe in `runs/igarss27/` (approved by the author on
2026-12-24). It is exploratory. The rule "both seeds are reported, whatever they show" is logged in
`reports/v1_3_deviations.md`, committed before the first run. Both finished on 2026-12-26; their scores are
`reports/igarss27_r3_seed43.json.gz` and `reports/igarss27_r3_seed44.json.gz`, copied unchanged from the runs.

| Seed | R1 | R3 | Gain | Better | 95 % interval |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.421 | 0.380 | -0.041 | 15 of 38 | [-0.077, -0.008] |
| 43 | 0.427 | 0.405 | -0.022 | 18 of 38 | [-0.048, +0.003] |
| 44 | 0.408 | 0.392 | -0.016 | 17 of 38 | [-0.046, +0.012] |
| mean | 0.418 | 0.392 | -0.026 | 16 of 38 | [-0.055, +0.000] |

The audit of every number is in `PAPER-CHECK.md`.
