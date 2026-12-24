# IGARSS 2027 paper (draft)

A 4-page full paper for IGARSS 2027 (Reykjavík, 11–16 July 2027). Read on the official site on 2026-12-24:

- **Deadline:** Monday 11 January 2027, 23:59 AoE. Notifications: 12 March 2027. If accepted: final paper, one paid
  author registration and early-bird prices all close on 30 April 2027.
- **Format:** at most 4 pages with figures; references are not counted. English, two columns, A4 or US Letter, embedded
  fonts, no page numbers, PDF under 15 MB, named `clericijurado.pdf` (first author's surname).
- **AI use** must be disclosed in the acknowledgment: the system, the sections and the level of use (IEEE policy).
- **Sources:** [paper kit](https://2027.ieeeigarss.org/papers/paper_kit.php),
  [submission page](https://2027.ieeeigarss.org/papers.php),
  [dates](https://2027.ieeeigarss.org/important_dates.php).

## Rules of this draft

- **Sources.** Every number comes from a committed report or from `seed_check.json`, named in a `% src:` comment.
- **Seeds.** In the review copy, each model number carries a tag: **1s** (one training seed) or **3s** (three). R3
  exists for seed 42 only. The ladder's verdicts are protocol v1.3's, on seed 42, and do not change; other seeds and
  all intervals are descriptive.
- **Submission copy.** Change `\reviewtrue` to `\reviewfalse` in `main.tex`. The build then fails while a `\todo` is
  open.
- **Figure 1** is exploratory: the association between the model's score and Copernicus's self-agreement was looked at
  after both were known (`reports/v1_3_deviations.md`).

## Build

```bash
uv run --frozen python paper/igarss27/make_figures.py      # figures/ from reports/ (committed)
uv run --frozen python paper/igarss27/seed_check.py        # seed_check.json from reports/ (CPU, seconds)
cd paper/igarss27 && tectonic main.tex                     # main.pdf (not committed)
```

## R3 with seeds 43 and 44

`scripts/igarss27_r3_seeds.sh 43 44` repeats rung 3 with the v1.3 recipe in `runs/igarss27/` (approved by the author on
2026-12-24). It is exploratory. The rule "both seeds are reported, whatever they show" is logged in
`reports/v1_3_deviations.md`, committed before the first run. Progress: `scripts/igarss27_progress.sh`.
