# Paper check

## Revision audit, 2026-12-26 (framing revision, on top of `2ace89d`)

**Verdict: READY for the author's last read.** This section holds where it differs from the older ones below.

- **Numbers.** `seed_check.py` was rerun: `seed_check.json` is unchanged. A script compared Tables I and II, both figures and
  every number added here with the sources: 31 checks, 31 pass. No number that stayed in the paper changed.
- **Abstract:** 195 words (counted in the PDF text). It uses 0.417 only; Methods still explains Table II's 0.418.
- **Length:** 4 pages, A4. Body, figures and Acknowledgment end on page 4, in the left column; all 16 references also end on
  page 4. The template's margins, fonts and spacing are untouched.
- **Build:** no overfull box, no undefined reference or citation; all fonts embedded; no TODO and no seed tag in the text.
- **Blind test:** asked again today, `blind/v1.2` is at `da00c49` here and on origin, 7 rows, the last of
  2026-11-23T13:11Z. The counts stand.
- **Cross-review:** Codex CLI (gpt-6-luna, high effort, read-only) read `main.tex`, with the email redacted, and a summary of
  the changes. It saw no PDF and no source report. Result: no blocking issue in any category, so there was nothing to apply or
  rebut. A later read by Claude Code reworded ambiguous sentences (contribution (ii), the ladder clause, "the
  remaining 0.02") and trimmed a few lines; Codex did not see those edits. No number was added after its review.

Numbers added:

| # | Location | Claim | Source | Source value | Verdict |
|---|---|---|---|---|---|
| 72 | Abstract, IV-A | fusion network 0.608, leave-one-event-out, ten events, three seeds | reports/v11_sen1floods11_table.md, row 9 | 0.608; seeds 42, 43, 44; 10 events | PASS |
| 73 | IV-A | 8 of 38 activations have an optical image at least half clear | reports/cems_benchmark_strata.md | optical (>= 50 % clear): K = 8 | PASS |
| 74 | IV-A | labels mark water, drawn mostly on Sentinel-2 | paper_v13.tex, data table and sec:gap | same | PASS |
| 75 | IV-A | GFM's mask (shadow, layover, dense vegetation, built-up), 20 m grid, oracle re-admits masked pixels | paper_v13.tex sec:gfm and Related work; DATA_CARD.md | same | PASS |
| 76 | Fig. 1 | tile IoU 0.761 and 0.690; seed 42; April 2023 | assets/arena-manifest.json; scripts/arena_assets.py | 0.7615, 0.6902; seed42; 2023-04-08 | PASS |
| 77 | II | GEOID-Flood's labels derive from CEMS maps | paper_v13.tex, Limitations | same | PASS |

Rows of the old table that no longer apply, because the text was cut: 40 (half as much), 53 (resumed fold), 54 (scores of the
three learning rates), 60 (80 pairs, one missing), and parts of 37 (per-seed losses in the abstract), 63 (81 groups),
65 (30 epochs) and 71 (three sweeps). Rows 49 and 59 are now Fig. 2b and Fig. 2a.

---

## Final audit, 2026-12-26 (submission copy)

**Verdict: READY for the author's last read.** No `\todo` is open and `\reviewfalse` is set. The sections below this one
are the earlier audit of the same day; where they differ, this one holds.

- **Numbers.** `seed_check.py` was rerun: `seed_check.json` is unchanged, byte for byte. A second, separate script compared
  all 16 rows of Table II, all 6 of Table I and the numbers derived from them with their sources: 31 checks, 31 pass. The
  other rows of the table below (protocol, data and ledger facts) were spot-checked in their reports, not all repeated.
- **One number changed.** Section IV-B said the post hoc IoU threshold lies "near 0.57". Its 15 cuts (5 folds, 3 seeds)
  have mean and median 0.577, so it now says "near 0.58"; the range, 0.56 to 0.60, was right. Row 34 below had passed the
  old wording by mistake. No result depends on it.
- **One claim changed.** "Reports ... are public" was not true of R3's seeds 43 and 44 or of the post hoc analysis: origin
  has neither. The paper now says they are not yet released, and that the public weights are our model's.
- **Blind test.** No sweep ran after 2026-11-23, so the counts stand. The ledger on `blind/v1.2` has 7 rows, the last of
  2026-11-23T13:11Z; the local branch and origin (asked live) are both at `da00c49`; nothing in `data/prospective` is newer.
- **Format.** 5 pages, A4: the text, both tables, both figures and the Acknowledgment end on page 4; references run from
  page 4 to page 5. The official site says "The page limit is 4 pages, excluding references" (read 2026-12-26). In the
  last TeX pass: no overfull box, no undefined reference or citation. All fonts are embedded. No tag or TODO in the text.
- **Figures.** Drawn again at 600 dpi (they were about 250 ppi at print size, now about 490); the plotted data and the
  two JSON files are unchanged. Every figure and table is cited in the text.
- **References.** 16 cited, 16 listed; 15 matched online today: 8 by DOI (Crossref, DataCite), 3 on arXiv, Kuro Siwo
  (OpenAlex), Guo 2017 (PMLR), the preprint's DOI (right title and author) and the CEMS page (it answers). **Holm 1979 is
  not checked online:** Crossref's search did not return it.
- **Cross-review by another model: done on this version.** `agy` is signed out on this laptop, so Gemini reviewed
  main.tex via `agy` on Troya's machine (low effort): no blocking issues (numbers, format, disclosure, typos, captions).
  Gemini also read the earlier draft (below).

---

# Earlier audit, 2026-12-26 (draft)

Audit of `main.tex` with R3's three seeds, by the `paper-check` skill. Branch `paper/igarss27`, on top of `2fbcc4b`.

**Verdict: READY WITH FIXES.** Every audited number matches its source. What is left is the author's: three `\todo` boxes and
the points under "Open decisions".

## Blocking for submission (not for reading)

1. Author block: email, city and affiliation wording are open (`\todo` in `main.tex`).
2. The AI-use statement needs the author's confirmation (`\todo` in the Acknowledgment). Text, verbatim: "AI use: Claude
   Code (Anthropic), an AI coding agent, wrote most of the software and the analysis code and drafted the text of every
   section, the tables and the figure scripts, under the author's direction. The author approved the study design and the
   rules and is responsible for the work."
3. The blind-test counts are those of the sweep of 2026-11-23; update them if another sweep runs first (`\todo`).
4. The paper says its reports are public. R3's seeds 43 and 44, `seed_check.json` and this draft exist only in this local
   copy, so that sentence is true of them only once they are published.

## Format

- `tectonic main.tex`: no errors, no undefined references, no overfull boxes. **4 pages, A4, references included.**
- Submission variant (`\reviewfalse`, boxes replaced by a placeholder line, built outside the repository): 4 pages, all
  fonts embedded, 188 KB. As it stands, `\reviewfalse` fails on purpose while a `\todo` is open.
- Template: IEEEtran conference, unmodified; no negative spacing, no smaller fonts.

## Seeds and statistics

- R3's seeds 42, 43 and 44 are all in Table II, with their mean. Run records checked: same splits, learning rate and code
  settings as seed 42; each starts from the unadapted model of its own seed; 10 of 10 folds finished. Seed 43's fold 4
  was interrupted and resumed once (in the paper's Methods and in `reports/v1_3_deviations.md`).
- The bootstrap intervals cover the choice of activations only, not training runs or folds. The paper says they are too
  narrow for that reason.
- "Not significant" is used for TerraMind (Holm p = 0.37). The blind test is described as having no primary result.

## Cross-review by another model

Gemini Neon (high), read-only, on the first version of the new text: every R3 number matches; nothing blocking; five wording
points, all applied. "Confirm" became "agree with"; "overstated" and "just reaches zero" are gone; the limits of the
intervals are stated; the fold range says "on average". It worked from the files and did not rerun the code.

## References

16 cited, 16 resolved. Title, year, pages and author count checked online for 12: Crossref (7), DataCite (2), arXiv (3).
Not checked online: Guo 2017, Holm 1979, the CEMS web page and the author's own preprint. **Its DOI, 10.31223/X5FZ4M, is
only in `igarss27.bib` and in the skill: the author should click it once.** Fixed here: "iCCV"/"eCCV" capitals, and the
preprint's DOI now prints.

## Numbers

Each row was read again from its source by a script. The sources are committed files, except the ledger (branch
`blind/v1.2`, read only). "Derived" rows show the arithmetic.

| # | Location | Claim | Source | Source value | Verdict |
|---|---|---|---|---|---|
| 1 | Table I | Ours: 0.417 at tau*, oracle 0.468 | reports/v12_cems_rebuilt.md K=38 | 0.417, 0.468 | PASS |
| 2 | Table I | TerraMind: 0.405 at tau*, oracle 0.446 | reports/v12_cems_rebuilt.md K=38 | 0.405, 0.446 | PASS |
| 3 | Table I | Fusion, Kuro Siwo: 0.407 at tau*, oracle 0.438 | reports/v12_cems_rebuilt.md K=38 | 0.407, 0.438 | PASS |
| 4 | Table I | Fusion, Sen1Floods11: 0.266 at tau*, oracle 0.294 | reports/v12_cems_rebuilt.md K=38 | 0.266, 0.294 | PASS |
| 5 | Table I, IV-A | physics baseline 0.373 | reports/v12_cems_rebuilt.md K=38 | 0.373 | PASS |
| 6 | Table I | GFM 0.321, oracle 0.427 (34) | reports/v12_cems_rebuilt.md K=34 | ('0.321', '0.427') | PASS |
| 7 | Table I caption | ours on GFM's 34: 0.419 | reports/v12_cems_rebuilt.md K=34 | 0.419 | PASS |
| 8 | III Metric | binned mean for R1 0.418 | reports/v12_cems_rebuilt.md binned; seed_check | 0.418, 0.418 | PASS |
| 9 | Abstract, IV-B | gap 0.05 (0.468-0.417) | derived | 0.051 | PASS |
| 10 | Abstract, II | 38 activations, 30 clusters | reports/v12_cems_rebuilt.md | K = 38, K = 30 | PASS |
| 11 | IV-A | flood labels +0.059 [0.039, 0.083], 33 of 38 | reports/cems_benchmark.md P3 | +0.059 [+0.039, +0.083], 33/38 | PASS |
| 12 | IV-A | terrain fix moved scores by about 0.01 at most | reports/v1_1_erratum.md | max +0.0103 | PASS |
| 13 | IV-A | +0.012 over TerraMind, Holm p = 0.37 | reports/v12_cems_seen_tests.md P5 | +0.012, 0.3663 | PASS |
| 14 | IV-A | +0.010 over the fusion network | reports/v12_cems_seen_tests.md P7 | +0.010 | PASS |
| 15 | Table II | R2, 42: 0.423, +0.002, 26, [+0.000, +0.005] | seed_check.json r2_over_r1 | row generated from the source | PASS |
| 16 | Table II | R2, 43: 0.441, +0.014, 31, [+0.010, +0.018] | seed_check.json r2_over_r1 | row generated from the source | PASS |
| 17 | Table II | R2, 44: 0.418, +0.011, 34, [+0.007, +0.014] | seed_check.json r2_over_r1 | row generated from the source | PASS |
| 18 | Table II | R2, mean: 0.427, +0.009, 33, [+0.006, +0.012] | seed_check.json r2_over_r1 | row generated from the source | PASS |
| 19 | Table II | Threshold for IoU, 42: 0.447, +0.027, 28, [+0.014, +0.041] | seed_check.json iou_threshold_post_hoc | row generated from the source | PASS |
| 20 | Table II | Threshold for IoU, 43: 0.456, +0.029, 28, [+0.015, +0.043] | seed_check.json iou_threshold_post_hoc | row generated from the source | PASS |
| 21 | Table II | Threshold for IoU, 44: 0.437, +0.029, 29, [+0.015, +0.044] | seed_check.json iou_threshold_post_hoc | row generated from the source | PASS |
| 22 | Table II | Threshold for IoU, mean: 0.447, +0.028, 29, [+0.016, +0.041] | seed_check.json iou_threshold_post_hoc | row generated from the source | PASS |
| 23 | Table II | R3, 42: 0.380, -0.041, 15, [-0.077, -0.008] | seed_check.json r3_over_r1 | row generated from the source | PASS |
| 24 | Table II | R3, 43: 0.405, -0.022, 18, [-0.048, +0.003] | seed_check.json r3_over_r1 | row generated from the source | PASS |
| 25 | Table II | R3, 44: 0.392, -0.016, 17, [-0.046, +0.012] | seed_check.json r3_over_r1 | row generated from the source | PASS |
| 26 | Table II | R3, mean: 0.392, -0.026, 16, [-0.055, +0.000] | seed_check.json r3_over_r1 | row generated from the source | PASS |
| 27 | Table II | R1, 42: 0.421 | seed_check.json r3_over_r1.lower | 0.421 | PASS |
| 28 | Table II | R1, 43: 0.427 | seed_check.json r3_over_r1.lower | 0.427 | PASS |
| 29 | Table II | R1, 44: 0.408 | seed_check.json r3_over_r1.lower | 0.408 | PASS |
| 30 | Table II | R1, mean: 0.418 | seed_check.json r3_over_r1.lower | 0.418 | PASS |
| 31 | Table II | seed 42 equals the committed ladder | reports/v13_ladder.md | 0.421, 0.423, 0.380; 26 and 15 of 38 | PASS |
| 32 | IV-B | R2 gains 0.002, 0.014, 0.011; mean 0.009 | seed_check.json r2_over_r1 | 0.002, 0.014, 0.011, 0.009 | PASS |
| 33 | IV-B | R2 meets the rule with 43 and 44, not 42 | seed_check.json r2_over_r1.meets_rule | [False, True, True] | PASS |
| 34 | IV-B | IoU threshold 0.56 to 0.60, near 0.57 | seed_check.json crossfit_thresholds | 0.558 to 0.596, mean 0.577 | FIXED: now "near 0.58" |
| 35 | IV-B | gains 0.027 to 0.029, mean 0.028, about half of the gap | seed_check.json; derived | 0.028/0.050 = 0.56 | PASS |
| 36 | IV-B | remaining 0.02 | derived 0.468-0.447 | 0.021 | PASS |
| 37 | Abstract | R3: 0.026 on average (0.418 to 0.392), 0.016 to 0.041 per seed | seed_check.json r3_over_r1 | -0.026, 0.418 to 0.392; -0.041, -0.022, -0.016, -0.026 | PASS |
| 38 | IV-D | R3 below R1 by 0.041, 0.022, 0.016; mean 0.026 | seed_check.json r3_over_r1 | same | PASS |
| 39 | IV-D | no seed meets the rule | seed_check.json meets_rule | [False, False, False, False] | PASS |
| 40 | IV-D | 43 and 44 lose about half as much | derived | mean(0.022, 0.016)/0.041 = 0.46 | PASS |
| 41 | IV-D | only seed 42's interval excludes zero | seed_check.json ci95_activations, ci95_clusters; upper end of the mean is +0.0003 unrounded | [[-0.077, -0.008], [-0.048, 0.003], [-0.046, 0.012], [-0.055, 0.0]] | PASS |
| 42 | IV-D | mean over clusters -0.052 to +0.001 | seed_check.json ci95_clusters | [-0.052, 0.001] | PASS |
| 43 | IV-D | oracle 0.468 to 0.459, in every seed | seed_check.json r3_detail.oracle_iou | [[0.468, 0.457], [0.473, 0.461], [0.464, 0.458], [0.468, 0.459]] | PASS |
| 44 | IV-D | AP 0.598 to 0.575, in every seed | seed_check.json r3_detail.ap | [[0.606, 0.573], [0.6, 0.577], [0.589, 0.576], [0.598, 0.575]] | PASS |
| 45 | IV-D | about a third of the mean loss is in the oracle | derived | -0.009/-0.026 = 0.35 | PASS |
| 46 | IV-D | R3 0.067 below its oracle, R1 0.050 | seed_check.json r3_detail.below_oracle | [0.05, 0.067] | PASS |
| 47 | IV-D | two folds lose 0.063 and 0.079, others 0.020 at most | seed_check.json r3_detail.change_by_fold | {'fold0': -0.063, 'fold1': -0.079, 'fold2': 0.02, 'fold3': -0.005, 'fold4': 0.006} | PASS |
| 48 | IV-D | the same two folds lose in every seed | seed_check.json r3_detail.change_by_fold | [[-0.096, -0.105], [-0.046, -0.05], [-0.046, -0.083]] | PASS |
| 49 | Fig. 2 | 38 activations, 0.418 to 0.392, better 16 | figures/ladder_r3_seeds.json | 38, 0.418, 0.392, 16 | PASS |
| 50 | VI | R3 helped in none of three seeds | seed_check.json r3_over_r1 | [-0.041, -0.022, -0.016, -0.026] | PASS |
| 51 | VI | R3's loss more than doubled between seeds | derived | 0.041/0.016 = 2.6 | PASS |
| 52 | VI | R2's verdict flips with 43 or 44 | seed_check.json meets_rule | [False, True, True] | PASS |
| 53 | III | one of ten new folds resumed | runs/igarss27/r3_seed43/resumes.jsonl | 1 (seed 44: no file) | PASS |
| 54 | III | lr 1e-5; three rates within 0.001 | reports/v13_tuning.json | 0.4240, 0.4230, 0.4239 | PASS |
| 55 | IV-C | 79 pairs, 34 activations, 0.520, median 0.498 | reports/reference_ceiling.md | All pairs / 34 / 79 / 0.520 / 0.498 | PASS |
| 56 | IV-C | radar pairs 0.515 | reports/reference_ceiling.md | radar–radar / 32 / 75 / 0.515 | PASS |
| 57 | IV-C | sensitivity 0.509 | reports/reference_ceiling.md | 33 / 76 / 0.509 | PASS |
| 58 | IV-C | all 6-24 h, none shares a source | reports/reference_ceiling.md | 6–24 h / 34 / 79 | PASS |
| 59 | IV-C, Fig. 1 | 27 activations, 0.536, 0.433, below in 20, rho 0.51 | figures/ceiling_scatter_igarss.json | 27, 0.536, 0.433, 20, 0.509 | PASS |
| 60 | III | 80 pairs, one not downloadable | reports/v1_3_deviations.md | 80 pairs in 34 activations; one returns 404 | PASS |
| 61 | III | 34 groups; 14 optical or mixed pairs | reports/v1_3_deviations.md | 34 groups; 13 optical, 1 mixed | PASS |
| 62 | III | seeds 43 and 44: rule committed before training | reports/v1_3_deviations.md 2026-12-24; git 40d1166 (22:21) before the first run (22:24) | logged | PASS |
| 63 | II | 7,006 chips, 138 floods, 81 groups | MODEL_CARD.md; reports/v1_2_deviations.md | same | PASS |
| 64 | III | 18.2 million parameters, 256 x 256 chips | MODEL_CARD.md | 18.2 M; 256 x 256 | PASS |
| 65 | III | at most 30 epochs, early stopping | configs/overlays/kurosiwo.yaml | epochs: 30, patience 8 | PASS |
| 66 | III | tau* = 0.25 = 1/(1+3) | reports/protocol_v1_3.md (r = 3) | 1/(1+3) = 0.25 | PASS |
| 67 | III | rule: at least 0.005 and more than half | reports/v13_ladder.md | +0.005, more than half | PASS |
| 68 | II | five pairs overlap Kuro Siwo | configs/datasets/cems_models_v12.yaml | 5 | PASS |
| 69 | II | EMSR656-898, 24 h, 100 km and 60 days | reports/protocol_v1_1.md 2.3 | same | PASS |
| 70 | V | from EMSR899; 20 activations in 15 clusters or 31 Dec 2027 | reports/protocol_v1_2.md 2.2 | same | PASS |
| 71 | V | three sweeps, last 23 Nov 2026; one optical area scored, no primary | blind/v1.2 reports/prospective/ledger.jsonl (read, not written) | 2026-10-14, 11-11, 11-23; EMSR933_AOI04 scored, stratum optical | PASS |
