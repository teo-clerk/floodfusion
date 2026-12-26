# Final report: IGARSS 2027 paper

## Revision of 2026-12-26: framing, Fig. 1 and length

**The paper is ready for the author's last read.** Not submitted, not pushed. The report of the earlier version follows this
section; where they differ, this one holds.

- **Title:** How Close Is Sentinel-1 Flood Mapping to Its Copernicus Reference?
- **PDF:** `paper/igarss27/clericijurado.pdf` (same file as `main.pdf`; PDFs are not committed).
- **Length:** 4 pages. Body, figures and Acknowledgment end on page 4, and so do the references (none on page 5).

### Before you submit

1. **Read the whole text once.** The Acknowledgment says that you reviewed and approved it, and this revision reworded most
   sections.
2. **Unreleased data.** The paper still says that R3's scores for seeds 43 and 44 and the post hoc analysis are not yet
   released. If you publish them first, end that sentence at the URL.
3. **Blind-test sweep.** If you run one before submitting, update the last sentence of Section V.

Deadline: Monday 11 January 2027, 23:59 AoE.

### What changed

| Fix | Change |
| --- | --- |
| 1. Abstract | Rewritten, 195 words. Opens with 0.608 against 0.266 |
| 2. Introduction | Says what the preprint already has and what is new. "Recalibration" is gone where it meant R2 |
| 3. Figures | New Fig. 1 (radar, CEMS, prediction, GFM). The two scatterplots are now Fig. 2a and 2b, redrawn at print size |
| 4. GFM | New paragraph in IV-A: its mask, scored as dry, works against it; its oracle, 0.427, re-admits those pixels; 20 m grid |
| 5. Cuts | Shorter title and Acknowledgment. Out: the resumed fold, the missing download, the learning-rate scores, the sweep count, the epoch limit |

### Where I departed from the brief

- **R2's seed-dependent verdict is not claimed as new.** The preprint already gives R2's gains for seeds 43 and 44 and says
  that the verdict depends on the seed. The paper says so. What is new is R3 with all three seeds, the per-seed intervals and
  the threshold fitted for IoU.
- **One more caveat on 0.608 against 0.266.** Besides water against flood labels, only 8 of the 38 activations have a mostly
  clear optical image, and this network uses optical input. The paper says both.
- **One added sentence in Data:** GEOID-Flood's labels are themselves derived from CEMS maps of earlier floods. It matters when
  our model is compared with GFM.

### Abstract, verbatim (195 words)

> A SAR–optical fusion network that scores 0.608 IoU in leave-one-event-out cross-validation on Sen1Floods11 scores
> only 0.266 against the flood maps of the Copernicus Emergency Management Service (CEMS). We ask what limits this
> agreement, on 38 CEMS activations of 2023–26 drawn on non-Sentinel radar satellites, with models not trained on
> them. Training data matter most: trained on radar-drawn flood labels instead, the same network scores 0.407. Our
> best model scores 0.417, an adapted TerraMind 0.405, and Copernicus's Global Flood Monitoring product 0.321 on the
> 34 activations it covers. The reference is itself uncertain: consecutive CEMS delineations of the same area, 6–24 h
> apart, agree at 0.520 over 34 activations, to our knowledge the first measurement of this agreement. The threshold
> also matters: ours follows from a cost ratio, while each flood's best threshold in hindsight would give 0.468.
> Refitting that cost on other floods recovers little of the gap; fitting for IoU, post hoc, recovers about half.
> Fine-tuning on CEMS labels helped in none of three training seeds (mean change −0.026, interval including zero).
> These results are exploratory, on a benchmark seen during development; the frozen models face a preregistered,
> sealed blind test on new floods.

### Figure 1: source and caption

The panels are unmodified copies of the preprint's Fig. 4 (`paper/figures/emsr657_*.png`). The caption says that it is one tile,
that the prediction is an earlier model (fusion network, seed 42) and not our best one, and that 0.761 and 0.690 are tile
scores, not Table I's. It does not say "v1.1", a name this paper never uses.

### AI-use statement, verbatim

> AI use: Claude Code (Anthropic), an AI coding agent, wrote most of the software and analysis code and drafted the
> study protocols, the text of every section, the tables and the figure scripts, under the author's direction. Gemini
> (Google) checked earlier drafts, and its wording suggestions were applied; Codex (OpenAI) checked the revised
> draft. The author wrote the original specification, set the research questions, directed the work, reviewed and
> approved the protocols, results and text, and takes full responsibility for the content.

### Verification

| Check | Result |
| --- | --- |
| Build | `tectonic main.tex`: no overfull box, no undefined reference or citation |
| Numbers | 31 of 31 checks pass; `seed_check.json` unchanged after a rerun |
| Figures | the older figure files are byte-identical after `make_figures.py`; rendered pages looked at; Fig. 1 at 284 ppi, Fig. 2's text at 6.5 to 7.5 pt |
| Fonts and text | all fonts embedded; no TODO, no seed tag |
| Cross-review | Codex (gpt-6-luna), read-only: no blocking issue. It saw the LaTeX source, not the PDF or the reports |

### Remaining risks

- After Codex's review a few sentences were reworded for clarity and length. No number was added, but only Claude Code has
  checked them.
- Page 4 has about two free lines. A longer Section V or Acknowledgment may push references to page 5, which the rules allow.
- Holm 1979 has still not been matched online.

---

## Earlier version, 2026-12-26 (`2ace89d`)

**The paper is ready for the author's last read.** `main.tex` builds as the submission copy with no open TODO. Nothing was
pushed, uploaded or submitted. The Gemini cross-review of this version ran on Troya's machine (agy there is signed in; on this laptop it is not) and found no blocking issues.

- PDF: `paper/igarss27/main.pdf`, and the same file as `clericijurado.pdf`, the name the site asks for (PDFs are not
  committed).
- Length: 5 pages, A4. Text, tables, figures and Acknowledgment end on page 4; the last references are on page 5. The
  official site, read today: "The page limit is 4 pages, excluding references."

## Decide before submitting

1. **Unreleased data.** The paper said all its reports are public, but R3's scores for seeds 43 and 44 and
   `seed_check.json` are only in this local copy. It now says they "are not yet released there". If you publish them
   first, end that sentence at the URL (Conclusion; a comment marks the place).
2. **AI statement.** It differs from your brief in three ways, explained below. Please read it once.
3. **Blind-test sweep.** The reminder (GitHub issue #10) has been open since 30 November, and EMSR936 was still settling
   on 23 November. If you run a sweep before submitting, update the counts in Section V.
4. **Cross-review.** Done on Troya's machine via `agy` (Gemini, low effort, main.tex only): no blocking issues; numbers, IEEE format/author block, AI disclosure, typos and caption references all passed.

Deadline: Monday 11 January 2027, 23:59 AoE.

## What changed in the paper

| Place | Change |
| --- | --- |
| Author block | BSc programme in AI & Data Science, H-FARM College (degree awarded by the University of Chichester), Venice, Italy, email |
| Section IV-B | **Number corrected:** the post hoc threshold lies "near 0.58", not "near 0.57". Source: the 15 cuts in `seed_check.json`, mean 0.577. The range and every result are unchanged |
| Section V | TODO removed; the counts stand |
| Conclusion | Availability sentence corrected (point 1); it also says that the public weights are our model's only |
| Acknowledgment | AI statement completed; TODO removed |
| Figures 1 and 2 | Same data, drawn at 600 dpi instead of 300 (about 490 ppi in print, was about 250) |
| Build | `\reviewfalse`; PDF title, author and keywords |

`make_figures.py` has the new resolution for this paper's two figures only. `README.md` and `PAPER-CHECK.md` are updated.

## Blind test: no sweep after 23 November 2026

- The ledger on `blind/v1.2` has 7 rows; the last two are from 2026-11-23T13:11Z.
- The local branch and origin, asked today, are both at `da00c49` (2026-11-23).
- In `data/prospective` nothing is newer than 23 November (names and dates only; no record or sealed score was opened).
- One area is scored (EMSR933 AOI04, optical stratum) and none in the primary stratum, as the paper says.

## AI-use statement, verbatim

> AI use: Claude Code (Anthropic), an AI coding agent, wrote most of the software and the analysis code and drafted the study protocols, the text of every section, the tables and the figure scripts, under the author's direction. Gemini (Google) checked an earlier draft, and its wording suggestions were applied. The author wrote the project's original specification, set the research questions, directed the work, reviewed and approved the study protocols, the results and the text, and takes full responsibility for the content.

Differences from the brief:

- **"Drafted the text of every section"**, not "helped draft": it is the stronger wording the draft already had, it is what
  the preprint says, and IEEE asks for the sections.
- **Your design work is stated exactly**, not as "designed": you wrote the original specification and set the questions;
  the later study protocols were drafted by Claude Code and approved by you. The preprint, cited in this paper, says so.
- **Gemini is named**, because five of its wording suggestions are in the text.

It also states that you reviewed the results and the text, so read the whole paper before submitting.

## Verification

| Check | Result |
| --- | --- |
| Build | `cd paper/igarss27 && tectonic main.tex`: exit 0; last pass has no overfull box and no undefined reference or citation |
| Numbers | `seed_check.json` identical after a rerun; 31 of 31 checks of Tables I and II and the numbers derived from them pass |
| Fonts | all embedded and subset (`pdffonts`) |
| Text | no TODO, no 1s/3s tag; author block and Acknowledgment present |
| Layout | the pages were rendered and looked at |
| References | 16 cited, 16 listed; 15 matched online. Holm 1979 was not found by Crossref's search |
| Cross-review | Gemini via `agy` on Troya's machine (laptop agy signed out): no blocking issues |

## Remaining risks

- The protocol and data facts (for example chip counts and dates) were spot-checked today, not all repeated; the earlier
  audit in `PAPER-CHECK.md` covers each one.
- `RESUMEN-CIERRE.md` describes the earlier draft; its list of pending items is out of date.
