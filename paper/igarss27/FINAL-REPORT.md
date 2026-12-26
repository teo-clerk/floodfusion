# Final report: IGARSS 2027 paper, 2026-12-26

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
