# The paper

Two formats, one source of truth:

| file | format | built by |
|---|---|---|
| `final_signtalk.docx` | **the paper** — IEEE two-column Word, hand-edited | edited by hand; do not regenerate |
| `signtalk_generated.docx` | machine-generated Word draft | `python src/build_docx.py` |
| `signtalk.tex` | IEEEtran LaTeX | hand-written; compile as below |

Both read their numbers from the same committed JSON reports, so they cannot
quietly disagree with the evaluation or with each other.

**Figures are matplotlib/seaborn plots of measured data only.** There are no
drawn schematics: a figure here is evidence, and a box-and-arrow diagram
asserts a design rather than showing a result.

## The Word version

```bash
python src/build_docx.py      # -> paper/signtalk_generated.docx
```

`final_signtalk.docx` is the submission copy and is **hand-edited**. The
generator deliberately writes to a different filename so it can never
overwrite it.

US Letter, 0.62 in side margins, single-column title block over a two-column
body, Times New Roman. Open it in Word, Pages or Google Docs. The figures are
embedded, so it is self-contained.

Note it was generated, not typeset by Word — check the column breaks and figure
placement before submitting, and move any figure that lands awkwardly.

## The LaTeX version

**There is no LaTeX toolchain on this machine.** The source is written and
checked but has never been compiled here, so treat the first build as the real
syntax check.

Easiest route, no install:

1. Go to overleaf.com, New Project → Upload Project.
2. Upload `signtalk.tex`, `../papers/references.bib`, and `../figures/*.png`.
3. Flatten the paths — Overleaf has no `..`. Either put everything in one
   folder and change `\graphicspath{{../figures/}}` to `\graphicspath{{./}}`
   and `\bibliography{../papers/references}` to `\bibliography{references}`,
   or recreate the `figures/` and `papers/` folders inside the project.
4. Set the compiler to pdfLaTeX. IEEEtran ships with Overleaf.

Locally, if you'd rather install one:

```bash
brew install --cask mactex-no-gui     # ~4 GB, full TeX Live
# or
brew install tectonic                  # ~50 MB, fetches packages on demand
```

Then:

```bash
cd paper
pdflatex signtalk && bibtex signtalk && pdflatex signtalk && pdflatex signtalk
# or simply: tectonic signtalk.tex
```

## What the paper depends on

| needs | produced by |
|---|---|
| `../figures/fig0_pipeline.png` … `fig4_confusions.png` | `python src/make_figures.py` |
| `../papers/references.bib` | committed, 19 entries checked against the PDFs |
| every reported number | `models/asl50/*.json`, `models/leakage_report.json` |

No number is typed into the figures — `make_figures.py` reads the JSON reports,
so a figure cannot drift from the evaluation behind it. The paper's numbers
were checked against those same reports before committing.

## Regenerating the evidence

```bash
python src/eval_daily.py         # trimmed-clip metrics  -> report.json
python src/eval_serving.py       # deployed path         -> serving.json
python src/eval_openset.py       # cross-corpus open set -> openset.json
python src/eval_reliability.py   # calibration           -> reliability.json
bash  scripts/eval_leakage.sh    # split inflation       -> leakage_report.json
bash  scripts/bench_latency.sh --npz data/asl50_clips.npz \
                               --ckpt models/asl50/sign_gru.pt
python src/dump_predictions.py   # per-clip table        -> predictions.csv
python src/report_figures.py     # the six seaborn views
python src/make_figures.py       # the paper figures
```

`bench_latency.sh` defaults to the WLASL corpus, which does not match the
deployed checkpoint — pass the flags above or its accuracy columns are
meaningless.

## Status

`index.html` is an earlier long-form web version of the same results. It is
kept because it is published, but `signtalk.tex` is the paper.
