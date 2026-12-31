# Semantic conditioning in electromagnetic inverse scattering

Code, configuration files and result files for

> L. Wang, H. Guo, G. Wang, C. Li, *Semantic Conditioning in Electromagnetic
> Inverse Scattering: Attribution, Deployment Limitations, and Generalization
> Boundaries*, submitted to **IEEE Open Journal of Antennas and Propagation**.
> H. Guo is the corresponding author (guohaifeng868@163.com).

The study asks what a pretrained vision-language caption actually contributes to
a conditional generative solver for two-dimensional full-wave inverse scattering,
and answers it in three steps: an attribution of the gain to the structured
content of the four attributes the caption carries, an adaptation route that
fits the conditioner to a handful of labels, and a generalization check across
architectures, shapes and contrast levels.

## Layout

```
code/       the pipeline, exactly as it was run
data/       dataset builders and split metadata (bulk arrays are rebuilt, not stored)
results/    every JSON and CSV the paper cites
```

The figure PDFs are not archived here. `figs/` is kept out of the repository by
`.gitignore`, so the manuscripts and their figures stay with the manuscripts
rather than with this deposit. Five of the six main-text figures and the
supplementary label-efficiency figure are drawn from `results/` by the scripts
in `code/figs/` and by `code/eval/fig_recon.py`, which are listed under
*Reproducing the paper*. Fig. 1 is a block diagram drawn by hand, whose editable
source stays with the manuscript, so it is the one figure that is not
regenerated from the results. Two of the drawing scripts need an input beyond
`results/`: `fig_recon.py` reads the `pred.npz` archives attached to the
release, and `make_fig4_v2.py` reads the test split, which
`code/data/gen_dataset.py` rebuilds.

Directory names match the working tree on purpose. Every module resolves its
paths relative to its own file, so the scripts run unmodified from wherever the
repository is cloned: `code/` sits next to `data/` and `results/`, and a run
writes into `results/`.

## Environment

```
python -m pip install -r requirements.txt
```

The published runs used Python 3.11, PyTorch 2.13 (CUDA 12.6) and NumPy/SciPy on
an NVIDIA RTX 3080 Ti with 12 GB. Training needs the GPU; evaluation, the
statistical controls and all figure generation are CPU-only. The SSIM probe and
`eval/full_reaudit.py` import `skimage.metrics.structural_similarity`, so
`scikit-image` is listed in `requirements.txt` and must be installed for those
two scripts; without it `full_reaudit.py` exits with `ModuleNotFoundError` at
import time. The Fresnel zero-shot probe (`eval/fresnel_zero_shot.py`) reads the
`.exp` files of the Institut Fresnel 2D dataset through `fresnel_io.py`; set the
`FRESNEL_CODE` environment variable to the directory containing that module and
the data (its default is a local absolute path from the generating machine and
must be overridden on a clean clone). Fresnel data are not redistributed here;
the probe's configuration, ground-truth builder and per-case archives are.

## Data

Three splits are generated on the fly from a seeded procedural scatterer model;
nothing large is stored here.

| split | scenes | seed | role |
|-------|--------|------|------|
| `train_pool` | 4500 | 1001 | training pool (4450 pretraining + 50 adaptation) |
| `val` | 500 | 1002 | model selection |
| `test` | 1000 | 1003 | all reported numbers |

The validation split contains 500 scenes; the 1000-scene split is the test set.
The counts and seeds above match `data/meta_{train_pool,val,test}.json`.

Each scene is a 64 x 64 complex contrast on a 2 m domain at lambda = 1 m
(k0 = 2*pi), probed by 16 transmitters and 32 receivers on a circle of radius
2 m, with the receiver phase offset recorded in `data/meta_*.json`. Contrast
values, shape families and the caption vocabulary are fixed by the generator, so
a rebuild is deterministic for a given seed.

```
python code/data/gen_dataset.py --split all     # data/*.npz and data/meta_*.json
python code/data/encode_text.py                 # data/emb_clip32_*.npy (CLIP ViT-B/32)
python code/data/gen_shuffled_emb.py            # shuffled-caption control
python code/data/make_ctrl_emb.py               # random and structural controls
python code/data/gen_ood.py                     # out-of-distribution contrast split
python code/data/bp.py                          # back-projection arrays (classical baseline)
```

`encode_text.py` reads `openai/clip-vit-base-patch32` from the Hugging Face cache
and downloads it when the cache is empty. Set `HF_HUB_OFFLINE=1` to force a cache
hit. `data/README.md` records the size of every generated array, so a rebuild can
be checked without re-downloading anything.

Trained weights for the twenty-four primary runs are attached to the release
rather than committed: `checkpoints_primary.zip` in
[release v1.0.0](https://github.com/jiumi01/semantic-priors-emis/releases/tag/v1.0.0)
holds `results/robust_R6/runs/<run>/checkpoint.pt` for the six seeds and four
conditioning arms.

## Reproducing the paper

Run in this order; each step reads only what the previous one wrote.

```
python code/data/gen_dataset.py --split all
python code/data/encode_text.py
python code/data/gen_shuffled_emb.py
python code/data/make_ctrl_emb.py

python code/robust/run_r6.py            # six seeds x four arms (GPU, the bulk of the compute)
python code/robust/run_r6_adapt.py      # frozen-body and full adaptation from the seed-0 arms
python code/train/train_caption.py      # predicted-caption condition
python code/robust/run_r6_down.py       # support ladder
python code/train/train_cu_vae.py       # two- and four-stage baselines

python code/eval/summarise_runs.py      # aggregates the run directories
python code/robust/summarize_r6.py
python code/eval/perm_control.py        # permutation null
python code/eval/replication_analysis.py
python code/eval/ood_breakdown.py
python code/eval/shape_swap.py
python code/eval/sign_probe.py              # Poynting-flux sign of Im(chi)
python code/eval/mie_check.py               # closed-form cylinder vs MoM
python code/eval/deployment_bootstrap.py     # predictor-clustered deployment bound
python code/eval/final_audit.py              # final cross-document audit

python code/eval/fig_recon.py             # Fig. 2, needs pred.npz of the seed-0 runs
python code/figs/make_fig5_training.py    # Fig. 3, training curves
python code/figs/make_fig3_slot.py        # Fig. 4, slot ablation
python code/figs/make_fig6_fidelity.py    # Fig. 5, shape-fidelity sweep
python code/figs/make_fig4_v2.py          # Fig. 6, support ladder, needs data/test.npz
python code/figs/make_curves.py           # supplementary label-efficiency figure
python code/figs/fig2_complex_nmse.py     # auxiliary check of the Fig. 2 panel labels
```

`run_r6.py` is serial by default and accepts `--jobs N`; the full six-seed grid
carries the bulk of the compute. Every run lands in its own directory with
`config.json`, `checkpoint.pt`, `metrics.csv`, `test_results.json` and
`manifest.json`, instead of scattering files over `results/`.

## Where each result lives

| paper element | file |
|---------------|------|
| six-seed main table | `results/robust_R6/runs/R6_s{0..5}_{A,clip,rand,struct}/test_results.json` |
| support ladder, Fig. 6 | `results/R6po{2,4,8,16,32,64}_A_4500_*.json` |
| shuffled-caption control | `results/SHUF_B_4500_*.json` |
| adaptation arms | `results/R6{fc,fs}_{A,B}_50_*.json` |
| predicted-caption condition | `results/R6est_B_4500_*.json`, `results/caption_est*.json` |
| slot intervention, Fig. 4 | `results/R6slot_{loc,shape,count,contrast}_B_4500_*.json` |
| two- and four-stage baselines | `results/CU2_*.json`, `results/CU4_*.json` |
| seed-level audit table | `results/audit/seed_level.csv` (72 rows: CVAE 6 seeds, CU4/CU2 8 each) |
| forward-model sign check | `results/sign_probe.json`, `code/eval/sign_probe.py`, `code/eval/mie_check.py`, `results/mie_check.json` |
| passive-sign replication | `results/signreplication/SIGNP_s{0,1,2}_{A,B}_4500_*.json` (data and weights regenerated with `--chi-sign +1`) |
| deployment bound | `code/eval/deployment_bootstrap.py` (three-predictor clustered bootstrap) |
| equal-volume C919 control | `results/c919/C919_{A,B}_919_*.json` |
| cross-fitted deployment arm | `results/R6oof_B_4500_*.json`, `results/R6oofS1_*.json`, `results/R6oofS2_*.json` |
| contrast sweep | `results/N7_ood_contrast.json` |
| permutation null | `results/N1_perm_*.json` |
| shape-fidelity sweep, Fig. 5 | `results/caption_fidelity*.json`, `results/caption_fidelity_curve.csv` |
| shape-repair retraining, Table VII | `results/R6rep100_B_4500_*.json`, `results/repair_r6_summary.json` |
| reference solver cost | `results/classical_cost.json` |
| Holm adjustment of the five primary contrasts | `results/holm_adjusted_results.csv` (written by `code/eval/audit_batch2.py`) |
| training curves, Fig. 3 | `results/*_train_log.csv` |

Every `*_config.json` records the full argument vector of the run that produced
the neighbouring result file, so a reported number can be traced back to the
command and seed that generated it. Where a configuration predates the
recording of `emb_tag` and `pca_fit_tag`, the `command` field of the
neighbouring `manifest.json` is the authority for the condition and the
embedding.

## Cross-fitted deployment arm

The deployment arm of the paper trains the generator on captions that the
predictor produced for scenes it had already seen. `code/train/caption_oof.py`
removes that asymmetry: it splits the 4450 pretraining scenes into one fixed set
of five folds, trains a predictor on four folds and writes the captions of the
fifth, so every training caption comes from a model that never saw its scene.
The validation and test captions, and the projection basis, stay at the values
the in-sample arm used.

```
python code/train/caption_oof.py --seed 0        # writes data/emb_oof_*.npy
python code/train/train_run.py --cond B --n 4500 --steps 4000 --exclude_n 50 \
       --emb_tag oof --pca_fit_tag est --tag R6oof --seed 0
python code/eval/review3_oof.py                  # five paired differences and the intervals
```

`review3_oof.py` reads the archived result files and prints the four arms, the
paired and the Welch intervals, and the retention of the oracle gain. The five
deployment runs (`R6oof`, `R6oofS1`, `R6oofS2`) and the six in-sample runs they
are compared against are stored, so the table can be rebuilt without retraining
the backbone; the per-scene predictions are regenerated by the scripts from the
archived configurations.

## Shape-fidelity repair

The deployment arm of the paper returns no gain because the captions it receives
are wrong; the repair intervention separates that explanation from an inert
conditioning pathway.  On the three checkpoints trained with ground-truth text
(seeds 0-2), the shape slot of a predicted caption is replaced by the true shape
for a uniformly drawn fraction `q` of the 797 test scenes whose predicted count
matches the true count and whose shapes are wrong, leaving count, contrast band
and location as predicted:

```
python code/eval/caption_fidelity.py            # q sweep, per-scene NMSE records
python code/eval/caption_fidelity_analysis.py   # Table S-XVIII, recovery and break-even q
```

The retraining arm writes repaired captions for the full pool and trains six
generators on them (`code/train/export_repair_emb.py`, then
`code/robust/run_repair_r6.py` and `run_repair_r6_more.py`, which run seeds 0-2
and 3-5 respectively):

```
python code/train/export_repair_emb.py --tag rep100
python code/robust/run_repair_r6.py             # seeds 0-2, tag R6rep100
python code/robust/run_repair_r6_more.py        # seeds 3-5
```

`results/repair_r6_summary.json` holds the six paired `(rep, con, txt)` records;
`code/eval/full_reaudit.py` recomputes the mean, the paired interval and the
Holm-adjusted p of the row from that file together with the other four primary
contrasts.  `code/eval/classical_cost.py` times the regularised Born reference
of Sec. IV-B on the same scenes and device (`results/classical_cost.json`).

## Verification

Two self-checks ship with the deposit and print PASS/FAIL per item:

```
python code/eval/presubmission_audit.py   # recomputes every number printed in the manuscript
python code/eval/closure_check.py         # cross-file consistency of the reported tables
```

Both read only `results/`, so they run on a fresh clone with the result files in
place; neither needs the data arrays or the checkpoints. On the published deposit
they report 100/100 and 0 failures respectively. `presubmission_audit.py` exits
non-zero when a recomputed number departs from the manuscript value by more than
the recorded tolerance.

Two further probes check the algebraic statements in Sec. II of the manuscript.
They import `mom.mom2d` and use a small grid, so they need only NumPy and SciPy:

```
python code/eval/adjoint_probe.py   # <Gr x, y> = <x, Gr^H y>; max rel error 2.2e-15
python code/eval/sign_probe.py      # Im(chi) < 0 is the loss term for the implemented kernel
```

`adjoint_probe.py` checks the complex adjoint identity used by the back-projection
in Sec. II-D; reciprocity alone does not establish it. `sign_probe.py` records
which sign of the imaginary contrast attenuates the field under the kernel the
solver actually uses (`-j/4 H0^(1)`, scaled by `k0^2 h^2`). Both print JSON and
are deterministic.

The numbers in the manuscript are not hand-copied. `eval/full_reaudit.py` recomputes them from the archived JSON and CSV records and asserts each printed value against the typeset source, and `eval/final_audit.py` repeats that for the claims whose wording could drift; both fail rather than warn when a value departs from its record. The tokens are frozen in `results/word_budget_baseline.json`, so a number that disappears from the text is also caught.

Two gates tie the manuscript to this code rather than checking the code alone.
`eq_code_check.py` walks the twelve equations in order of appearance and tests
each against the implementation that produced the reported numbers: the contrast
definition, the Lippmann–Schwinger equation, the free-space kernel, the MoM
system, the measurement equation and its 30 dB noise level, the back-projection
of Sec. II-D, the complex and real-part NMSEs, the PCA rank, the adapter weight
counts and the loss. Every item is paired with a mutated convention (flipped
sign, wrong kernel, wrong normalisation) that the item must reject, so a check
that cannot fail is itself reported as a failure. It imports only `mom.mom2d`,
so it runs on a fresh clone:

```
python code/eval/eq_code_check.py   # Eqs. (1)-(12) against the code; 12/12
```

`si_xref_check.py` verifies the 28 pointers that the supplementary document
types by hand into the main text, because a separate PDF cannot use `\ref`. It
reconstructs the main-text numbering from the `.tex` sources under the LaTeX
rule that only `\section` advances the numeral while `\subsection` letters
accumulate across files. The sources are not part of this deposit, so in a fresh
clone the gate prints `SKIPPED` and exits 2 instead of reporting a pass it did
not earn; point it at a manuscript tree instead:

```
SPEMIS_PAPER=/path/to/LongPaper python code/eval/si_xref_check.py   # 28 pointers, 0 failures
```

`word_budget.py` fixes the denominator of a prose cut and protects the numbers a
cut is most likely to take with it. It counts prose under one protocol (floats,
equations and captions excluded) and collects every numeric literal in the main
text and the supplementary as a multiset. `--check` fails if any token loses an
occurrence, so a rewritten number cannot pass as a deletion of a duplicate. The
only route that may remove an occurrence is `--write --reason "..."`, which
appends what it removed, and why, to `results/word_budget_drops.json`. The two
jobs are separated on purpose: a guard that accepts "the count fell" cannot tell
a duplicate from an edit.

```
python code/eval/word_budget.py --check    # strict; SKIPPED+2 without sources
```

`full_reaudit.py` keeps this gate in Layer 4l, and Layer 0 asserts something the
other layers cannot: that no two top-level functions share a name. Two functions
named `layer4_budget` once existed in that file, and the later one silently
replaced the earlier, so the budget-extension layer had stopped running while the
summary still read `TOTAL FAILURES: 0`. A duplicate-name check with an AST parse,
plus a planted duplicate as its falsification probe, is what makes the rest of
the output mean anything.

Two further scripts support the structural metric and the reconstruction figure:

```
python code/eval/ssim_probe.py   # per-run SSIM, recomputed from the predictions
python code/eval/fig_recon.py    # Fig. 2, three scenes under four conditions
```

`ssim_probe.py` recomputes SSIM from the archived predictions when they are
present, and otherwise reads `results/ssim_per_scene.npz`, which stores the
per-scene SSIM of every run (29 runs x 1000 scenes, 100 kB), so the means and the
paired tests of Sec. V-A can be re-derived without the 65 MB prediction archives.
`fig_recon.py` needs `pred.npz` for the three seed-0 runs, which are attached to
the release rather than to the repository.

Figures are drawn from the same run records as the tables they accompany, and
never from a separate experiment: `code/figs/make_curves.py` reads the fifty-label
reference runs (`R6fc`) and the sweep runs (`R6swA`, `R6swB`) that produce the
label table, and `code/figs/make_fig4_v2.py` reads the masked-backbone runs
(`R6po*`). Re-running either script reproduces the published curve from
`results/` alone, and the audit that ships with the manuscript compares the
plotted values against the table cells digit by digit.

## Integrity

`MANIFEST-md5.txt` lists the MD5 of every tracked file in this repository except
itself (a file cannot record its own MD5). Text files are stored and checked out
with LF line endings through `.gitattributes`, so the checksums match on Windows,
Linux and macOS:

```
python - <<'PY'
import hashlib, pathlib
bad = n = 0
for line in open("MANIFEST-md5.txt"):
    dig, name = line.split(None, 1)
    name = name.strip().lstrip("*")          # md5sum writes "*" before binary paths
    n += 1
    if hashlib.md5(pathlib.Path(name).read_bytes()).hexdigest() != dig:
        bad += 1
        print("MISMATCH", name)
print(f"{n} files, {bad} mismatched")
raise SystemExit(1 if bad else 0)
PY
```

The leading `*` is the md5sum binary marker and is stripped before the path is
opened. The script exits non-zero on any mismatch, so it can be used as a gate
rather than as a printout.

## Citation

See `CITATION.cff`. An archived release with a DOI is minted through Zenodo from
the metadata in `.zenodo.json`; cite the article for the method and the release
for the exact code state.

## Licence

MIT for the code -- see `LICENSE`. The generated arrays and the archived result records are
released under CC BY 4.0. The figure PDFs are not part of this deposit: the
data figures are regenerated locally by the scripts listed under *Reproducing
the paper*, and Fig. 1 is a hand-drawn diagram whose editable source is kept
with the manuscript.
