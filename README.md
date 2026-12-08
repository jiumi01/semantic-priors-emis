# Semantic priors in learning-based electromagnetic inverse scattering

Code, configuration files and result files for

> L. Wang, G. Wang, C. Li, *Understanding Semantic Priors in Learning-Based
> Electromagnetic Inverse Scattering: Attribution, Adaptation, and
> Generalization*, submitted to **IEEE Open Journal of Antennas and Propagation**.

The study asks what a pretrained vision-language caption actually contributes to
a conditional generative solver for two-dimensional full-wave inverse scattering,
and answers it in three steps: an attribution of the gain to the three attributes
the caption carries, an adaptation route that fits the frozen text branch to a
handful of labels, and a generalization check across architectures, shapes and
contrast levels.

## Layout

```
code/       the pipeline, exactly as it was run
data/       dataset builders and split metadata (bulk arrays are rebuilt, not stored)
results/    every JSON and CSV the paper cites
figs/       the five paper figures as PDF
```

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
statistical controls and all figure generation are CPU-only.

## Data

Three splits are generated on the fly from a seeded procedural scatterer model;
nothing large is stored here.

| split | scenes | seed | role |
|-------|--------|------|------|
| `train_pool` | 4500 | 1001 | training pool |
| `val` | 1000 | 1002 | model selection |
| `test` | 1000 | 1003 | all reported numbers |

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

python code/figs/fig2_complex_nmse.py
python code/figs/make_fig3_slot.py
python code/figs/make_fig4_v2.py
python code/figs/make_fig5_training.py
```

`run_r6.py` is serial by default and accepts `--jobs N`; the full six-seed grid
carries the bulk of the compute. Every run lands in its own directory with
`config.json`, `checkpoint.pt`, `metrics.csv`, `test_results.json` and
`manifest.json`, instead of scattering files over `results/`.

## Where each result lives

| paper element | file |
|---------------|------|
| six-seed main table | `results/robust_R6/runs/R6_s{0..5}_{A,clip,rand,struct}/test_results.json` |
| support ladder, Fig. 3 | `results/R6po{2,4,8,16,32,64}_A_4500_*.json` |
| shuffled-caption control | `results/SHUF_B_4500_*.json` |
| adaptation arms | `results/R6{fc,fs}_{A,B}_50_*.json` |
| predicted-caption condition | `results/R6est_B_4500_*.json`, `results/caption_est*.json` |
| slot intervention, Fig. 4 | `results/R6slot_{loc,shape,count,contrast}_B_4500_*.json` |
| two- and four-stage baselines | `results/CU2_*.json`, `results/CU4_*.json` |
| contrast sweep | `results/N7_ood_contrast.json` |
| permutation null | `results/N1_perm_*.json` |
| training curves, Fig. 2 | `results/*_train_log.csv` |

Every `*_config.json` records the full argument vector of the run that produced
the neighbouring result file, so a reported number can be traced back to the
command and seed that generated it.

## Verification

Two self-checks ship with the deposit and print PASS/FAIL per item:

```
python code/eval/presubmission_audit.py   # recomputes every number printed in the manuscript
python code/eval/closure_check.py         # cross-file consistency of the reported tables
```

Both read only `results/`, so they run on a fresh clone with the result files in
place; neither needs the data arrays or the checkpoints. On the published deposit
they report 99/99 and 0 failures respectively. `presubmission_audit.py` exits
non-zero when a recomputed number departs from the manuscript value by more than
the recorded tolerance.

## Integrity

`MANIFEST-md5.txt` lists the MD5 of every file in this repository:

```
python - <<'PY'
import hashlib, pathlib
for line in open("MANIFEST-md5.txt"):
    dig, name = line.split(None, 1)
    got = hashlib.md5(pathlib.Path(name.strip()).read_bytes()).hexdigest()
    print("OK " if got == dig else "MISMATCH ", name.strip())
PY
```

## Citation

See `CITATION.cff`. An archived release with a DOI is minted through Zenodo from
the metadata in `.zenodo.json`; cite the article for the method and the release
for the exact code state.

## Licence

MIT for the code -- see `LICENSE`. The generated arrays and the figure PDFs are
released under CC BY 4.0.
