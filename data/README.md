# Data

Nothing large is committed. The arrays below are rebuilt by the scripts in
`code/data/`; the sizes are recorded so a rebuild can be compared with the
published one at a glance.

## Scene model

| parameter | value |
|-----------|-------|
| grid | 64 x 64 cells |
| domain | 2.0 m square, lambda = 1.0 m, k0 = 2*pi |
| transmitters | 16, circle of radius 2.0 m |
| receivers | 32, circle of radius 2.0 m, phase offset 0.0982 rad |
| contrast | piecewise-constant complex, 1 to 4 targets per scene |
| splits | `train_pool` 4500 (seed 1001), `val` 1000 (seed 1002), `test` 1000 (seed 1003) |

`meta_<split>.json` repeats the acquisition parameters and lists every sample
with its targets, attributes and caption, so the captions do not have to be
regenerated to be read.

## Generated arrays

| file | size |
|------|------|
| `train_pool.npz` | 248.8 MB |
| `val.npz` | 27.7 MB |
| `test.npz` | 55.3 MB |
| `ood_test.npz` | 23.8 MB |
| `bp_train_pool.npz` / `bp_val.npz` / `bp_test.npz` | 140.6 / 15.6 / 31.3 MB |
| `semlayout_{split}.npy` | 70.3 / 7.8 / 15.6 MB |
| `emb_clip32_{split}.npy` | 8.8 / 1.0 / 2.0 MB |
| `emb_{rand,struct}_{split}.npy` | 0.5 / 0.1 / 0.1 MB |
| `emb_clip32shuf_{split}.npy` | 8.8 / 1.0 / 2.0 MB |
| `emb_est_{split}.npy` | 8.8 / 1.0 / 2.0 MB |

The `.bak` copies in the working tree are not part of the deposit.

## Rebuild order

```
python code/data/gen_dataset.py --split all
python code/data/encode_text.py
python code/data/make_ctrl_emb.py
python code/data/gen_shuffled_emb.py
python code/data/gen_ood.py
python code/data/bp.py --help
```

`gen_dataset.py` runs the MoM forward solve on the GPU and takes a few minutes per
thousand scenes on the 3080 Ti. `encode_text.py` needs the CLIP ViT-B/32 weights;
`bp.py` produces the back-projection arrays used as the classical baseline.
