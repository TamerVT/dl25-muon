# Why does the Muon optimizer train so fast?

Muon is a recent optimizer that trains neural networks faster than the usual choices. We looked for the reason in the shape of the loss surface:
we measured how sharp it is along the whole training run, for Muon, Adam, SGD and two cut-down versions of Muon.

![Sharpness during training for five optimizers](docs/sharpness.png)

**What we found:** the surface gets flatter while Muon trains and sharper while Adam or SGD train. Left: largest Hessian eigenvalue, log scale. Right: worst-case sharpness.

![Training and validation loss](docs/loss.png)

**The catch:** Muon reaches the lowest training loss but also overfits the most on this small dataset. Its validation loss ends highest.

The model is a small transformer trained on Tiny Shakespeare. Each curve is one run of 300 steps with one seed, so this is a small study of optimizers, not of language models.

| Name in the plots | Meaning |
|---|---|
| Muon | the full optimizer |
| Muon w/ rescaling | makes the update directions equally strong, but keeps the original size of the update |
| Muon w/out ortho. | Muon without its key step, orthogonalization |
| Adam, SGD | standard optimizers for comparison |

## Run it

```bash
git clone https://github.com/TamerVT/dl25-muon.git && cd dl25-muon
conda env create -f environment.yml && conda activate muongpt
cd nanoGPT && python data/shakespeare/prepare.py
bash run.sh                      # settings are at the top of the file
```

The plots come from [`nanoGPT/notebooks/figures.ipynb`](nanoGPT/notebooks/figures.ipynb) and the saved measurements in [`results/`](results). What we added to nanoGPT is listed in [`nanoGPT/README.md`](nanoGPT/README.md).

## Team

Deep Learning project at ETH Zurich, autumn 2025, a fork of the team repository [severinbratus/dl25-muon](https://github.com/severinbratus/dl25-muon). MIT license.

Tamer van Teeffelen's part: the worst-case sharpness and preconditioned Hessian measurements during training (`monitor.py`, `hessian_custom.py`).
