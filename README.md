# Why does Muon train so fast? Curvature on a small transformer

We measured how sharp the loss surface is along the training path of the Muon optimizer and compared it with Adam, SGD and two
ablated versions of Muon. The model is a small transformer on **Tiny Shakespeare**: a study of optimizers, not of language models.

Team project for Deep Learning at ETH Zurich, 2025. This is a fork of the team repository, [severinbratus/dl25-muon](https://github.com/severinbratus/dl25-muon).

![Sharpness and worst-case sharpness during training](docs/sharpness.png)

**Sharpness falls during training with Muon and rises with Adam and SGD.** Left: largest Hessian eigenvalue (log scale). Right: adaptive worst-case sharpness.

![Training and validation loss](docs/loss.png)

**Muon reaches the lowest training loss but overfits the most** on this small dataset: its validation loss is the highest at the end.

Each curve is one training run of 300 steps with one seed.

## What was compared

| Name in the plots | Meaning |
|---|---|
| Muon | The full optimizer with approximate orthogonalization (Newton-Schulz) |
| Muon w/ rescaling | Equal singular values, but the original matrix norm is kept |
| Muon w/out ortho. | Muon without the orthogonalization step |
| Adam, SGD | Standard baselines |

## My part (Tamer van Teeffelen)

Adaptive worst-case sharpness and preconditioned Hessian measurements during training: `nanoGPT/monitor.py` and `nanoGPT/hessian_custom.py`.

## Run it

```bash
git clone https://github.com/TamerVT/dl25-muon.git && cd dl25-muon
conda env create -f environment.yml && conda activate muongpt
cd nanoGPT && python data/shakespeare/prepare.py
bash run.sh                      # settings are at the top of the file
```

The plots come from `nanoGPT/notebooks/figures.ipynb` and the saved measurements in `results/`.
Based on [nanoGPT](https://github.com/karpathy/nanoGPT). MIT license.
