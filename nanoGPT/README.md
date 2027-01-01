# Training code

The model and training loop are from [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy. We added:

| File | What it does |
|---|---|
| `muon_optim/` | the Muon optimizer and the two ablated versions |
| `monitor.py` | worst-case sharpness and preconditioned Hessian measurements during training |
| `hessian_custom.py` | Hessian eigenvalues and trace |
| `train.py` | choice of optimizer, and the measurements above while training |
| `manifests/`, `runarr.sh`, `scripts/` | settings of every run and the scripts that submit them to a Slurm cluster |
| `notebooks/figures.ipynb` | the figures |
