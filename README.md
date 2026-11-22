# Remaining Surgery Duration Benchmark (RSDBench)

RSDBench is an open-source library for **remaining surgery duration (RSD)** research. It provides a neat, config-driven codebase to evaluate classical and deep methods, or to develop your own model, under **shared protocols**, **faithful reproductions**, and **unified online evaluation**.

The design follows three pillars (data · model · evaluation). New datasets and methods can be added without changing the overall workflow.

<p align="center">
  <img src="pic/framework.png" alt="RSDBench overall framework" width="100%"/>
</p>
<p align="center">
  <em>Overall framework of RSDBench: unified data conditions, faithful method reproduction, and unified online evaluation.</em>
</p>

:triangular_flag_on_post: **News** (2026.11) Public release of RSDBench benchmark for RSD methods.

## Leaderboard

Evaluation results from the survey (**Table 5** / **Fig. 15**): mean ± SD across five runs. Ranked among Classes I, III and IV (Classes II / II+III are oracle-workflow baselines and not ranked).

<p align="center">
  <img src="pic/table5_leaderboard.png" alt="Table 5: RSDBench leaderboard" width="100%"/>
</p>

<p align="center">
  <img src="pic/figure15_mae.png" alt="Figure 15: Full-procedure MAE in RSDBench" width="100%"/>
</p>

A machine-readable copy is also kept in [`results/leaderboard.md`](./results/leaderboard.md) (refresh with `python -u scripts/collect_results.py` after local runs).

**Compared models of this leaderboard.** ☑ = code included in this repo. Links point to the **original papers**.

**Baselines**
- [x] **NaiveMean / NaiveMedian** — time-only constant predictors
- [x] **ConditionalMedian / BayesianAverage / BayesianConditional** — time-only / surgeon-conditioned references used in the survey
- [x] **PhaseInferred** — oracle phase-duration stack (true phases)
- [x] **SequenceMatch** — sequence matching baseline
- [x] **KostopoulosRF** — Kostopoulos et al., *Biomed. Eng. / Biomed. Tech.*, 2025 [[paper]](https://doi.org/10.1515/bmt-2024-0431)
- [x] **PadoyHMM** — Padoy et al., *Med. Image Anal.*, 2012 [[paper]](https://www.sciencedirect.com/science/article/pii/S1361841510001131)

**Deep methods**
- [x] **TimeLSTM** — Aksamentov et al., MICCAI 2017 [[paper]](https://doi.org/10.1007/978-3-319-66185-8_66)
- [x] **RSDNet** — Twinanda et al., *IEEE TMI*, 2019 [[paper]](https://doi.org/10.1109/TMI.2018.2878055)
- [x] **CataNet** — Marafioti et al., MICCAI 2021 [[paper]](https://link.springer.com/chapter/10.1007/978-3-030-87202-1_41)
- [x] **BDNet** — Wu et al., MICCAI 2022 / *Comput. Med. Imaging Graph.*, 2023 [[MICCAI]](https://doi.org/10.1007/978-3-031-16449-1_40)
- [x] **PitRSDNet** — Wijekoon et al., *Healthc. Technol. Lett.*, 2024 [[paper]](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/htl2.12099)
- [x] **TransLocal** — Loukas et al., *Int. J. Med. Robot.*, 2024 [[paper]](https://doi.org/10.1002/rcs.2632)
- [x] **VTDNet** — Bodenstedt et al., *IJCARS*, 2019 [[paper]](https://link.springer.com/article/10.1007/s11548-019-01966-6)
- [x] **SWAG** — Boels et al., *IJCARS*, 2025 [[paper]](https://doi.org/10.1007/s11548-025-03452-8)
- [x] **Rivoir2019** — Rivoir et al., OR 2.0 / MLCN 2019 [[paper]](https://doi.org/10.1007/978-3-030-32695-1_4)
- [x] **Rivoir2020** — Rivoir et al., MICCAI 2020 [[paper]](https://doi.org/10.1007/978-3-030-59716-0_72) 
- [x] **SUPRGAN** — Ban et al., *IEEE RA-L*, 2022 [[paper]](https://ieeexplore.ieee.org/abstract/document/9729515/)

Many video-based methods follow a typical two-stage training pattern (frame encoder → temporal head):

<p align="center">
  <img src="pic/video_twostage.png" alt="Typical two-stage video RSD pipeline" width="90%"/>
</p>

## Getting Started

### Prepare Data

Set a data root (default: `<repo_parent>/DATASET`) and place each dataset in its own subdirectory. Current releases ship with example protocols; **additional datasets can be registered** under `data_provider/` + `configs/protocol/` + `configs/data/`.

```bash
export RSDBENCH_DATA_ROOT=/path/to/DATASET   # optional
export RSDBENCH_CACHE_ROOT=/path/to/cache    # optional; default <repo>/.cache
```

```text
$RSDBENCH_DATA_ROOT/
├── <dataset_a>/     # videos + annotations (layout defined per dataset)
├── <dataset_b>/
└── ...
```

See [`configs/data/default.yaml`](./configs/data/default.yaml) and the corresponding protocol YAML for each supported dataset.

### Installation

1. Clone this repository.

```bash
git clone https://github.com/kanxueli/RSDBench.git
cd RSDBench
```

2. Create the conda environment (CUDA PyTorch required for deep models).

```bash
bash scripts/setup_env.sh
conda activate rsdbench
```

Or manually:

```bash
conda create -n rsdbench python=3.10 -y
conda activate rsdbench
# install a CUDA build of torch that matches your driver, then:
pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

> **CUDA notice.** Deep methods refuse CPU by default. Install a GPU build of PyTorch that matches your local CUDA.

### Quick Test

Baselines (example protocol; replace with any registered dataset/protocol):

```bash
conda activate rsdbench
python run.py --model ConditionalMedian \
  --protocol configs/protocol/<dataset>_main.yaml \
  --override split.n_repeats=1 split.seed_start=42
```

### Train and Evaluate

Unified entry:

```bash
python run.py --model <NAME> \
  --protocol configs/protocol/<dataset>_main.yaml \
  [--model_cfg configs/experiment/<dataset>_<NAME>.yaml] \
  --exp_name <dataset>_<NAME> \
  --override split.n_repeats=1 split.seed_start=42
```

Use a dataset overlay YAML when a method needs dataset-specific settings (e.g. number of phases, max length). After local runs, refresh the board with `python -u scripts/collect_results.py`.

### Develop Your Own Model / Dataset

**New model**
1. Add `./models/YourModel.py` (follow an existing file such as `models/PitRSDNet.py`).
2. Register the name in `models/__init__.py` and wire `run.py` / `exp/` if you need a custom loop.
3. Add `configs/model/YourModel.yaml` and, if needed, `configs/experiment/<dataset>_YourModel.yaml`.
4. Train / evaluate through `run.py`.

**New dataset**
1. Implement a dataset class under `data_provider/datasets/` and register it in the factory.
2. Add `configs/protocol/<dataset>_main.yaml` (splits, seeds, eval windows).
3. Extend `configs/data/default.yaml` with roots / file layout.
4. Optionally extend leaderboard columns via `scripts/collect_results.py`.

## Project Structure

```text
RSDBench/
├── README.md
├── pic/                   # framework figures
├── requirements.txt / environment.yml
├── run.py                 # unified entry
├── configs/
│   ├── protocol/          # per-dataset evaluation protocols
│   ├── data/              # portable data & cache roots
│   ├── model/             # default hyperparameters per method
│   ├── experiment/        # dataset-specific overlays
│   └── train/             # shared train defaults
├── data_provider/         # datasets, factory, frozen splits
├── models/                # one method = one file
├── exp/                   # train / val / test loops
├── layers/                # shared building blocks
├── preprocessing/         # frame & feature preparation
├── scripts/               # env setup, metrics / leaderboard helpers
├── utils/                 # config, metrics, splits, IO
└── results/leaderboard.md # living benchmark table
```

## Citation

If you find this repository or the benchmark useful, please cite the survey (this codebase accompanies the paper), and cite the original papers of the methods you compare.

```bibtex
@article{Li2025AnatomySurgicalTime,
  title   = {The Anatomy of Surgical Time: A Survey and Benchmark of Remaining Surgery Duration Prediction with Deep Learning},
  author  = {Li, Kanxue and Jing, Yongcheng and Yu, Baosheng and Zhan, Yibing and Chen, Xi and Liang, Siyuan and Du, Bo and Tao, Dacheng},
  journal = {},
  year    = {2026}
}
```

## Contact

If you have any questions or suggestions, feel free to open an issue or contact the maintainers via GitHub.
