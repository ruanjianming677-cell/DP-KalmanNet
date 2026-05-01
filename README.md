# DP-KalmanNet

DP-KalmanNet is a PyTorch project for trajectory/state estimation experiments that combine Kalman filtering ideas with neural-network-based dynamics prediction. The repository contains model code, dataset loaders, Kalman filter baselines, NCLT/JM data preprocessing scripts, and plotting utilities for comparing trajectories and RMSE.

## Project Structure

```text
.
├── F_KalmanNet_Predict.py      # DP-KalmanNet inference/evaluation script
├── DP-KalmanNet-JM.py          # JM dataset experiment script
├── KF.py                       # Linear Kalman filter baseline evaluation
├── DataSet.py                  # PyTorch Dataset definitions
├── Filters/                    # Kalman filter implementations
├── (NCLT) load_data.py          # Convert NCLT .mat data to .pt tensors
├── Data/                       # Local datasets, ignored by git
├── Model_Saved/                # Local trained weights, ignored by git
├── Figure/                     # Generated figures, ignored by git
├── result/                     # Generated experiment outputs, ignored by git
└── (NCLT) data_preprocessing/   # NCLT preprocessing scripts/raw files, ignored by git
```

## Environment

Python 3.9+ is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version if GPU acceleration is needed. The main scripts automatically choose CUDA when available, but several experiment blocks currently call `.to('cuda')` directly, so a CUDA environment is recommended for reproducing the existing runs without code changes.

## Data and Weights

Large files are intentionally excluded from git:

- NCLT raw/preprocessed files: `(NCLT) data_preprocessing/`, `Data/NCLT/`
- JM/CVCT arrays and tensors: `Data/JM/`, `Data/*.npy`, `Data/*.pt`
- trained checkpoints: `Model_Saved/*.pth`
- generated CSV/PNG results

Before running the scripts, place the required local data and checkpoints back into the expected paths. For example, `F_KalmanNet_Predict.py` expects:

```text
Data/NCLT/test/obs.pt
Data/NCLT/test/state.pt
Model_Saved/F_KalmanNet_best_0613.pth
```

To regenerate NCLT tensors from preprocessed `.mat` files, run:

```bash
python "(NCLT) load_data.py"
```

## Common Commands

Run DP-KalmanNet prediction:

```bash
python F_KalmanNet_Predict.py
```

Run the linear Kalman filter baseline:

```bash
python KF.py
```

Generate comparison plots:

```bash
python plotxy.py
```

## Upload Notes

This project is prepared for GitHub with a conservative `.gitignore` so that large datasets, model weights, cached Python files, and generated experiment outputs are not committed accidentally. If you want to publish a small sample dataset or pretrained checkpoint, add it deliberately and document its source/license.

## Current Caveats

- Some source comments and plot labels appear mojibake/garbled because of historical encoding issues. The Python files still pass syntax compilation, but comments should be cleaned manually if public readability is important.
- The scripts are research/experiment style and contain hard-coded paths, sequence lengths, and checkpoint names.
- No license has been selected yet. Add a `LICENSE` file before publishing if you want others to reuse the code under explicit terms.
