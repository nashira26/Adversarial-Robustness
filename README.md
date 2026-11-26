# Adversarial Robustness in Federated Learning with DP-SGD

Human activity recognition (HAR) models on phones and wearables are often trained with federated learning, so raw sensor data never leaves the device. Federated models are still vulnerable to adversarial inputs, and adding differential-privacy noise during training may make them more vulnerable. This project measures that effect on the UCI-HAR dataset and tests whether federated adversarial training helps.

For how each part works (FedAvg, DP-SGD, ε vs σ, PGD, adversarial training) and the project's limitations, see [DESIGN.md](DESIGN.md).

## What the notebook does

1. Splits UCI-HAR (7,352 training samples, 561 features, 6 activities) across 10 simulated clients.
2. Trains a 1D CNN with **FedAvg** for 10 rounds, 2 local epochs per round.
3. Optionally adds **DP-SGD** with Opacus: per-example gradient clipping (norm 2.5) and Gaussian noise with noise multiplier σ = 0.1, 0.05 or 0.02.
4. Optionally adds **federated adversarial training**: each client trains on 50% clean and 50% PGD-perturbed inputs.
5. Evaluates standard accuracy and robust accuracy under white-box **PGD** attacks of size ε = 0.01, 0.05 and 0.1.

## Results

Single run per setting. Accuracy (%) on the 2,947 test samples.

| Setting | Standard | Robust (PGD ε = 0.01) |
|---|---|---|
| Centralised training | 88.3 | 84.9 |
| Federated (FedAvg) | 82.8 | 78.3 |
| DP-SGD, σ = 0.10 | 43.0 | 33.8 |
| DP-SGD, σ = 0.05 | 44.6 | 37.7 |
| DP-SGD, σ = 0.02 | 51.3 | 45.7 |
| DP-SGD + adversarial training, σ = 0.10 | 40.9 | 36.0 |
| DP-SGD + adversarial training, σ = 0.05 | 49.3 | 41.6 |
| DP-SGD + adversarial training, σ = 0.02 | 45.1 | 36.2 |

Robust accuracy (%) as the attack gets stronger:

| PGD ε | Federated | DP-SGD, σ = 0.05 | DP-SGD + adversarial training, σ = 0.05 |
|---|---|---|---|
| 0.01 | 78.7 | 34.8 | 36.0 |
| 0.05 | 54.6 | 9.2 | 29.6 |
| 0.10 | 23.6 | 0.0 | 2.2 |

**Findings**
- Adding DP-SGD clipping and noise sharply reduced both standard and robust accuracy compared with plain federated training.
- At attack ε = 0.05, adversarial training kept 29.6% robust accuracy, compared with 9.2% for the DP-SGD model without it.
- All models lost most of their accuracy at attack ε = 0.1.

**Important caveats**
- **No formal privacy guarantee.** The noise multipliers were chosen directly, and the notebook labels them "Epsilon 1, 5, 10". No privacy accountant was used; at these noise levels the actual ε is in the thousands. The results show the effect of DP-SGD's clipping and noise, not of a meaningful privacy budget.
- **Single runs, no fixed seed.** Repeating the same setting changed results by up to 9 points, so small differences are not reliable.
- More limitations are listed in [DESIGN.md](DESIGN.md).

## How to run

Open `main.ipynb` in Google Colab or Jupyter and run all cells. The notebook downloads UCI-HAR automatically. To use a local copy instead, unzip it so that a `UCI HAR Dataset` folder (containing `train/` and `test/`) is next to the notebook.

Requirements: `torch`, `opacus`, `numpy`, `pandas`, `matplotlib`, `tqdm`.

## Dataset

UCI Human Activity Recognition Using Smartphones (Anguita et al., 2013), from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240). It is not stored in this repository because the files are large.
