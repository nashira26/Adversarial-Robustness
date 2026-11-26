# Design notes

This project studies how a federated learning model for human activity recognition behaves under adversarial attacks, with and without DP-SGD noise, and whether federated adversarial training helps.

## Architecture

```mermaid
flowchart TB
    DATA["UCI-HAR<br/>7,352 training samples, 561 features, 6 activities"] --> SPLIT["IID split across 10 clients<br/>(735 samples each)"]
    SPLIT --> C1["Client 1"] & C2["Client 2"] & C10["… Client 10"]

    subgraph Round["One federated round (10 rounds in total)"]
        direction TB
        G["Global model"] -->|copy| LOCAL["Each client trains locally<br/>2 epochs, SGD, batch 64"]
        LOCAL -->|optional| DP["DP-SGD (Opacus)<br/>clip each sample's gradient to norm 2.5<br/>add Gaussian noise σ × 2.5"]
        LOCAL -->|optional| FAT["Adversarial training<br/>loss = 0.5 × clean + 0.5 × PGD"]
        DP & FAT --> UP["Updated client weights"]
        UP --> AVG["Server: FedAvg<br/>average all client weights"]
        AVG --> G
    end

    C1 & C2 & C10 --> LOCAL
    G --> EVAL["Evaluate on 2,947 test samples<br/>standard accuracy + accuracy under PGD attack"]
```

**Model:** a small 1D CNN. The 561 features are treated as a 1-channel sequence, followed by a convolution (32 filters, kernel 5), ReLU, max-pooling (2) and one linear layer to 6 classes.

## Concepts and how the code implements them

### Federated learning and FedAvg

Data stays on each client. Each round:
1. The server sends the current global model to every client.
2. Each client trains it on its own data for 2 epochs.
3. Each client sends back only its updated weights, never its data.
4. The server averages the weights (FedAvg) to make the new global model.

In the code, `client_update` does step 2 and `server_aggregate` does step 4. The split is IID: every client gets a random share of the same data distribution.

### DP-SGD: what σ (the noise multiplier) does

Sending weights instead of data is not enough for privacy, because weights can still leak information about individual training examples. DP-SGD limits how much any single example can influence training:

1. **Per-example clipping:** each example's gradient is scaled down so its norm is at most **C = 2.5** (`CLIPPING_NORM`). No single example can push the model too far.
2. **Gaussian noise:** noise with standard deviation **σ × C** is added to the summed gradients of each batch. **σ is the noise multiplier.** Larger σ means more noise, more privacy, and usually lower accuracy.
3. Opacus does both inside `privacy_engine.make_private(...)`.

### ε and δ: the privacy budget

ε measures how much the trained model could reveal about any one training example: **smaller ε means stronger privacy.** ε below about 10 is usually considered meaningful. δ is a small failure probability, set to 1e-5.

ε is not chosen directly. It is **computed** by a privacy accountant from:
- the noise multiplier σ;
- the sampling rate, the batch size divided by the dataset size (64 / 735 here);
- the total number of training steps (2 epochs × about 12 batches × 10 rounds).

Privacy loss adds up with every step, so more rounds mean a larger ε.

**What this project actually did:** the noise levels were chosen directly (σ = 0.1, 0.05, 0.02) and labelled ε = 1, 5 and 10, without running the accountant. Running Opacus's RDP accountant on these settings afterwards gives ε of roughly 6,000, 43,000 and 300,000 after 10 rounds, so **these runs give no meaningful formal privacy.** Reaching ε = 1, 5 or 10 over 10 rounds would need σ of about 5.4, 1.5 and 1.0. The results below are therefore labelled by σ.

### PGD attack: what the adversarial ε means

This ε is unrelated to privacy. It is the attack size: how much an attacker may change each input feature.

Projected Gradient Descent (PGD), in `pgd_attack`:
1. Start from the clean input.
2. Compute the gradient of the loss with respect to the **input**, not the weights.
3. Take a small step that increases the loss: `x = x + α × sign(gradient)`.
4. **Project:** clip `x` so no feature moves more than **ε** from the original (an L∞ ball).
5. Clamp to the valid feature range, [−1, 1] for UCI-HAR.
6. Repeat for a fixed number of steps (10 at test time, with α = ε / 10).

It is a **white-box** attack: the attacker knows the model's weights. Robust accuracy is the accuracy on these perturbed inputs.

### Federated adversarial training (FAT)

Each client trains on a mix of clean and attacked inputs: `loss = 0.5 × clean loss + 0.5 × loss on PGD examples` (5 PGD steps, ε = 0.01). The model learns to resist small perturbations, usually at some cost to clean accuracy.

## Results

Single run per setting, standard accuracy and accuracy under PGD at ε = 0.01 (%):

| Setting | Standard | Robust |
|---|---|---|
| Centralised training | 88.3 | 84.9 |
| Federated (FedAvg) | 82.8 | 78.3 |
| DP-SGD, σ = 0.10 | 43.0 | 33.8 |
| DP-SGD, σ = 0.05 | 44.6 | 37.7 |
| DP-SGD, σ = 0.02 | 51.3 | 45.7 |
| DP-SGD + FAT, σ = 0.10 | 40.9 | 36.0 |
| DP-SGD + FAT, σ = 0.05 | 49.3 | 41.6 |
| DP-SGD + FAT, σ = 0.02 | 45.1 | 36.2 |

Robust accuracy as the attack gets stronger (%):

| Attack ε | Federated | DP-SGD σ = 0.05 | DP-SGD + FAT σ = 0.05 |
|---|---|---|---|
| 0.01 | 78.7 | 34.8 | 36.0 |
| 0.05 | 54.6 | 9.2 | 29.6 |
| 0.10 | 23.6 | 0.0 | 2.2 |

**What can be concluded:**
- Federated training loses about 5 points of accuracy compared with centralised training.
- All models lose accuracy quickly as the attack grows, and the DP-SGD models are much less robust than plain federated training.
- At attack ε = 0.05, adversarial training kept 29.6% accuracy where the DP-SGD model without it kept 9.2%.

## Limitations

1. **No privacy accounting.** The noise levels give no meaningful formal privacy (see above). A new `PrivacyEngine` is also created for every client in every round, so nothing tracks the total privacy spent.
2. **The accuracy drop with DP-SGD probably comes mostly from clipping, not noise.** Even σ = 0.02 (almost no noise) drops accuracy from 82.8% to 51.3%. Per-example clipping at 2.5, a small learning rate (0.002) and only 10 rounds likely leave the model undertrained. A clipping-only run (σ = 0) would separate the two effects.
3. **Single runs with no fixed seed.** Two identical runs of DP-SGD + FAT at σ = 0.05 gave 49.3% / 41.6% and 40.3% / 36.0%, a 9-point swing. Differences smaller than that may be noise.
4. **The training-time attack is weaker than intended.** During adversarial training, PGD uses its default step size (α = 0.001) for 5 steps, so it moves at most 0.005, half of the intended ε = 0.01.
5. **Adversarial examples are generated through the Opacus-wrapped model,** which may interfere with its per-example gradient computation.
6. **IID split only.** Real federated clients usually have different data distributions.

## Next steps

- Compute σ from a target ε with Opacus (`make_private_with_epsilon`) and track privacy across all rounds.
- Add a clipping-only control (σ = 0).
- Fix the seeds and repeat each setting 3 times, reporting mean ± SD.
- Use the full ε step size during adversarial training, and generate attacks on an unwrapped copy of the model.
- Try a non-IID split.
