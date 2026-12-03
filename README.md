# NumPy Neural Network for Weekly Crypto Selection

A feed-forward neural network written **from scratch in NumPy** (no PyTorch, TensorFlow or autograd) that scores 50 cryptocurrencies every week and picks the top 10. It is evaluated with a strict **walk-forward** procedure and benchmarked against Linear Regression and Random Forest.

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![NumPy](https://img.shields.io/badge/numpy-only%20NN-informational) ![License](https://img.shields.io/badge/license-MIT-green)

## Highlights

- **Everything by hand:** forward pass, back-propagation, He/Xavier initialisation and a mini-batch training loop, all in NumPy (no PyTorch, TensorFlow or autograd).
- **Four activations:** ReLU, Leaky ReLU, tanh, sigmoid.
- **Three optimisers with learned hyper-parameters:** SGD, Adam and Lion, where the learning rate is adapted online by a multiplicative hypergradient rule (`lr ← lr·exp(h·cos)`), and Adam also learns β1 and β2.
- **Walk-forward evaluation with warm starts:** predictions for a week only use weights trained on earlier weeks.
- **12 activation × optimiser runs** compared against Linear Regression and Random Forest on identical features, target and picks metrics.

## How it works

The code follows the notebook's 14 sections in order (`scripts/run_pipeline.py` is the same code).

### 1. Data and features (sections 1-2)

1. Load `all_currencies.csv`, drop duplicate coin-days, non-positive prices and impossible candles, and keep 2014-06-15 → 2018-09-27.
2. Keep only coins with a price on **every day** of the window. If more than 50 qualify, keep the 50 with the highest average daily volume. Remaining gaps in Volume and Market Cap are forward-filled.
3. Take a snapshot every Sunday (211 weeks, 2014-09-07 → 2018-09-16) and compute eight features per coin:

| Feature | Definition |
|---|---|
| `mom_1w` | return over the last week |
| `mom_4w` | return over the last 4 weeks |
| `mom_12w` | return from 12 weeks ago to 1 week ago (skips the latest week) |
| `vol_4w` | standard deviation of daily log returns, last 28 days |
| `max_4w` | largest daily log return, last 28 days |
| `size` | market capitalisation |
| `liq_4w` | total trading volume, last 28 days |
| `turnover` | average daily volume / market cap |

4. **Rank-scale every feature within each week** to [-1, +1] (lowest = -1, highest = +1), so the network sees relative standing across coins, not raw levels. The result is a tensor `X` of shape `(211, 50, 8)`.
5. **Target:** next week's simple return (Sunday → Sunday). For training it is rank-scaled the same way (`y_rank`); raw returns are used only for scoring.

### 2. Network (sections 3-7)

- Layers `[8, 32, 16, 8, 1]`: three hidden layers, one linear output that is a cross-sectional score for each coin.
- He initialisation for ReLU/Leaky ReLU, Xavier for tanh/sigmoid; biases start at zero.
- Loss: mean squared error against `y_rank`, with hand-written gradients (`backward`).

### 3. Optimisers (section 8)

| Optimiser | Starting rate | Learned during training |
|---|---|---|
| SGD | 0.01 | learning rate |
| Adam | 0.001 | learning rate, β1, β2 |
| Lion | 0.0001 | learning rate |

The learning-rate rule compares the current gradient with the previous step direction (cosine similarity): it grows the rate when they agree and shrinks it when they do not, always staying positive and inside fixed bounds.

### 4. Walk-forward test (sections 9-10)

- Predictions start at week 52, so the first year is training-only. The test covers **159 weekly picks**.
- Round 1 trains on weeks 0-51 for 120 epochs. Every later round predicts the next 4 weeks after a 10-epoch **top-up on only the newest 4 weeks**, keeping the weights and optimiser state (warm start).
- Batch size 16 coin-weeks, seed 0. The training loop has early-stopping support, but in these runs it is effectively switched off (no validation window, patience 900 > epochs), so each round runs its full epoch budget and returns the epoch with the lowest training loss.

### 5. Picks and scoring (sections 11-12)

Each week the 10 coins with the highest predicted scores are bought with equal weight and held for a week.

- **Mean / median excess:** the basket's return minus the equal-weighted return of all 50 coins, per week.
- **Win rate:** share of weeks the basket beat the market.
- **Mean hits:** how many of that week's true top 10 coins were picked (random ≈ 2, since 10 × 10 / 50).

### 6. Baselines (section 14)

Linear Regression and a Random Forest (300 trees, depth 6, min leaf 50) use the same features, target and scoring. They are **refit from scratch every 4 weeks on all history to date**, whereas the network only receives the short top-ups described above.

## Repository layout

```
notebooks/Numpy_Crypto.ipynb    full walk-through (run top to bottom)
scripts/run_pipeline.py         same code as a command-line script
scripts/make_synthetic_data.py  generate fake data to smoke-test the pipeline
data/README.md                  expected data format
results/results.csv             final comparison table
```

## Quick start

```bash
git clone https://github.com/rahulbuddhaO/numpy-crypto-neural-network
cd numpy-crypto-neural-network
pip install -r requirements.txt

# 1. put all_currencies.csv in ./data  (see data/README.md)
# 2. run
python scripts/run_pipeline.py          # or open the notebook
```

Use `CRYPTO_NN_DATA=/path/to/folder` to read data from another location. The script writes `nn_data.csv` next to the raw file and the ranked table to `results/results.csv`. On Google Colab, open the notebook, mount Drive and set `BASE` in the first cell to the folder that holds `all_currencies.csv`.

**No data?** `python scripts/make_synthetic_data.py` creates a look-alike file so you can check that everything runs (about 90 seconds). Output on synthetic data is noise.

## Results

Walk-forward test over 159 weekly picks (week 52 onward). Excess return is the weekly return of the top-10 basket minus the equal-weighted market; mean hits counts how many of the true top 10 were picked (random ≈ 2). Sorted by median excess return.

| Model | Mean excess | Median excess | Win rate | Mean hits |
|---|---:|---:|---:|---:|
| **Random Forest** (baseline) | 0.0604 | 0.0333 | 66.7% | 2.64 |
| sigmoid + lion | 0.0571 | 0.0332 | 69.8% | 2.60 |
| sigmoid + sgd | 0.0595 | 0.0307 | 66.0% | 2.72 |
| **Linear regression** (baseline) | 0.0511 | 0.0299 | 68.5% | 2.59 |
| tanh + lion | 0.0401 | 0.0267 | 63.5% | 2.24 |
| sigmoid + adam | 0.0571 | 0.0266 | 66.7% | 2.67 |
| tanh + sgd | 0.0483 | 0.0233 | 65.4% | 2.45 |
| tanh + adam | 0.0322 | 0.0223 | 61.6% | 2.23 |
| leaky_relu + sgd | 0.0396 | 0.0184 | 61.0% | 2.42 |
| relu + sgd | 0.0386 | 0.0184 | 62.3% | 2.47 |
| relu + adam | 0.0311 | 0.0136 | 61.0% | 2.25 |
| leaky_relu + adam | 0.0316 | 0.0102 | 61.0% | 2.23 |
| leaky_relu + lion | 0.0165 | 0.0081 | 54.7% | 2.26 |
| relu + lion | 0.0203 | 0.0065 | 52.8% | 2.28 |

![Results table](docs/results_table.png)

Full table including final learned learning rates: [`results/results.csv`](results/results.csv).

**Reading the table**

Linear Regression and Random Forest are the baselines; the other twelve rows are the NumPy networks.

| Metric | Best network | Random Forest | Linear regression |
|---|---:|---:|---:|
| Win rate | **69.8%** (sigmoid + Lion) | 66.7% | 68.5% |
| Mean hits | **2.72** (sigmoid + SGD) | 2.64 | 2.59 |
| Mean excess | 5.95% (sigmoid + SGD) | 6.04% | 5.11% |

- The best networks match or edge both baselines: they beat them on win rate and hits, beat Linear Regression on mean excess, and sit just under Random Forest on mean excess.
- Every model beats the market on average, and all land well above the ≈2 random hits.
- Sigmoid networks lead across optimisers; ReLU-family networks, especially with Lion, are weakest.
- Differences between the top models are small relative to weekly noise, and each configuration uses a single seed, so no ranking here is statistically established.

## Limitations

- **Survivorship and universe look-ahead:** the 50 coins are chosen because they traded every day through September 2018 and, if more qualified, by average volume over the whole period. Coins that died or faded are excluded, and that choice uses information from the future. Weekly excess returns of 3-6% are large and should be read with this in mind.
- **Averages are skewed:** mean excess sits well above median excess, so a few extreme weeks drive the means.
- **Not a like-for-like training budget:** the baselines refit on full history, the network is topped up on the latest 4 weeks only. A rolling or expanding-window network would be a fairer comparison.
- No transaction costs, slippage or liquidity constraints; weekly turnover of the picks is not measured.
- One seed per configuration and no significance tests, so small gaps between models are not meaningful.
- The 2014-2018 sample is short and spans one boom-bust cycle.
- Research code, not investment advice.

## Possible extensions

Multiple seeds with confidence intervals, an expanding-window network for a like-for-like comparison, transaction-cost-aware backtests, a point-in-time coin universe that includes delisted coins, and statistical tests against the baselines.

## License

MIT, see [LICENSE](LICENSE).
