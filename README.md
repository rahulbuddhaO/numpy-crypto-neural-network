# NumPy Neural Network for Weekly Crypto Selection

A feed-forward neural network written **from scratch in NumPy** (no PyTorch, TensorFlow or autograd) that scores 50 cryptocurrencies every week and picks the top 10. It is evaluated with a strict **walk-forward** procedure and benchmarked against Linear Regression and Random Forest.

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![NumPy](https://img.shields.io/badge/numpy-only%20NN-informational) ![License](https://img.shields.io/badge/license-MIT-green)

## Highlights

- **Everything by hand:** forward pass, back-propagation, He/Xavier initialisation, mini-batch training with early stopping.
- **Four activations:** ReLU, Leaky ReLU, tanh, sigmoid.
- **Three optimisers, all with learned hyper-parameters:** SGD, Adam and Lion, where the learning rate (and Adam's β1, β2) is adapted online by hypergradient descent (`lr ← lr·exp(h·cos)`).
- **Honest evaluation:** walk-forward testing with warm starts, so the model only ever sees the past.
- **12 activation × optimiser runs** compared with two scikit-learn baselines on the same picks metrics.

## Method

| Step | Detail |
|---|---|
| Data | Daily prices, 2014-06-15 → 2018-09-27; the 50 coins with a complete daily history are kept |
| Panel | 211 weekly snapshots (2014-09-07 → 2018-09-16), tensor `X` of shape `(211, 50, 8)` |
| Features | `mom_1w`, `mom_4w`, `mom_12w` (skips the latest week), `vol_4w`, `max_4w`, `size`, `liq_4w`, `turnover` |
| Scaling | Each feature is rank-scaled cross-sectionally to [-1, +1] every week |
| Target | Next-week return; rank-scaled for training |
| Network | Layers `[8, 32, 16, 8, 1]` |
| Walk-forward | Start at week 52, refit every 4 weeks; 120 epochs in the first round, 10 per round afterwards (warm start) |
| Decision | Buy the model's top 10 coins each week |

### Metrics

- **Mean / median excess return** of the top-10 basket versus the equal-weighted market
- **Win rate:** share of weeks the basket beats the market
- **Mean hits:** how many of the true top-10 coins were picked (random guessing ≈ 2)

## Repository layout

```
notebooks/Numpy_Crypto.ipynb   full walk-through (run top to bottom)
scripts/run_pipeline.py        same code as a command-line script
scripts/make_synthetic_data.py generate fake data to smoke-test the pipeline
data/README.md                 expected data format
results/results.csv            final comparison table
```

## Quick start

```bash
git clone <this-repo>
cd <this-repo>
pip install -r requirements.txt

# 1. put all_currencies.csv in ./data  (see data/README.md)
# 2. run
python scripts/run_pipeline.py          # or open the notebook
```

Use `CRYPTO_NN_DATA=/path/to/folder` to read data from another location. The script writes `nn_data.csv` next to the raw file and a ranked `results/results.csv`.

On Google Colab, open the notebook, mount Drive and set `BASE` in the first cell to the folder containing `all_currencies.csv`.

**No data?** `python scripts/make_synthetic_data.py` creates a look-alike file so you can check that everything runs (about 90 seconds on a laptop). The output on synthetic data is noise.

## Results

Walk-forward test over 159 weekly picks (week 52 onward). Excess return is the top-10 basket versus the equal-weighted market; mean hits counts how many of the true top 10 were picked (random ≈ 2). Sorted by median excess return.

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

Full table including final learned learning rates: [`results/results.csv`](results/results.csv).

**Reading the table**

- Every model beats the market on average, and all land well above the ≈2 random hits.
- The best neural networks are **competitive with, but do not clearly beat, the baselines**: sigmoid + SGD has the highest mean hits (2.72) and a mean excess of 5.95% against 6.04% for Random Forest; sigmoid + Lion has the best win rate (69.8%) and the second-highest median excess.
- Sigmoid networks lead across optimisers; ReLU-family networks, especially with Lion, are weakest.
- The differences between the top models are small relative to weekly noise, and each configuration uses a single seed, so no ranking here is statistically established.

## Limitations

- Fifty coins with complete histories introduces **survivorship bias**; dead coins are excluded.
- No transaction costs, slippage or liquidity constraints are modelled.
- The 2014-2018 sample is short and covers one boom-bust cycle.
- Research code, not investment advice.

## Possible extensions

Multiple seeds with confidence intervals, transaction-cost-aware backtests, a larger coin universe including delisted coins, and statistical tests of the difference from baselines.

## License

MIT, see [LICENSE](LICENSE).
