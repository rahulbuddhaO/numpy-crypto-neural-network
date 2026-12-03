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
results/                       comparison table is written here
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

The notebook prints a ranked table of all 12 runs plus the two baselines (columns: `activation, optimiser, mean_excess, median_excess, win_rate, mean_hits, final_lr`). Results depend on the dataset copy and seed, so none are quoted here: run the notebook to reproduce them.

## Limitations

- Fifty coins with complete histories introduces **survivorship bias**; dead coins are excluded.
- No transaction costs, slippage or liquidity constraints are modelled.
- The 2014-2018 sample is short and covers one boom-bust cycle.
- Research code, not investment advice.

## Possible extensions

Multiple seeds with confidence intervals, transaction-cost-aware backtests, a larger coin universe including delisted coins, and statistical tests of the difference from baselines.

## License

MIT, see [LICENSE](LICENSE).
