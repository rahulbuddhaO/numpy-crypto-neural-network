"""Generate a synthetic all_currencies.csv with the same columns as the real file.

The numbers are random-walk noise, NOT real market data. It exists only so the
pipeline can be run end to end (a smoke test) without downloading the dataset.

    python scripts/make_synthetic_data.py --out data_synthetic
    CRYPTO_NN_DATA=data_synthetic python scripts/run_pipeline.py
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data_synthetic", help="output folder")
    p.add_argument("--coins", type=int, default=60, help="coins with a complete history")
    p.add_argument("--partial", type=int, default=20, help="extra coins that start late")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    days = pd.date_range("2013-04-28", "2018-09-27", freq="D")
    rows = []
    for c in range(a.coins + a.partial):
        start = 0 if c < a.coins else int(rng.integers(300, 1500))
        d = days[start:]
        ret = rng.normal(0.0005, 0.05, len(d))
        close = 1.0 * np.exp(np.cumsum(ret)) * rng.uniform(0.5, 500)
        open_ = close * np.exp(rng.normal(0, 0.01, len(d)))
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.03, len(d)))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.03, len(d)))
        vol = rng.lognormal(12 + rng.normal(), 1.0, len(d))
        mcap = close * rng.uniform(1e6, 1e8)
        df = pd.DataFrame({"Date": d, "Symbol": f"C{c:03d}", "Open": open_, "High": high,
                           "Low": low, "Close": close, "Volume": vol, "Market Cap": mcap})
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out.loc[out.sample(frac=0.001, random_state=a.seed).index, "Market Cap"] = np.nan
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "all_currencies.csv")
    out.to_csv(path)  # keep the unnamed index column, like the real file
    print(f"Wrote {path}: {len(out):,} rows, {out['Symbol'].nunique()} coins")


if __name__ == "__main__":
    main()
