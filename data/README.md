# Data

Place `all_currencies.csv` in this folder (or point `CRYPTO_NN_DATA` at the folder that holds it).

The file is a daily cryptocurrency price history (about 632,000 rows, 887 coins, 2013-04-28 to 2018-09-27) with columns:
`Date, Symbol, Open, High, Low, Close, Volume, Market Cap` (plus an unnamed index column). The layout matches the widely shared "Cryptocurrency Historical Prices" dataset on Kaggle. It is not redistributed here.

No real data? Generate a synthetic file with the same layout to smoke-test the code:

```bash
python scripts/make_synthetic_data.py --out data_synthetic
CRYPTO_NN_DATA=data_synthetic python scripts/run_pipeline.py
```

Synthetic results are random noise and mean nothing about markets.
