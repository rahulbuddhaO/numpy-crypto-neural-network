"""Weekly cryptocurrency selection with a NumPy neural network.

Command-line version of notebooks/Numpy_Crypto.ipynb (same code, run top to bottom).

    python scripts/run_pipeline.py

Reads  $CRYPTO_NN_DATA/all_currencies.csv  (default folder: ./data)
Writes $CRYPTO_NN_DATA/nn_data.csv  and  results/results.csv
"""
# ======================================================================
# Section 1
# ======================================================================
import os
import numpy as np
import pandas as pd

BASE = os.environ.get("CRYPTO_NN_DATA", "data")   # folder holding all_currencies.csv (override with CRYPTO_NN_DATA)
RAW_FILE = f"{BASE}/all_currencies.csv"
NN_CSV = f"{BASE}/nn_data.csv"           # the only file this cell writes
START, END = "2014-06-15", "2018-09-27"   # START is a Sunday
N_COINS = 50

# ---------- 1) Load + basic cleaning ----------
raw = pd.read_csv(RAW_FILE, index_col=0)
raw["Date"] = pd.to_datetime(raw["Date"])
print(f"Raw: {raw.shape[0]:,} rows, {raw['Symbol'].nunique()} coins, "
      f"{raw['Date'].min().date()} to {raw['Date'].max().date()}")
raw = raw.drop_duplicates(subset=["Date", "Symbol"])          # one row per coin per day
raw = raw[(raw["Close"] > 0) & (raw["Open"] > 0)]             # drop zero/negative prices
raw = raw[raw["High"] >= raw["Low"]]                          # drop impossible candles
raw = raw[raw["Date"].between(START, END)]

# ---------- 2) Keep coins with a price on every single day ----------
all_days = pd.date_range(START, END, freq="D")
logged = (raw.pivot_table(index="Date", columns="Symbol", values="Close", aggfunc="first")
             .reindex(all_days).notna())
perfect = logged.columns[logged.all()]
print(f"Coins with perfect daily logging {START} to {END}: {len(perfect)}")

# ---------- 3) If more than 50 qualify, keep the 50 most traded ----------
avg_vol = raw[raw["Symbol"].isin(perfect)].groupby("Symbol")["Volume"].mean()
chosen = avg_vol.sort_values(ascending=False).index[:N_COINS]
df = (raw[raw["Symbol"].isin(chosen)]
        .sort_values(["Symbol", "Date"])
        .reset_index(drop=True))

# ---------- 4) Fill the few holes in Volume / Market Cap (price is already complete) ----------
for col in ["Volume", "Market Cap"]:
    before = df[col].isna().sum()
    df[col] = df.groupby("Symbol")[col].ffill()               # carry last value forward (no look-ahead)
    print(f"{col}: filled {before} missing values, {df[col].isna().sum()} still missing")

assert len(df) == len(chosen) * len(all_days), "Row count mismatch: some coin-days are missing"
print(f"Clean data: {len(df):,} rows = {len(chosen)} coins x {len(all_days)} days\n")

# ---------- 5) Daily wide tables (rows = days, columns = coins) ----------
close = df.pivot(index="Date", columns="Symbol", values="Close")
vol   = df.pivot(index="Date", columns="Symbol", values="Volume")
mcap  = df.pivot(index="Date", columns="Symbol", values="Market Cap")
daily_ret = np.log(close).diff()

# ---------- 6) Weekly snapshot dates (Sundays) ----------
# First Sunday: needs 12 weeks (84 days) of history for mom_12w.
# Last Sunday: needs a full next week (7 days) of prices for y.
sundays = pd.date_range(START, END, freq="W-SUN")
first_ok = pd.Timestamp(START) + pd.Timedelta(days=84)
last_ok = pd.Timestamp(END) - pd.Timedelta(days=7)
weeks = sundays[(sundays >= first_ok) & (sundays <= last_ok)]

def lag(table, days):
    """The table's value `days` days before each Sunday."""
    return table.shift(days).loc[weeks]

# ---------- 7) The 8 features, each one row per week ----------
feats = {
    "mom_1w":   close.loc[weeks] / lag(close, 7) - 1,            # last week's return
    "mom_4w":   close.loc[weeks] / lag(close, 28) - 1,           # last 4 weeks' return
    "mom_12w":  lag(close, 7) / lag(close, 84) - 1,              # weeks 2-12 return (skips the latest week)
    "vol_4w":   daily_ret.rolling(28).std().loc[weeks],          # volatility: spread of daily returns, last 28 days
    "max_4w":   daily_ret.rolling(28).max().loc[weeks],          # biggest single-day gain, last 28 days
    "size":     mcap.loc[weeks],                                 # market cap on the Sunday
    "liq_4w":   vol.rolling(28).sum().loc[weeks],                # total trading volume, last 28 days
    "turnover": vol.rolling(28).mean().loc[weeks] / mcap.loc[weeks],  # avg daily volume / market cap
}
FEATURES = list(feats)

# Target: next week's return (Sunday -> following Sunday)
y_raw = close.shift(-7).loc[weeks] / close.loc[weeks] - 1

# ---------- 8) Rank-scale each feature within each week to -1 ... +1 ----------
# A coin is "active" in a week if every feature and y can be computed.
active = pd.concat([f.notna() for f in feats.values()] + [y_raw.notna()]).groupby(level=0).all()
active = active.loc[weeks]

def rank_scale(table):
    t = table.where(active)                                      # ignore inactive coins
    r = t.rank(axis=1)                                           # rank across coins: lowest = 1
    n = active.sum(axis=1)                                       # active coins that week
    return (-1 + (r - 1).mul(2).div(n - 1, axis=0)).fillna(0)    # lowest = -1, highest = +1, inactive = 0

scaled = {name: rank_scale(t) for name, t in feats.items()}
y_tbl = y_raw.where(active).fillna(0)

# ---------- 9) Stack into (T weeks, N coins, K features) and save as one CSV ----------
symbols = close.columns.to_numpy()
X = np.stack([scaled[f].to_numpy() for f in FEATURES], axis=2)     # (T, N, K)
y = y_tbl.to_numpy()                                                # (T, N)
dates = weeks.strftime("%Y-%m-%d").to_numpy()

T, N, K = X.shape
nn = pd.DataFrame(X.reshape(-1, K), columns=FEATURES)
nn.insert(0, "date", np.repeat(dates, N))
nn.insert(1, "symbol", np.tile(symbols, T))
nn["y"] = y.reshape(-1)
nn.to_csv(NN_CSV, index=False)
print(f"NN data: X {X.shape}, y {y.shape}, weeks {dates[0]} to {dates[-1]} -> {NN_CSV}")

# ======================================================================
# Section 2
# ======================================================================
df = pd.read_csv(NN_CSV) # load the file the first cell just saved; NN_CSV holds its path, so both cells always use the same file
df = df.sort_values(["date", "symbol"]).reset_index(drop=True) # sort week by week, and coin by coin inside each week, so the reshape below lines up correctly
print(df.shape) # should print (10550, 11): 211 weeks x 50 coins = 10,550 rows, 11 columns

feature_cols = ["mom_1w", "mom_4w", "mom_12w", "vol_4w", "max_4w", "size", "liq_4w", "turnover"] # mom_1w and mom_4w are the momentum over 1 and 4 weeks, mom_12w skips the latest week, vol is the volatility, max is the biggest gain in a single day, size is the market cap, liq is the liquidity, turnover is the trading volume relative to size

T = df["date"].nunique() # 211 is the number of weeks we have
N = df["symbol"].nunique() # 50 is the number of coins we have
K = len(feature_cols) # 8 is the number of features
assert len(df) == T * N, "Row count mismatch: some coin-weeks are missing" # every week must have every coin, otherwise the reshape would mix up rows

X = df[feature_cols].to_numpy().reshape(T, N, K) # turn the long table into a 3D grid: weeks x coins x features
print(X.shape) # check the grid size, should print (211, 50, 8): T = weeks, N = coins, K = features

y = df["y"].to_numpy().reshape(T, N) # each coin's real next-week return, arranged as 211 weeks x 50 coins (used later for scoring)
print(y.shape) # check the grid size, should print (211, 50)

active = np.any(X != 0, axis=2) # a coin is considered active if any one of its features has a number instead of a zero
print(f"Active coin-weeks: {active.sum()} of {T * N}") # with 50 complete coins this should be all 10,550
df["active"] = active.reshape(-1) # flatten the 211 x 50 grid back into one long column and save it in the table
y_act = df["y"].where(df["active"]) # keep next-week returns only for active coins, inactive ones become empty (NaN)
r = y_act.groupby(df["date"]).rank() # rank the active coins within each week: worst return = 1, best = highest number
n = df.groupby("date")["active"].transform("sum") # count how many coins were active in each week
y_rank = (-1 + (r - 1) * 2 / (n - 1)).fillna(0).to_numpy().reshape(T, N) # turn ranks into a score: worst = -1, best = +1, inactive coins = 0, then shape it as 211 weeks x 50 coins
print(y_rank.shape, y_rank.min(), y_rank.max()) # should print (211, 50) -1.0 1.0

# ======================================================================
# Section 3
# ======================================================================
#this initalizing the parameters cell
def init_params(sizes, seed=0, act="relu"): #here we are defining the function "init_params" and setting the seed to 0, size is the network toplogy, defining the base activation fucntion Relu
    rng = np.random.default_rng(seed) #here we are build a random number grenartor
    params = [] #creating an empty list to hold the weights, baisas , of each layer in the toplogy
    for n_in, n_out in zip(sizes[:-1], sizes[1:]): #This is a for loop which we are building the weights and biasis of each layer
        if act in ("relu", "leaky_relu"): #if statement which checks if the NN is using either Relu or leaky relu if yes then it runs the next step
            std = np.sqrt(2 / n_in)      #the next step is He scaling: which tells how big the starting numbers can be based on the number of inputs, mroe inputs= samller number and vice versa
        else: #if not then the below else statemt is done
            std = np.sqrt(2 / (n_in + n_out)) # if its not relu or leakyrelu then we are using the xaiver sacling method where the starting size is deterimined by the number of inputs and outputs
        W = rng.standard_normal((n_in, n_out)) * std #creating a grid of weights with random numbers around o
        b = np.zeros(n_out)                          # biases start at zero
        params.append((W, b)) #adding the basis and weigths to the list
    return params #when ever call the function is need output all weigths nd baisis

# ======================================================================
# Section 4
# ======================================================================
#defining all the activation fucntions here

# ---- ReLU ----( here we are defining an activation fucntion called relu and the formula is output whichever is bigger the number zero or variable "z" )
def relu(z):
    return np.maximum(0, z)

def relu_deriv(z):  # this is the ReLU derivative: it gives the slope of relu, i.e. how much the output changes when z changes; if z is bigger than zero the slope is 1 (neuron on, it learns), if z is zero or less the slope is 0 (neuron off, it doesn't learn)
    return (z > 0).astype(float)

# ---- Leaky ReLU ----( this is another activation fucntion called leaky relu and it takes 2 inputs
# here we are defining an activation function called leaky relu; it works like relu, but negative numbers are not turned into zero,
# they are multiplied by a small number "alpha" (0.01 by default), so a tiny signal still gets through
def leaky_relu(z, alpha=0.01):
    return np.where(z > 0, z, alpha * z)

def leaky_relu_deriv(z, alpha=0.01):# this is the leaky relu derivative: it gives the slope, i.e. how much the output changes when z changes
    return np.where(z > 0, 1.0, alpha) # if z is bigger than zero the slope is 1 (neuron on, learns fully), otherwise the slope is 0.01 (neuron still learns a little, so it never "dies")

# ---- tanh ----
# here we are defining an activation function called tanh; it turns any number into a score between -1 (very negative) and +1 (very positive)
# (big positive z -> close to +1, big negative z -> close to -1, z = 0 -> 0)
def tanh(z):
    return np.tanh(z)

def tanh_deriv(z):  #slope of tanh = 1 - tanh(z)^2; e.g. z=0 -> 1-0 = 1 (learns fast), z=5 -> 1-0.9998 = 0.0002 (learns slowly)
    return 1 - np.tanh(z) ** 2

# ---- sigmoid ----
def sigmoid(z):# here we are defining an activation function called sigmoid; it turns any number into a score between 0 (no) and 1 (yes)
    return 1 / (1 + np.exp(-z)) # sigmoid = 1 / (1 + e^-z); e.g. z=0 -> 0.5, z=2 -> 0.88, z=-2 -> 0.12

def sigmoid_deriv(z):# slope of sigmoid
    s = sigmoid(z) # first work out the sigmoid score and save it as s
    return s * (1 - s) # slope = s x (1 - s); e.g. z=0 -> 0.5 x 0.5 = 0.25 (learns fastest), z=5 -> 0.993 x 0.007 = 0.007 (learns slowly)

# lookup table: name -> (function, derivative)
# a dictionary that links each activation's name to its pair (function, slope),
# so the rest of the code can pick both just from the name, e.g. f, f_deriv = ACTIVATIONS["relu"]

ACTIVATIONS = {
    "relu":       (relu, relu_deriv),
    "leaky_relu": (leaky_relu, leaky_relu_deriv),
    "tanh":       (tanh, tanh_deriv),
    "sigmoid":    (sigmoid, sigmoid_deriv),
}

# ======================================================================
# Section 5
# ======================================================================
# ===================== Step 5: forward pass =====================
# forward propagation: passes the input data through the network layer by layer and produces a score for every coin

def forward(x, params, act="relu"):  # x = input features (e.g. 50 coins x 8 features), params = list of (weights, biases) from init_params, act = activation function name (ReLU by default)
    f, df = ACTIVATIONS[act]  # retrieve the activation function (f) and its derivative (df) by name; df is not used here but is required later in backpropagation
    cache = []  # stores (layer input, pre-activation z) for every layer, which backpropagation needs to compute the gradients
    a = x  # a holds the data currently flowing through the network; it starts as the raw input features
    for i, (W, b) in enumerate(params):  # iterate over the layers in order; i = layer index (0, 1, 2, 3), W = weight matrix, b = bias vector
        z = a @ W + b  # linear transformation: z = inputs x weights + bias, e.g. (50 x 8) @ (8 x 32) + bias (32,) gives (50 x 32)
        cache.append((a, z))  # record this layer's input and its pre-activation output for use in backpropagation
        if i < len(params) - 1:  # for hidden layers (every layer except the last)...
            a = f(z)  # ...apply the activation function (e.g. ReLU sets negative values to 0), adding the non-linearity that lets the network learn complex patterns
        else:  # for the output layer...
            a = z  # ...apply no activation, so the final score is unbounded and can take any positive or negative value
    return a.ravel(), cache  # return the predicted scores flattened to one value per coin, shape (50,), together with the cache for backpropagation

# ======================================================================
# Section 6
# ======================================================================
# ===================== Step 6: loss + gradient =====================


def mse(pred, y): #we are using Mean squared error in order to track the loss of the algorithm
    return np.mean((pred - y) ** 2) # MSE = average of (prediction - real)^2; e.g. errors -0.5, 0.8, 0.8 -> (0.25 + 0.64 + 0.64) / 3 = 0.51; 0 = perfect

def mse_grad(pred, y): #MSE gradient: tells each prediction which way to move (up or down) and how much, to reduce the error
    return 2 * (pred - y) / len(y) #gradient = 2 × (prediction − real answer) ÷ number of coins

# ======================================================================
# Section 7
# ======================================================================
# ===================== Step 7: backward pass =====================
# backpropagation: works backwards from the loss through each layer to compute how much every weight and bias should change to reduce the error

def backward(pred, y, params, cache, act="relu"):  # pred = predicted scores from forward, y = target values (y_rank), params = current weights and biases, cache = stored layer inputs and z values from forward, act = activation function name
    _, df = ACTIVATIONS[act]  # retrieve only the activation's derivative (df); the activation function itself is discarded ("_") as it is only required in the forward pass, while backpropagation needs just the derivative to propagate the error through each neuron
    grads = [None] * len(params)  # placeholder list with one slot per layer, to hold each layer's gradients (dW, db)
    da = mse_grad(pred, y).reshape(-1, 1)  # gradient of the loss with respect to the network's output, reshaped into a column vector (n x 1)

    for i in reversed(range(len(params))):  # iterate over the layers in reverse order, from the output layer back to the first layer (3, 2, 1, 0)
        a_in, z = cache[i]  # retrieve this layer's input and pre-activation output, stored during the forward pass
        W, b = params[i]  # this layer's weight matrix and bias vector
        if i == len(params) - 1:  # for the output layer...
            dz = da  # ...no activation was applied, so the gradient with respect to z equals the gradient with respect to the output
        else:  # for hidden layers...
            dz = da * df(z)  # ...apply the chain rule: gradient w.r.t. z = gradient w.r.t. output x activation derivative (for ReLU, active neurons pass the gradient, inactive ones block it)
        dW = a_in.T @ dz  # gradient for the weights: layer input transposed x gradient w.r.t. z, summed over all coins, e.g. (8 x 50) @ (50 x 32) gives (8 x 32), matching W
        db = dz.sum(axis=0)  # gradient for the biases: gradient w.r.t. z summed over all coins, one value per neuron
        da = dz @ W.T  # propagate the gradient back to the previous layer through the weights, e.g. (50 x 32) @ (32 x 8) gives (50 x 8)
        grads[i] = (dW, db)  # store this layer's weight and bias gradients
    return grads  # return the gradients (dW, db) for every layer, used in the next step to update the parameters

# ======================================================================
# Section 8
# ======================================================================
# ===================== Step 9: optimisers (SGD, Adam, Lion) + learned hyperparameters =====================
# lr: multiplicative hypergradient  η ← η·exp(h·cos(g_t, last step))   (always positive, scale-free)
# β1, β2 (Adam): hypergradient descent  dL/dh ≈ g_{t+1} · dθ_t/dh  (one-step approximation)

def _dot(grads, ds): #here we are creating a fucntion called dot, which takes inputs- grads, ds
    """Sum of element-wise products over every (W, b) in every layer."""
    return sum(np.sum(dW * aW) + np.sum(db * ab) for (dW, db), (aW, ab) in zip(grads, ds)) #    # dot = Σ over layers [ Σ(dW × aW) + Σ(db × ab) ]: pair the layers, multiply matching entries, add within each layer, then add across layers
    # e.g. dW=[2,3], aW=[4,-1], db=[1], ab=[5] -> (8-3) + 5 = 10; positive = same direction, negative = opposite

def _cos(grads, ds):  # here we are creating a function called _cos (cosine similarity), which takes two inputs: grads and ds
    """Cosine similarity between two sets of gradients: +1 same direction, -1 opposite."""
    num = _dot(grads, ds)  # top part: how much the two sets agree, using the _dot function (this also depends on how big they are)
    den = np.sqrt(_dot(grads, grads) * _dot(ds, ds)) + 1e-12  # bottom part: the length of grads multiplied by the length of ds; a tiny number is added so we never divide by zero
    # dividing the top part by the bottom part removes the size and keeps only the direction
    # example: 10 divided by the square root of (14 times 42) = 10 divided by 24.25 = 0.41, so they partly agree
    # the answer is always between -1 and +1: plus 1 = same direction, 0 = unrelated, minus 1 = opposite direction
    return num / den


def _lr_update(lr, cos, h, lo, hi):  # here we are creating a function that adjusts the learning rate; inputs: current learning rate, cosine score, reaction strength h, lowest allowed value, highest allowed value
    """Multiplicative hypergradient step: lr ← lr · exp(h · cos). Always positive, scale-free."""
    # new learning rate = old learning rate multiplied by e to the power of (h times cos)
    # if the steps agree (cos is positive) the learning rate grows, if they disagree (cos is negative) it shrinks, if unrelated (cos is 0) it stays the same
    # example: learning rate 0.01, h 0.02, cos 1 -> 0.01 times 1.0202 = 0.010202 (about 2 percent bigger); cos -1 -> 0.009802 (about 2 percent smaller)
    # multiplying with e keeps the learning rate always positive and changes it by a percentage, so it works the same whether the learning rate is big or small
    # clip keeps the result between the lowest and highest allowed values, and float turns it into a normal Python number
    return float(np.clip(lr * np.exp(h * cos), lo, hi))



class SGD:  # here we are creating a class (blueprint) for the SGD optimiser: it takes a small step against the gradient to reduce the loss
    def __init__(self, lr=0.01, learn_lr=False, h_lr=0.02):  # setup function that runs once when the optimiser is created; lr = starting learning rate, learn_lr = whether to adjust the learning rate during training, h_lr = how strongly to adjust it
        self.lr = lr  # save the learning rate inside the optimiser so the step function can use and change it
        self.learn_lr, self.h_lr = learn_lr, h_lr  # save the two learning-rate adjustment settings
        self.prev_grads = None  # empty slot for last step's gradient (nothing yet), used to check if the direction changed
        self.history = {"lr": []}  # log book that records the learning rate used at every step, so we can plot it after training


    def step(self, params, grads):  # one training step: optionally adjust the learning rate, then update every weight and bias; params = current weights and biases, grads = gradients from backprop
        if self.learn_lr and self.prev_grads is not None:  # only adjust the learning rate if adjustment is switched on and there is a previous step to compare with (skipped on the first step)
            cos = _cos(grads, self.prev_grads)  # compare this step's gradient with last step's: are we still going the same way? (score from -1 to +1)
            self.lr = _lr_update(self.lr, cos, self.h_lr, 1e-5, 1e-1)  # make the learning rate bigger if the directions agree, smaller if they are opposite, kept between 0.00001 and 0.1
        new_params = []  # empty list to collect the updated weights and biases
        for (W, b), (dW, db) in zip(params, grads):  # go through each layer, pairing its weights and biases with its gradients
            W = W - self.lr * dW  # new weight = old weight minus (learning rate times gradient), which moves downhill to reduce the loss; e.g. 0.50 minus (0.01 times 2.0) = 0.48
            b = b - self.lr * db  # same update for the biases
            new_params.append((W, b))  # save this layer's updated weights and biases
        self.prev_grads = grads  # remember this step's gradient so the next step can compare against it
        self.history["lr"].append(self.lr)  # write the learning rate used this step into the log book
        return new_params  # give back the updated weights and biases for every layer



class Adam:  # here we are creating a class for the Adam optimiser: it remembers the average direction (momentum) and the average size of recent gradients, so each weight gets its own well-scaled step
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8,
                 learn_lr=False, learn_beta1=False, learn_beta2=False,
                 h_lr=0.02, h_b1=1e-3, h_b2=1e-5):  # setup that runs once; lr = step size, beta1 = how long the direction memory lasts, beta2 = how long the size memory lasts, eps = tiny number to avoid dividing by zero, learn_ switches = whether to adjust each setting during training, h_ values = how strongly to adjust each one
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps  # save the learning rate, beta1, beta2 and the tiny number inside the optimiser
        self.learn_lr, self.learn_b1, self.learn_b2 = learn_lr, learn_beta1, learn_beta2  # save the on/off switches for adjusting the learning rate, beta1 and beta2
        self.h_lr, self.h_b1, self.h_b2 = h_lr, h_b1, h_b2  # save how strongly each setting gets adjusted
        self.m, self.s, self.t = None, None, 0  # m = direction memory, s = size memory (both created on the first step), t = step counter starting at 0
        self.prev_d = None  # empty slot for last step's sensitivities (how the weights would change if the settings were slightly different), used to adjust the settings
        self.history = {"lr": [], "beta1": [], "beta2": []}  # log book recording the learning rate, beta1 and beta2 at every step


    def step(self, params, grads):  # one Adam training step; params = current weights and biases, grads = gradients from backprop
        if self.m is None:  # only true on the very first step, because the memories were set to None in the setup
            self.m, self.s = [], []  # create the direction memory (m) and size memory (s) as empty lists, one entry per layer
            for W, b in params:  # go through each layer's weights and biases
                self.m.append((np.zeros_like(W), np.zeros_like(b)))  # direction memory for this layer: arrays of zeros with the same shape as the weights and biases
                self.s.append((np.zeros_like(W), np.zeros_like(b)))  # size memory for this layer: also arrays of zeros with the same shapes


        # ---- 1. update hyperparameters using this step's gradient and last step's saved directions ----
        if self.prev_d is not None:  # only runs from the second step onwards, when last step's sensitivities have been saved
            d_lr, d_b1, d_b2 = self.prev_d  # unpack last step's saved info: the direction Adam moved, and how the weights would have moved if beta1 or beta2 had been slightly bigger
            if self.learn_lr:  # if learning-rate adjustment is switched on
                cos = _cos(grads, d_lr)  # compare the new gradient with last step's direction: do they agree? (score from -1 to +1)
                self.lr = _lr_update(self.lr, cos, self.h_lr, 1e-5, 1e-1)  # bigger learning rate if they agree, smaller if opposite, kept between 0.00001 and 0.1
            if self.learn_b1:  # if beta1 adjustment is switched on
                self.b1 += self.h_b1 * self.lr * _dot(grads, d_b1)  # if a slightly bigger beta1 would have lowered the loss, increase it, otherwise decrease it; scaled by adjustment strength times learning rate
                self.b1 = float(np.clip(self.b1, 0.0, 0.999))  # keep beta1 between 0 and 0.999 so the direction memory keeps working
            if self.learn_b2:  # if beta2 adjustment is switched on
                self.b2 -= self.h_b2 * self.lr * _dot(grads, d_b2)  # same idea for beta2: move it in whichever direction would have lowered the loss (minus here only because of how d_b2 was saved)
                self.b2 = float(np.clip(self.b2, 0.9, 0.99999))  # keep beta2 between 0.9 and 0.99999 so the size memory stays stable


        # ---- 2. normal Adam step, saving dθ/dh for next time ----
        self.t += 1  # add 1 to the step counter
        c1, c2 = 1 - self.b1**self.t, 1 - self.b2**self.t  # bias-correction factors: the memories start at zero so they are too small early on; these scale them back up (big effect at first, fades towards no effect as steps go on)
        new_params, new_m, new_s = [], [], []  # empty lists for the updated weights, direction memory and size memory
        d_lr, d_b1, d_b2 = [], [], []  # empty lists for the sensitivities, saved for next step's setting adjustments
        for (W, b), (dW, db), (mW0, mb0), (sW0, sb0) in zip(params, grads, self.m, self.s):  # go through each layer: weights and biases, their gradients, old direction memory and old size memory
            mW = self.b1 * mW0 + (1 - self.b1) * dW  # new direction memory = 0.9 times old memory plus 0.1 times today's gradient (a running average that smooths out zig-zags)
            mb = self.b1 * mb0 + (1 - self.b1) * db  # same for the biases
            sW = self.b2 * sW0 + (1 - self.b2) * dW**2  # new size memory = 0.999 times old memory plus 0.001 times today's gradient squared (tracks how big gradients usually are)
            sb = self.b2 * sb0 + (1 - self.b2) * db**2  # same for the biases
            mW_hat, mb_hat = mW / c1, mb / c1  # bias correction: scale the direction memory back up to its true size
            sW_hat, sb_hat = sW / c2, sb / c2  # bias correction: scale the size memory back up to its true size
            rW, rb = np.sqrt(sW_hat), np.sqrt(sb_hat)  # square root of the size memory = typical gradient size in normal units
            uW, ub = mW_hat / (rW + self.eps), mb_hat / (rb + self.eps)  # Adam step direction = average direction divided by typical size, so every weight takes a similar-sized step; tiny number avoids dividing by zero

            W = W - self.lr * uW  # new weight = old weight minus learning rate times Adam direction; e.g. first step with gradient 2 -> direction 1 -> weight moves by 0.001
            b = b - self.lr * ub  # same update for the biases
            new_params.append((W, b))  # save this layer's updated weights and biases
            new_m.append((mW, mb))  # save the updated direction memory (uncorrected, correction is recalculated each step)
            new_s.append((sW, sb))  # save the updated size memory


            # sensitivities: how the weights would have moved if each setting had been slightly different (minus signs are handled in the adjustment rules above)
            d_lr.append((uW, ub))  # sensitivity to the learning rate: just the Adam direction, since a bigger learning rate moves further along it
            d_b1.append(((mW0 - dW) / (c1 * (rW + self.eps)),
                         (mb0 - db) / (c1 * (rb + self.eps))))  # sensitivity to beta1: old direction memory minus today's gradient, scaled like the Adam step (a bigger beta1 trusts the old memory more)
            d_b2.append((mW_hat * (sW0 - dW**2) / (c2 * 2 * (rW + self.eps) * (rW + self.eps)**2),
                         mb_hat * (sb0 - db**2) / (c2 * 2 * (rb + self.eps) * (rb + self.eps)**2)))  # sensitivity to beta2: old size memory minus today's squared gradient, passed through the "divide by square root of size" part of the step

        self.m, self.s = new_m, new_s  # replace the old memories with the updated ones
        self.prev_d = (d_lr, d_b1, d_b2)  # save the sensitivities for the next step's setting adjustments
        self.history["lr"].append(self.lr)  # log the learning rate used this step
        self.history["beta1"].append(self.b1)  # log beta1
        self.history["beta2"].append(self.b2)  # log beta2
        return new_params  # give back the updated weights and biases for every layer


class Lion:  # here we are creating a class for the Lion optimiser: it keeps momentum but uses only the sign (+1 or -1) of the direction, so every weight moves by exactly the learning rate
    def __init__(self, lr=1e-4, beta1=0.9, beta2=0.99, learn_lr=False, h_lr=0.02):  # setup that runs once; lr = step size (small, because every step is full-sized), beta1 = blend used to choose this step's direction, beta2 = slower blend used to update the memory, learn_lr and h_lr = whether and how strongly to adjust the learning rate
        self.lr, self.b1, self.b2 = lr, beta1, beta2  # save the learning rate and the two blends
        self.learn_lr, self.h_lr = learn_lr, h_lr  # save the learning-rate adjustment settings
        self.m = None  # momentum memory, created on the first step
        self.prev_sign = None  # empty slot for last step's signs, used to adjust the learning rate
        self.history = {"lr": []}  # log book recording the learning rate at every step

    def step(self, params, grads):  # one Lion training step; params = current weights and biases, grads = gradients from backprop
        if self.m is None:  # only true on the very first step
            self.m = []  # create the momentum memory as an empty list, one entry per layer
            for W, b in params:  # go through each layer
                self.m.append((np.zeros_like(W), np.zeros_like(b)))  # memory starts as zeros with the same shapes as the weights and biases
        if self.learn_lr and self.prev_sign is not None:  # only adjust the learning rate if switched on and there is a previous step
            cos = _cos(grads, self.prev_sign)  # compare the new gradient with last step's direction: do they agree?
            self.lr = _lr_update(self.lr, cos, self.h_lr, 1e-6, 1e-2)  # bigger learning rate if they agree, smaller if opposite, kept between 0.000001 and 0.01
        new_params, new_m, signs = [], [], []  # empty lists for the updated weights, memory and signs
        for (W, b), (dW, db), (mW, mb) in zip(params, grads, self.m):  # go through each layer: weights and biases, gradients and memory
            cW = self.b1 * mW + (1 - self.b1) * dW  # blend for this step's direction: 0.9 times memory plus 0.1 times today's gradient
            cb = self.b1 * mb + (1 - self.b1) * db  # same for the biases
            sW, sb = np.sign(cW), np.sign(cb)  # keep only the sign: plus 1 if positive, minus 1 if negative, 0 if exactly zero
            W = W - self.lr * sW  # every weight moves by exactly the learning rate, up or down; e.g. gradient 2 or 200 both give a step of 0.0001
            b = b - self.lr * sb  # same update for the biases
            mW = self.b2 * mW + (1 - self.b2) * dW  # update the memory afterwards with the slower blend: 0.99 times old plus 0.01 times today's gradient
            mb = self.b2 * mb + (1 - self.b2) * db  # same for the biases
            new_params.append((W, b))  # save the updated weights and biases
            new_m.append((mW, mb))  # save the updated memory
            signs.append((sW, sb))  # save this step's signs for the next learning-rate adjustment
        self.m = new_m  # replace the old memory with the updated one
        self.prev_sign = signs  # save the signs for next step
        self.history["lr"].append(self.lr)  # log the learning rate used this step
        return new_params  # give back the updated weights and biases for every layer


# lookup table: name -> optimiser class
# lets the training code choose an optimiser just by its name, e.g. opt = OPTIMIZERS["adam"](lr=0.001)
OPTIMIZERS = {
    "sgd":  SGD,   # name "sgd" -> the SGD optimiser
    "adam": Adam,  # name "adam" -> the Adam optimiser
    "lion": Lion,  # name "lion" -> the Lion optimiser
}

# ======================================================================
# Section 9
# ======================================================================
# ===================== Step 10a: training loop (with early stopping) =====================
def train(params, opt, X_tr, y_tr, X_val=None, y_val=None, act="relu",
          max_epochs=1000, batch_size=256, patience=20, min_delta=1e-6, seed=0):  # training loop: repeats forward, backward and optimiser steps until the network stops improving; X_tr and y_tr = training data, X_val and y_val = optional held-out data for checking, max_epochs = most full passes, batch_size = rows per update, patience = epochs to wait without improvement, min_delta = smallest improvement that counts
    rng = np.random.default_rng(seed)  # random number generator for shuffling; same seed gives the same shuffle every run
    n = len(X_tr)  # number of training rows
    history = {"train": [], "val": [], "lr": []}  # log book for training loss, validation loss and learning rate at every epoch, used for graphs
    use_val = X_val is not None and len(X_val) > 0  # true only if validation data was given and is not empty
    best_loss, best_params, best_epoch, wait = np.inf, params, 0, 0  # trackers for early stopping: best loss so far (starts at infinity), best weights, which epoch they came from, epochs waited without improvement

    for epoch in range(max_epochs):  # repeat up to max_epochs times, one full pass through the training data each time
        order = rng.permutation(n)  # shuffle the row numbers so the batches are mixed differently every epoch
        for start in range(0, n, batch_size):  # go through the shuffled rows one batch at a time (e.g. 256 rows)
            idx = order[start:start + batch_size]  # row numbers for this batch
            xb, yb = X_tr[idx], y_tr[idx]  # features and answers for this batch
            pred, cache = forward(xb, params, act)  # step 1: forward pass, make predictions
            grads = backward(pred, yb, params, cache, act)  # step 2: backward pass, work out how to fix every weight
            params = opt.step(params, grads)  # step 3: optimiser step, actually update the weights

        train_loss = mse(forward(X_tr, params, act)[0], y_tr)  # after the epoch, measure the loss on all the training data ([0] keeps only the predictions)
        history["train"].append(train_loss)  # log the training loss
        history["lr"].append(opt.lr)  # log the current learning rate

        # ---- early stopping: the data decides how many epochs ----
        watch = train_loss  # by default, watch the training loss
        if use_val:  # if validation data was given
            v = mse(forward(X_val, params, act)[0], y_val)  # measure the loss on the validation data (data the network never trained on)
            history["val"].append(v)  # log the validation loss
            if np.isfinite(v):  # only if it is a real number (not NaN or infinity)
                watch = v  # watch the validation loss instead, because it is the honest test

        if epoch == 0 or watch < best_loss - min_delta:  # on the first epoch, or if the loss beat the best so far by more than min_delta
            best_loss, best_params, best_epoch, wait = watch, params, epoch, 0  # save these as the best weights and reset the wait counter
        else:  # if there was no real improvement
            wait += 1  # count one more epoch without improvement
            if wait >= patience:  # if it has not improved for patience epochs in a row
                break  # stop training early to avoid overfitting

    history["best_epoch"] = best_epoch + 1  # record which epoch gave the best weights (plus 1 so it counts from 1, not 0)
    return best_params, history  # give back the best weights (not the last ones) and the log book

# ======================================================================
# Section 10
# ======================================================================
# ===================== Step 10b: walk-forward with warm start =====================
# honest test over time: train on the past, predict the next few weeks, move forward, repeat
# warm start: keep the trained network and optimiser and top them up with the newest weeks, instead of restarting from random each time
def walk_forward(act="relu", opt_name="adam", first=52, step=4,
                 epochs_first=120, epochs_warm=10, batch_size=16, seed=0,
                 hidden=(32, 16, 8), val_weeks=0, patience=900, opt_kwargs=None):  # first = first week to predict, step = weeks predicted each round, epochs_first and epochs_warm = training length for the first and later rounds, hidden = hidden layer sizes, val_weeks = newest weeks held back for checking (0 = none)
    if opt_kwargs is None:  # if no optimiser settings were given
        opt_kwargs = LEARN.get(opt_name, {})  # look up the settings for the chosen optimiser now (at call time), or use none
    T = X.shape[0]  # number of weeks (211)
    sizes = [X.shape[2], *hidden, 1]  # network plan: 8 inputs, the hidden layers, 1 output -> [8, 32, 16, 8, 1]
    params = init_params(sizes, seed, act)  # random starting weights, created once and improved all the way through
    opt = OPTIMIZERS[opt_name](**(opt_kwargs or {}))  # create the chosen optimiser once, so its memories also carry forward
    preds = np.full((T, X.shape[1]), np.nan)  # empty 211 x 50 grid for predictions; weeks never predicted stay empty (NaN)
    losses, best_epochs = [], []  # log of every epoch's training loss, and how many epochs each round used

    t = first  # start predicting from week 52 (after one year of training data)
    while t < T:  # keep going until the end of the data
        if t == first:  # first round...
            w0, epochs = 0, epochs_first  # ...train on the whole first year for many epochs
        else:  # later rounds...
            w0, epochs = t - step, epochs_warm  # ...train only on the newest weeks for a few epochs (a top-up)

        # time-ordered split: the last val_weeks of the window are used for checking (0 = use all weeks for training)
        v0 = t - val_weeks  # week where validation starts
        tr, va = slice(w0, v0), slice(v0, t)  # training weeks and validation weeks, in time order (validation must be smaller than step)
        m_tr, m_va = active[tr], active[va]  # masks marking which coins were actually trading in those weeks

        params, hist = train(params, opt,
                             X[tr][m_tr], y_rank[tr][m_tr],
                             X_val=X[va][m_va], y_val=y_rank[va][m_va],
                             act=act, max_epochs=epochs,
                             batch_size=batch_size, patience=patience, seed=seed)  # train on this window using only active coins, starting from the current weights and optimiser (warm start)
        losses += hist["train"]  # add this round's training losses to the full log
        best_epochs.append(hist["best_epoch"])  # record how many epochs early stopping chose this round

        for w in range(t, min(t + step, T)):  # for each of the next step weeks (without going past the end)
            preds[w] = forward(X[w], params, act)[0].ravel()  # predict scores for all 50 coins in week w, using only what was learned from earlier weeks

        t += step  # move the window forward
    walk_forward.opt = opt  # attach the optimiser to the function so other cells can inspect it (e.g. plot its learning rate)
    walk_forward.best_epochs = best_epochs  # attach the epoch log as well
    return preds, losses  # give back the out-of-sample predictions grid and the loss log

# ======================================================================
# Section 11
# ======================================================================
# ===================== Step 11: pick the top 10 each week =====================
# turns the predictions into decisions: each week, choose the 10 coins with the highest predicted scores
def pick_top10(preds, active, k=10):  # preds = grid of predicted scores (weeks x coins), active = grid of which coins were trading, k = how many coins to pick (10)
    picks = {}  # empty dictionary: week number -> positions of the 10 chosen coins
    for w in range(preds.shape[0]):  # go through every week
        if np.isnan(preds[w]).all():  # if every prediction this week is empty (the first 52 training-only weeks)...
            continue  # ...skip this week
        scores = np.where(active[w], preds[w], -np.inf)  # keep the score for active coins, set inactive coins to minus infinity so they can never be picked
        picks[w] = np.argsort(scores)[::-1][:k]  # sort coin positions from lowest to highest score, reverse to highest first, keep the top 10
    return picks  # give back the chosen coins for every predicted week

# ======================================================================
# Section 12
# ======================================================================
# ===================== Step 12: scoring =====================
# checks how the 10 picked coins actually did each week, compared with the whole market
def score_picks(picks, y, active, k=10):  # picks = chosen coins per week, y = real next-week returns (use raw returns, not ranks), active = which coins were trading, k = number picked
    rows = []  # empty list, one row of results per week
    for w, p in picks.items():  # go through every predicted week: w = week number, p = positions of the 10 picked coins
        top10 = y[w, p].mean()  # real average return of our 10 picks this week (equal money in each)
        market = y[w, active[w]].mean()  # real average return of all active coins this week (the benchmark)
        true_top = np.argsort(np.where(active[w], y[w], -np.inf))[::-1][:k]  # the real top 10 coins this week, using actual returns (inactive coins excluded)
        hits = len(set(p) & set(true_top))  # how many of the real top 10 we caught (0 to 10; about 2 is what random picking would get with 50 coins)
        rows.append({"week": w, "top10": top10, "market": market,
                     "excess": top10 - market, "hits": hits})  # save this week's results: our return, market return, our return minus market return, and hits
    return pd.DataFrame(rows)  # turn the rows into a table, one row per week

# ======================================================================
# Section 13
# ======================================================================
# ===================== Step 13: run all 12 combinations (learned hyperparameters ON) =====================
# runs the full walk-forward test for every activation and optimiser pair (4 x 3 = 12) and compares the results in one table

LEARN = {  # which hyperparameters each optimiser learns during training
    "sgd":  {"learn_lr": True},  # SGD learns its learning rate
    "adam": {"learn_lr": True, "learn_beta1": True, "learn_beta2": True},  # Adam learns its learning rate, beta1 and beta2
    "lion": {"learn_lr": True},  # Lion learns its learning rate
}

results, curves, hparams = [], {}, {}  # results = one summary row per combination, curves = loss logs for graphs, hparams = how the learned settings changed over time
for act in ACTIVATIONS:  # go through each activation function (relu, leaky_relu, tanh, sigmoid)
    for opt in OPTIMIZERS:  # and each optimiser (sgd, adam, lion): 12 runs in total
        preds, losses = walk_forward(act, opt, opt_kwargs=LEARN[opt])  # run the full walk-forward test for this pair with its learning settings
        s = score_picks(pick_top10(preds, active), y, active)  # pick the top 10 coins each week and score them against the real returns
        o = walk_forward.opt  # the optimiser used in this run, to see where its learned settings ended up
        results.append({"activation": act, "optimiser": opt,
                        "mean_excess":   s.excess.mean(),  # average weekly return above the market
                        "median_excess": s.excess.median(),  # middle weekly excess, less affected by extreme weeks
                        "win_rate":      (s.excess > 0).mean(),  # share of weeks the picks beat the market
                        "mean_hits":     s.hits.mean(),  # average number of the real top 10 caught (about 2 = random with 50 coins)
                        "final_lr":      o.lr})  # where the learned learning rate ended up
        curves[(act, opt)] = losses  # save the loss log for this pair, for graphs later
        hparams[(act, opt)] = o.history  # save how the learning rate (and beta1, beta2 for Adam) changed at every step

res = pd.DataFrame(results).sort_values("median_excess", ascending=False)  # turn the 12 rows into a table, sorted by median excess, best first
print(res.round(4).to_string(index=False))  # print the table rounded to 4 decimal places, without row numbers

# ======================================================================
# Section 14
# ======================================================================
# ===================== Step 14: baselines — Linear Regression & Random Forest =====================
# simpler standard models run through the same walk-forward test, to check whether the neural network is actually worth it
from sklearn.linear_model import LinearRegression  # ready-made linear regression (straight-line model) from scikit-learn
from sklearn.ensemble import RandomForestRegressor  # ready-made random forest (many decision trees that vote) from scikit-learn

def make_model(name, seed=0):  # creates a fresh model by name
    if name == "linear":  # if the name is "linear"...
        return LinearRegression()  # ...return a new linear regression model
    if name == "random_forest":  # if the name is "random_forest"...
        return RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=50,
                                     max_features="sqrt", n_jobs=-1, random_state=seed)  # ...300 trees, each at most 6 questions deep, at least 50 rows per final group, 2-3 random features per split, all CPU cores, repeatable
    raise ValueError(name)  # any other name is a mistake, so stop with an error showing it

def walk_forward_sklearn(model_name, first=52, step=4, window="expanding", seed=0):  # same walk-forward test as the network, for the baseline models; window = "expanding" (all history) or rolling (last 52 weeks)
    T = X.shape[0]  # number of weeks (211)
    preds = np.full((T, X.shape[1]), np.nan)  # empty 211 x 50 grid for predictions

    t = first  # start predicting from week 52
    while t < T:  # keep going until the end of the data
        w0 = 0 if window == "expanding" else max(0, t - first)  # training starts at week 0 (all history) or 52 weeks back (rolling window)
        weeks = slice(w0, t)  # training weeks, up to but not including week t (no look-ahead)
        m = active[weeks]  # mask of which coins were trading in those weeks
        model = make_model(model_name, seed)  # brand-new model every round (no warm start, unlike the network)
        model.fit(X[weeks][m], y_rank[weeks][m])  # train on active coins only, with the same features and target as the network, for a fair comparison

        for w in range(t, min(t + step, T)):  # for each of the next 4 weeks
            preds[w] = model.predict(X[w])  # predict scores for all 50 coins in week w

        t += step  # move the window forward
    return preds  # give back the predictions grid

# ---- run both and add them to the same results table ----
results = [r for r in results if r["activation"] != "-"]  # remove any old baseline rows first, so re-running this cell does not create duplicates
for name in ["linear", "random_forest"]:  # run each baseline
    preds = walk_forward_sklearn(name)  # walk-forward predictions for this baseline
    s = score_picks(pick_top10(preds, active), y, active)  # pick the top 10 coins each week and score them against real returns
    results.append({"activation": "-", "optimiser": name,  # "-" because activation does not apply to these models
                    "mean_excess":   s.excess.mean(),  # average weekly return above the market
                    "median_excess": s.excess.median(),  # middle weekly excess
                    "win_rate":      (s.excess > 0).mean(),  # share of weeks the picks beat the market
                    "mean_hits":     s.hits.mean()})  # average number of the real top 10 caught (about 2 = random with 50 coins)

res = pd.DataFrame(results).sort_values("median_excess", ascending=False)  # rebuild the full table (12 network runs + 2 baselines), best first
print(res.round(4).to_string(index=False))  # print it rounded to 4 decimal places, without row numbers

# ======================================================================
# Save the final comparison table
# ======================================================================
os.makedirs("results", exist_ok=True)
res.round(6).to_csv("results/results.csv", index=False)
print("\nSaved results/results.csv")
