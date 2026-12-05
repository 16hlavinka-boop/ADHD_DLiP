
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
import matplotlib.pyplot as plt
# importing the data into python envirnonment
X = np.load("data/prepared/X.npy", mmap_mode="r")
trials = pq.read_table(
    "data/prepared/trials.parquet",
    columns=["signal_row", "subject_id", "adhd_label"],
)
rows = trials["signal_row"].to_numpy()
y = trials["adhd_label"].to_numpy()
trace = X[rows[0]]




#checking + dealing with missing values
rows = trials["signal_row"].to_numpy()
Xs = np.asarray(X[rows])   

#how are missing values encoded? (NaN, 0, negative values)
nan_mask  = np.isnan(Xs)
zero_mask = (Xs == 0)
neg_mask  = (Xs < 0)
print("NaN:", nan_mask.mean(), " zero:", zero_mask.mean(), " negative:", neg_mask.mean())
print("quantiles of valid values:", np.nanquantile(Xs[~zero_mask], [0, .001, .01, .5, .99, .999, 1]))
#missing values are NaN, so we can use np.nanmean and np.nanstd to compute per-trial mean and std
# per-trial missing fraction
bad = np.isnan(Xs)
frac = bad.mean(axis=1)


def run_lengths(b):
    d = np.diff(np.r_[0, b.astype(int), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


print(pd.Series(frac).describe(percentiles=[.5, .75, .9, .95, .99]))

print("fully missing trials:", (frac == 1).sum(), " >50% missing:", (frac > .5).sum())

gaps = np.concatenate([run_lengths(b) for b in bad])
print(pd.Series(gaps).describe(percentiles=[.5, .75, .9, .95, .99]))

# are traces already standardized per trial?
m, s = np.nanmean(Xs, axis=1), np.nanstd(Xs, axis=1)
print("per-trial mean:", pd.Series(m).describe()[["mean", "std", "min", "max"]].values)
print("per-trial std: ", pd.Series(s).describe()[["mean", "std", "min", "max"]].values)




# visualiazations for missing values,gaps and normalization


fig, ax = plt.subplots(1, 3, figsize=(15, 4))

# 1. missing fraction per trial
ax[0].hist(frac, bins=50)
ax[0].set(title="Missing fraction per trial", xlabel="fraction NaN", ylabel="n trials")

# 2. gap lengths (log-log makes the short/long modes visible)
ax[1].hist(gaps, bins=np.logspace(0, np.log10(8000), 50))
ax[1].set(xscale="log", yscale="log", title="Gap lengths",
          xlabel="gap length (samples)", ylabel="n gaps")

# 3. per-trial mean and std (are traces already standardized?)
ax[2].scatter(m, s, s=3, alpha=.3)
ax[2].set(title="Per-trial mean vs std", xlabel="mean", ylabel="std")

plt.tight_layout(); plt.show();plt.savefig("plot.png", dpi=150, bbox_inches="tight")

