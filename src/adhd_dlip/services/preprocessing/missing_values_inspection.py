
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
import matplotlib.pyplot as plt
# importing the data into python envirnonment
X2 = np.load("data/prepared/X2.npy", mmap_mode="r")
trials2 = pq.read_table(
    "data/prepared/trials2.parquet",
    columns=["signal_row", "subject_id", "adhd_label"],
)
rows2 = trials2["signal_row"].to_numpy()
y2 = trials2["adhd_label"].to_numpy()
trace2 = X2[rows2[0]]




#checking + dealing with missing values
X2s = np.asarray(X2[rows2])

#how are missing values encoded? (NaN, 0, negative values)
nan_mask  = np.isnan(X2s)
zero_mask = (X2s == 0)
neg_mask  = (X2s < 0)
print("NaN:", nan_mask.mean(), " zero:", zero_mask.mean(), " negative:", neg_mask.mean())
print("quantiles of valid values:", np.nanquantile(X2s[~zero_mask], [0, .001, .01, .5, .99, .999, 1]))
#missing values are NaN, so we can use np.nanmean and np.nanstd to compute per-trial mean and std
# per-trial missing fraction
bad = np.isnan(X2s)
frac = bad.mean(axis=1)


def run_lengths(b):
    d = np.diff(np.r_[0, b.astype(int), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


print(pd.Series(frac).describe(percentiles=[.5, .75, .9, .95, .99]))

print("fully missing trials:", (frac == 1).sum(), " >50% missing:", (frac > .5).sum())

gaps = np.concatenate([run_lengths(b) for b in bad])
print(pd.Series(gaps).describe(percentiles=[.5, .75, .9, .95, .99]))

# are traces already standardized per trial?
m, s = np.nanmean(X2s, axis=1), np.nanstd(X2s, axis=1)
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



#looking at gaps, blinks or just loss of tracking? (blink-sized gaps are < 500 samples, long gaps are > 500 samples)
df = pd.DataFrame(
    {"subject_id": trials2["subject_id"].to_numpy(), "adhd_label": y2}
)
bad = np.isnan(X2s)                                   # X2s = X2[rows2], rows2 follow trials2 order
df["frac"] = bad.mean(axis=1)
df["fully_missing"] = df["frac"] == 1

# sanity check: should be one label per subject
print(df.groupby("subject_id")["adhd_label"].nunique().max())   # should be 1

# split missing samples into blink-sized vs long gaps
def run_lengths(b):
    d = np.diff(np.r_[0, b.astype(int), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)

def gap_stats(b, cut=500):
    g = run_lengths(b) #  lengths of every NaN run in this trial
    return pd.Series({"n_gaps": len(g),
                      "short_samples": g[g <= cut].sum(),     # blink-sized  NaN samples in gaps of 500 ms or less
                      "long_samples":  g[g > cut].sum()})     # tracking loss / looking away longer than 500ms

gs = pd.DataFrame([gap_stats(b) for b in bad], index=df.index)
df = pd.concat([df, gs], axis=1)

ok = df[~df.fully_missing]                            # exclude fully missing trials
#blink_frac = fraction of samples in blink-sized gaps, long_frac = fraction of samples in long gaps 
subj = (ok.groupby("subject_id")
          .agg(label=("adhd_label", "first"),
               frac=("frac", "mean"),
               blink_frac=("short_samples", lambda s: s.mean() / 8000),
               long_frac=("long_samples",  lambda s: s.mean() / 8000),
               gaps_per_trial=("n_gaps", "mean"),
               n_trials=("frac", "size")))
subj["pct_trials_fully_missing"] = df.groupby("subject_id")["fully_missing"].mean()

print(subj.groupby("label").agg(["mean", "median"]).T)

from scipy import stats

for col in ["frac", "blink_frac", "long_frac", "gaps_per_trial", "pct_trials_fully_missing"]:
    a = subj.loc[subj.label == 1, col]; b = subj.loc[subj.label == 0, col]
    u, p = stats.mannwhitneyu(a, b)
    auc = u / (len(a) * len(b))                       # P(ADHD subject > control subject)
    print(f"{col:26s} ADHD {a.median():.3f}  ctrl {b.median():.3f}  p={p:.3f}  AUC={auc:.2f}")

import seaborn as sns
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a_, col in zip(ax, ["frac", "blink_frac", "long_frac"]):
    sns.boxplot(data=subj, x="label", y=col, ax=a_, showfliers=False)
    sns.stripplot(data=subj, x="label", y=col, ax=a_, color="k", size=3, alpha=.6)
plt.tight_layout(); plt.show()