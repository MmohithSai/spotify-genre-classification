"""EDA on maharshipandya/-spotify-tracks-dataset. Run: python eda.py"""
import kagglehub, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path

pd.set_option("display.width", 200, "display.max_columns", 50)
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

df = pd.read_csv(Path(kagglehub.dataset_download("maharshipandya/-spotify-tracks-dataset")) / "dataset.csv",
                 index_col=0)

AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
NUM = ["popularity", "duration_ms"] + AUDIO

def h(t): print(f"\n{'='*70}\n{t}\n{'='*70}")

# ---------- 1. structure & integrity ----------
h("1. SHAPE / DTYPES / MISSING")
print(f"rows={len(df):,}  cols={df.shape[1]}  mem={df.memory_usage(deep=True).sum()/1e6:.1f} MB")
print(df.dtypes.to_string())
miss = df.isna().sum()
print("\nmissing:", miss[miss > 0].to_dict() or "none")
print("\nnunique:\n", df.nunique().to_string())

h("2. DUPLICATES")
print(f"fully identical rows      : {df.duplicated().sum():,}")
print(f"duplicate track_id        : {df.track_id.duplicated().sum():,} "
      f"({df.track_id.nunique():,} unique of {len(df):,})")
dup_ex = df[df.duplicated('track_id', keep=False)].sort_values('track_id')
print(f"tracks in >1 genre        : {(df.groupby('track_id').track_genre.nunique() > 1).sum():,}")
key_cols = ['track_name', 'artists', 'album_name', 'track_genre']
print(f"dup on {key_cols}: {df.duplicated(key_cols).sum():,}")
print("\nexample multi-genre track:")
print(dup_ex.head(4)[['track_id', 'track_name', 'artists', 'track_genre', 'popularity']].to_string(index=False))

h("3. DATA-QUALITY FLAGS")
flags = {
    "duration_ms == 0": (df.duration_ms == 0).sum(),
    "duration < 30s": (df.duration_ms < 30_000).sum(),
    "duration > 10min": (df.duration_ms > 600_000).sum(),
    "tempo == 0": (df.tempo == 0).sum(),
    "time_signature not in 3/4/5": (~df.time_signature.isin([3, 4, 5])).sum(),
    "loudness > 0 dB": (df.loudness > 0).sum(),
    "popularity == 0": (df.popularity == 0).sum(),
}
for k, v in flags.items():
    print(f"{k:<30} {v:>7,}  ({v/len(df)*100:5.2f}%)")

# ---------- 4. numeric summary ----------
h("4. NUMERIC SUMMARY")
desc = df[NUM].describe(percentiles=[.01, .25, .5, .75, .99]).T
desc["skew"] = df[NUM].skew()
print(desc.round(3).to_string())

h("5. CATEGORICAL / DISCRETE")
print(f"genres: {df.track_genre.nunique()}  -> tracks per genre: "
      f"{df.track_genre.value_counts().unique()}")
print(f"\nexplicit: {df.explicit.mean()*100:.1f}% True")
print(f"mode (1=major): {df['mode'].mean()*100:.1f}% major")
print("\ntime_signature:\n", df.time_signature.value_counts().to_string())
print("\ntop 10 artists by track count:\n",
      df.artists.str.split(';').explode().value_counts().head(10).to_string())

# ---------- 6. popularity ----------
h("6. POPULARITY")
print(df.popularity.describe().round(2).to_string())
print(f"\nzero-popularity tracks: {(df.popularity == 0).sum():,} "
      f"({(df.popularity == 0).mean()*100:.1f}%)")
g = df.groupby("track_genre").popularity.agg(["mean", "median", "std"]).sort_values("mean")
print("\ntop 10 genres by mean popularity:\n", g.tail(10)[::-1].round(2).to_string())
print("\nbottom 10:\n", g.head(10).round(2).to_string())

h("7. CORRELATIONS (numeric vs numeric)")
corr = df[NUM].corr()
print(corr.round(2).to_string())
pairs = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
         .sort_values(key=abs, ascending=False))
print("\nstrongest pairs:\n", pairs.head(8).round(3).to_string())
print("\ncorrelation with popularity:\n",
      corr.popularity.drop("popularity").sort_values(key=abs, ascending=False).round(3).to_string())

h("8. POPULARITY vs FEATURE DECILES (non-linear check)")
for c in ["duration_ms", "instrumentalness", "energy", "acousticness", "loudness"]:
    q = pd.qcut(df[c], 10, duplicates="drop")
    print(f"\n{c}:\n", df.groupby(q, observed=True).popularity.mean().round(2).to_string())

h("9. EXPLICIT / MODE EFFECT")
print(df.groupby("explicit")[["popularity", "danceability", "energy", "speechiness"]].mean().round(3).to_string())
print("\nby mode:\n", df.groupby("mode")[["popularity", "valence", "energy"]].mean().round(3).to_string())

# ---------- plots ----------
h("10. WRITING FIGURES")
fig, ax = plt.subplots(3, 4, figsize=(20, 11))
for a, c in zip(ax.ravel(), NUM + ["key"]):
    sns.histplot(df[c], bins=50, ax=a, color="#1DB954"); a.set_title(c); a.set_xlabel("")
ax.ravel()[-1].axis("off")
fig.suptitle("Distributions", fontsize=15); fig.tight_layout(); fig.savefig(FIG/"01_distributions.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 8})
ax.set_title("Correlation matrix"); fig.tight_layout(); fig.savefig(FIG/"02_correlation.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(18, 9))
for a, s, t in zip(ax, [g.tail(20), g.head(20)], ["Top 20 genres by mean popularity", "Bottom 20"]):
    sns.barplot(x=s["mean"], y=s.index, ax=a, color="#1DB954"); a.set_title(t); a.set_xlabel("mean popularity")
fig.tight_layout(); fig.savefig(FIG/"03_genre_popularity.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=df, x="popularity", y=pd.qcut(df.energy, 10).astype(str), ax=ax, color="#1DB954")
ax.set_title("Popularity by energy decile"); fig.tight_layout(); fig.savefig(FIG/"04_pop_by_energy.png", dpi=110); plt.close(fig)

prof = df.groupby("track_genre")[AUDIO[:8]].mean()
prof = (prof - prof.mean()) / prof.std()
pick = list(g.tail(8).index) + list(g.head(8).index)
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(prof.loc[pick], cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, annot_kws={"size": 7})
ax.set_title("Audio profile (z-scored) — 8 most vs 8 least popular genres")
fig.tight_layout(); fig.savefig(FIG/"05_genre_profiles.png", dpi=110); plt.close(fig)

print(f"saved {len(list(FIG.glob('*.png')))} figures to {FIG.resolve()}")

if __name__ == "__main__":
    assert len(df) == 114_000 and df.track_genre.nunique() == 114, "dataset shape changed"
    assert corr.loc["energy", "loudness"] > 0.5, "expected energy~loudness correlation"
