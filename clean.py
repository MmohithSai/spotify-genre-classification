"""Clean the Spotify tracks dataset -> clean.parquet. Run: python clean.py

Fixes the three blocking issues found in eda.py:
  - 450 fully identical rows
  - 24,259 duplicate track_ids (same track sampled under multiple genres)
  - sentinel values masquerading as data (popularity/tempo/time_signature/duration == 0)
"""
import kagglehub, pandas as pd, numpy as np
from pathlib import Path

OUT = Path("clean.parquet")
SENTINELS = ["popularity", "tempo", "time_signature", "duration_ms"]  # 0 means "unknown", not zero

raw = pd.read_csv(Path(kagglehub.dataset_download("maharshipandya/-spotify-tracks-dataset")) / "dataset.csv",
                  index_col=0)
print(f"raw                          {len(raw):>7,}")

df = raw.drop_duplicates().copy()
print(f"- identical rows             {len(df):>7,}  (-{len(raw)-len(df):,})")

# 0 is the API's "couldn't determine" value in these four columns, not a measurement.
df[SENTINELS] = df[SENTINELS].replace(0, np.nan)
print("  sentinels -> NaN          ", {c: int(df[c].isna().sum()) for c in SENTINELS})

# One row per track. Genre becomes multi-label: 16,299 tracks carry more than one.
# Audio features are byte-identical across a track's rows; popularity can drift between scrapes.
spread = df.groupby("track_id").popularity.nunique(dropna=True)
print(f"  tracks w/ conflicting popularity: {(spread > 1).sum():,} -> taking max")

g = df.sort_values("track_genre").groupby("track_id", sort=False)
df = g.first()
df["popularity"] = g.popularity.max()
df["genres"] = g.track_genre.agg(lambda s: ";".join(sorted(set(s))))
df["n_genres"] = df.genres.str.count(";") + 1
df = df.drop(columns="track_genre").reset_index()
print(f"- track_id dupes             {len(df):>7,}")

# Same recording re-released under a new id — identical audio, so it leaks across a split.
df = df.drop_duplicates(["track_name", "artists", "album_name"])
print(f"- re-releases                {len(df):>7,}")

# Derived features: tame the skew, stop pretending key is ordinal (it's a 12-point circle).
df["log_duration"] = np.log1p(df.duration_ms)
df["key_sin"] = np.sin(2 * np.pi * df.key / 12)
df["key_cos"] = np.cos(2 * np.pi * df.key / 12)
df["n_artists"] = df.artists.fillna("").str.count(";") + 1

df.to_parquet(OUT, index=False)
print(f"\nwrote {OUT} — {len(df):,} tracks x {df.shape[1]} cols "
      f"({df.n_genres.eq(1).sum():,} single-genre, {df.n_genres.gt(1).sum():,} multi-genre)")
print(f"popularity now {df.popularity.isna().mean()*100:.1f}% NaN (was 14.1% silent zeros)")

if __name__ == "__main__":
    assert not df.track_id.duplicated().any(), "track_id still duplicated"
    assert not (df[SENTINELS] == 0).any().any(), "sentinel zeros survived"
    assert df.n_genres.between(1, 9).all(), "genre collapse broke"
    assert df.key_sin.notna().all() and df.log_duration.notna().sum() == df.duration_ms.notna().sum()
