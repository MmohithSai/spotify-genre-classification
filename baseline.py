"""Genre-classification baseline on clean.parquet. Run: python clean.py && python baseline.py

Trains on the 73,167 unambiguously single-genre tracks; the multi-genre tracks are held out
as a separate honesty check (does the prediction land in *any* of the track's genres?).
"""
import pandas as pd, numpy as np, time
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score, confusion_matrix

# energy is left in despite r=0.76 with loudness: it costs the trees nothing, and the
# imputer+scaler in front of the linear model absorbs it. Drop it if you go OLS.
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
            "liveness", "valence", "tempo", "log_duration", "key_sin", "key_cos",
            "time_signature", "mode", "explicit", "n_artists"]

df = pd.read_parquet("clean.parquet")
single, multi = df[df.n_genres == 1].copy(), df[df.n_genres > 1].copy()
single["genre"] = single.genres
print(f"{len(single):,} single-genre tracks, {single.genre.nunique()} genres "
      f"({single.genre.value_counts().min()}-{single.genre.value_counts().max()} per genre)")

X, y = single[FEATURES], single.genre
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=0)
print(f"train {len(Xtr):,} / test {len(Xte):,}\n")

models = {
    "chance (stratified)": DummyClassifier(strategy="stratified", random_state=0),
    "logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         LogisticRegression(max_iter=1000, n_jobs=-1)),
    "gradient boosting":   HistGradientBoostingClassifier(random_state=0),  # handles NaN natively
}
fitted = {}
print(f"{'model':<22}{'acc':>8}{'top-3':>8}{'macro F1':>10}{'fit (s)':>9}")
for name, m in models.items():
    t = time.time(); m.fit(Xtr, ytr); dt = time.time() - t
    p = m.predict(Xte)
    top3 = top_k_accuracy_score(yte, m.predict_proba(Xte), k=3, labels=m.classes_)
    print(f"{name:<22}{accuracy_score(yte, p):>8.3f}{top3:>8.3f}"
          f"{f1_score(yte, p, average='macro'):>10.3f}{dt:>9.1f}")
    fitted[name] = m

best = fitted["gradient boosting"]
pred = best.predict(Xte)

print("\nmost-confused genre pairs (both directions summed):")
labels = best.classes_
cm = confusion_matrix(yte, pred, labels=labels)
np.fill_diagonal(cm, 0)
sym = np.triu(cm + cm.T, 1)
for i, j in zip(*np.unravel_index(np.argsort(sym, axis=None)[-12:][::-1], sym.shape)):
    print(f"  {labels[i]:>16} <-> {labels[j]:<16} {sym[i, j]:>4}")

per = pd.Series(f1_score(yte, pred, average=None, labels=labels), index=labels).sort_values()
print("\nbest genres (F1):\n", per.tail(8)[::-1].round(3).to_string())
print("\nworst genres (F1):\n", per.head(8).round(3).to_string())

# Held-out honesty check: a multi-genre track has no single right answer, so score
# "did we name one of its genres?" instead of exact match.
mp = best.predict(multi[FEATURES])
hit = [p in set(g.split(";")) for p, g in zip(mp, multi.genres)]
print(f"\nmulti-genre tracks ({len(multi):,}): prediction is one of the track's genres "
      f"{np.mean(hit)*100:.1f}% of the time (mean {multi.n_genres.mean():.1f} labels each)")

if __name__ == "__main__":
    assert accuracy_score(yte, pred) > 0.15, "gradient boosting below sanity floor"
    assert accuracy_score(yte, models["chance (stratified)"].predict(Xte)) < 0.05, "chance too high"
