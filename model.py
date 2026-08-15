"""Genre model on clean.parquet -> model_report.txt + model.joblib. Run: python clean.py && python model.py

Three things baseline.py doesn't do:
  - uses artists/track_name/album_name (the strongest signal in the file, previously unread)
  - scores an artist-grouped split too, because a TF-IDF-on-artists model can score high by
    memorising an artist->genre lookup instead of learning anything about music
  - scores at genre-family level, because chicago-house vs detroit-techno is a labelling
    argument, not a modelling failure

Runtime ~12 min, most of it the sparse logistic regression.
"""
import pandas as pd, numpy as np, time, joblib
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score

# baseline.py's 16, plus popularity (pop-film averages 59, iranian 2.2 -- that's genre signal,
# it was only ever weak against its *original* regression target) and a flag for its missingness,
# which is itself genre-correlated after clean.py's sentinel recode (jazz 68% NaN, three genres 0%).
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
            "liveness", "valence", "tempo", "log_duration", "key_sin", "key_cos",
            "time_signature", "mode", "explicit", "n_artists"]
AUDIO = FEATURES + ["popularity", "popularity_missing"]
TEXT_COLS = ["artists", "track_name", "album_name"]

FAMILIES = {
    "metal":      "black-metal death-metal grindcore heavy-metal metal metalcore hardcore industrial goth grunge",
    "rock":       "alt-rock alternative hard-rock indie indie-pop psych-rock punk punk-rock rock rock-n-roll"
                  " rockabilly power-pop emo british garage guitar",
    "electronic": "breakbeat chicago-house club dance deep-house detroit-techno drum-and-bass dub dubstep edm"
                  " electro electronic hardstyle house idm minimal-techno progressive-house techno trance"
                  " trip-hop disco",
    "pop":        "pop synth-pop party happy sad chill romance",
    "hiphop-rnb": "hip-hop r-n-b soul funk groove gospel dancehall reggae ska",
    "latin":      "latin latino reggaeton salsa tango spanish brazil forro mpb pagode samba sertanejo",
    "asian-pop":  "cantopop mandopop j-dance j-idol j-pop j-rock k-pop anime malay",
    "world":      "afrobeat french german indian iranian swedish turkish world-music",
    "roots":      "acoustic bluegrass blues country folk honky-tonk jazz singer-songwriter songwriter",
    "classical":  "classical opera piano new-age ambient",
    "functional": "comedy children kids disney show-tunes sleep study pop-film",
}
GENRE2FAM = {g: fam for fam, gs in FAMILIES.items() for g in gs.split()}


def _tfidf(**kw):
    # Stock sklearn only, no custom callables: a FunctionTransformer wrapping a local function
    # pickles as `__main__.<fn>` and model.joblib then fails to load from any other script.
    # NaN text is filled at the data boundary instead (load below, and predict_top3).
    return TfidfVectorizer(min_df=2, **kw)


def make_prep(text):
    """ColumnTransformer over the raw DataFrame, so model.joblib needs no separate feature code."""
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    if not text:
        return ColumnTransformer([("num", num, AUDIO)])
    # default token_pattern splits the ';'-joined artist field and drops 1-char tokens for free.
    # ponytail: word tokens, so two artists sharing a surname collide. Char n-grams if that bites.
    return ColumnTransformer([
        ("num", num, AUDIO),
        ("art", _tfidf(), "artists"),
        ("trk", _tfidf(sublinear_tf=True), "track_name"),
        ("alb", _tfidf(sublinear_tf=True), "album_name"),
    ])

# ---------------------------------------------------------------- data

df = pd.read_parquet("clean.parquet")
df["popularity_missing"] = df.popularity.isna()
df[TEXT_COLS] = df[TEXT_COLS].fillna("")  # exactly one row, but TfidfVectorizer won't take NaN
single, multi = df[df.n_genres == 1].copy(), df[df.n_genres > 1].copy()
single["genre"] = single.genres
single["artist0"] = single.artists.fillna("").str.split(";").str[0]

print(f"{len(single):,} single-genre tracks, {single.genre.nunique()} genres, "
      f"{single.artist0.nunique():,} primary artists  |  {len(multi):,} multi-genre held out")

# random split: identical args to baseline.py so every number below is directly comparable.
tr_r, te_r = train_test_split(single, test_size=.2, stratify=single.genre, random_state=0)
# grouped split: no artist appears on both sides. This is the "works on a new artist" number.
gi, gj = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=0)
              .split(single, groups=single.artist0))
tr_g, te_g = single.iloc[gi], single.iloc[gj]
SPLITS = {"random": (tr_r, te_r), "by-artist": (tr_g, te_g)}
print(f"random    train {len(tr_r):,} / test {len(te_r):,}")
print(f"by-artist train {len(tr_g):,} / test {len(te_g):,}\n")

# ---------------------------------------------------------------- scoring


def evaluate(model, te, dt):
    """acc / top-3 / macro F1 at genre level, then the same collapsed to families."""
    labels = model.classes_
    te = te[te.genre.isin(labels)]  # grouped split isn't stratified; a genre could miss train
    y, p = te.genre, model.predict(te)
    yf, pf = y.map(GENRE2FAM), pd.Series(p, index=y.index).map(GENRE2FAM)
    return dict(
        acc=accuracy_score(y, p),
        top3=top_k_accuracy_score(y, model.predict_proba(te), k=3, labels=labels),
        f1=f1_score(y, p, average="macro", labels=labels, zero_division=0),
        fam_acc=accuracy_score(yf, pf),
        fam_f1=f1_score(yf, pf, average="macro", zero_division=0),
        fit=dt, y=y, p=p, labels=labels,
    )


def fit_eval(name, split, make_model):
    tr, te = SPLITS[split]
    t = time.time()
    m = make_model().fit(tr, tr.genre)
    r = evaluate(m, te, time.time() - t)
    print(f"{name:<28}{split:<11}{r['acc']:>7.3f}{r['top3']:>8.3f}{r['f1']:>10.3f}"
          f"{r['fam_acc']:>11.3f}{r['fam_f1']:>10.3f}{r['fit']:>9.1f}")
    return m, r


CANDIDATES = {
    "chance (stratified)": lambda: make_pipeline(make_prep(False), DummyClassifier(strategy="stratified", random_state=0)),
    "audio: gradient boosting": lambda: Pipeline([("p", ColumnTransformer([("num", "passthrough", AUDIO)])),
                                                  ("m", HistGradientBoostingClassifier(random_state=0))]),
    "audio: logistic regression": lambda: make_pipeline(make_prep(False), LogisticRegression(max_iter=1000, n_jobs=-1)),
    "audio+text: logistic reg.": lambda: make_pipeline(make_prep(True), LogisticRegression(max_iter=300, n_jobs=-1)),
}

print("=" * 82)
print("MODEL COMPARISON   (fam_* = the same predictions scored against 11 genre families)")
print("=" * 82)
print(f"{'model':<28}{'split':<11}{'acc':>7}{'top-3':>8}{'macro F1':>10}{'fam acc':>11}{'fam F1':>10}{'fit (s)':>9}")
res = {}
for name, mk in CANDIDATES.items():
    for split in SPLITS:
        res[name, split] = fit_eval(name, split, mk)
    print()

# ---------------------------------------------------------------- light tuning

# The text model wins by a mile; tune only that one, and only on a validation slice carved out
# of train -- the test set stays untouched so the headline number keeps meaning something.
# 2 knobs, 4 fits. Full RandomizedSearchCV would be 60 fits x ~100 s for maybe a point.
print("=" * 82)
print("TUNING  audio+text logistic regression (validation slice of the random split)")
print("=" * 82)
sub_tr, sub_val = train_test_split(tr_r, test_size=.2, stratify=tr_r.genre, random_state=1)
best_cfg, best_f1 = None, -1
for C in (1.0, 10.0):
    for cw in (None, "balanced"):
        t = time.time()
        m = make_pipeline(make_prep(True), LogisticRegression(C=C, class_weight=cw, max_iter=300, n_jobs=-1))
        m.fit(sub_tr, sub_tr.genre)
        pv = m.predict(sub_val)
        f1 = f1_score(sub_val.genre, pv, average="macro", labels=m.classes_, zero_division=0)
        print(f"  C={C:<6} class_weight={str(cw):<10} val acc {accuracy_score(sub_val.genre, pv):.3f} "
              f" val macro F1 {f1:.3f}  ({time.time()-t:.0f}s)")
        if f1 > best_f1:
            best_cfg, best_f1 = (C, cw), f1
print(f"  -> C={best_cfg[0]}, class_weight={best_cfg[1]}\n")


def make_best():
    return make_pipeline(make_prep(True),
                         LogisticRegression(C=best_cfg[0], class_weight=best_cfg[1], max_iter=300, n_jobs=-1))


print("=" * 82)
print("TUNED MODEL")
print("=" * 82)
print(f"{'model':<28}{'split':<11}{'acc':>7}{'top-3':>8}{'macro F1':>10}{'fam acc':>11}{'fam F1':>10}{'fit (s)':>9}")
tuned = {s: fit_eval("audio+text: tuned", s, make_best) for s in SPLITS}
print()

# ---------------------------------------------------------------- where it fails

best, r = tuned["random"]
_, rg = tuned["by-artist"]
gap = r["acc"] - rg["acc"]
print("=" * 82)
print("HOW MUCH OF THIS IS JUST KNOWING THE ARTIST")
print("=" * 82)
print(f"random split {r['acc']:.3f} vs unseen-artist split {rg['acc']:.3f} -- a {gap:.3f} drop.")
print(f"audio alone manages {res['audio: gradient boosting', 'by-artist'][1]['acc']:.3f} on the same "
      f"unseen artists, so the text features are still worth "
      f"{rg['acc'] - res['audio: gradient boosting', 'by-artist'][1]['acc']:+.3f} on genuinely new artists.\n")

labels, y, p = r["labels"], r["y"], r["p"]
cm = confusion_matrix(y, p, labels=labels)
np.fill_diagonal(cm, 0)
sym = np.triu(cm + cm.T, 1)
print("most-confused genre pairs (both directions summed):")
for i, j in zip(*np.unravel_index(np.argsort(sym, axis=None)[-12:][::-1], sym.shape)):
    same = "  (same family)" if GENRE2FAM[labels[i]] == GENRE2FAM[labels[j]] else ""
    print(f"  {labels[i]:>16} <-> {labels[j]:<16} {sym[i, j]:>4}{same}")

within = sum(GENRE2FAM[a] == GENRE2FAM[b] for a, b in zip(y, p) if a != b)
print(f"\n{within:,} of {(y != p).sum():,} errors ({within/max((y != p).sum(), 1)*100:.0f}%) "
      f"stay inside the right family -- i.e. mostly disagreements about the label, not the music.")

fam = pd.Series(f1_score(y.map(GENRE2FAM), pd.Series(p, index=y.index).map(GENRE2FAM),
                         average=None, labels=sorted(FAMILIES)), index=sorted(FAMILIES))
print("\nper-family F1:\n", fam.sort_values(ascending=False).round(3).to_string())

per = pd.Series(f1_score(y, p, average=None, labels=labels, zero_division=0), index=labels).sort_values()
print("\nbest genres (F1):\n", per.tail(8)[::-1].round(3).to_string())
print("\nworst genres (F1):\n", per.head(8).round(3).to_string())

# Same honesty check baseline.py runs: a multi-genre track has no single right answer, so ask
# "did we name one of its genres?" instead of demanding an exact match.
mp = best.predict(multi)
hit = np.mean([q in set(g.split(";")) for q, g in zip(mp, multi.genres)])
fam_hit = np.mean([GENRE2FAM[q] in {GENRE2FAM[x] for x in g.split(";")} for q, g in zip(mp, multi.genres)])
print(f"\nmulti-genre tracks ({len(multi):,}, mean {multi.n_genres.mean():.1f} labels): prediction is one of "
      f"the track's genres {hit*100:.1f}% of the time (baseline.py: 17.7%), and in one of their "
      f"families {fam_hit*100:.1f}%.")

# ---------------------------------------------------------------- persist

# Refit on every single-genre track -- the splits above were for measuring, not for shipping.
final = make_best().fit(single, single.genre)
joblib.dump(final, "model.joblib")  # pickle-based: trusted local artifact only, never load a foreign .joblib
print(f"\nwrote model.joblib ({len(single):,} tracks, {len(final[-1].classes_)} genres)")


def predict_top3(frame, k=3, path="model.joblib"):
    """Top-k genres per row, most likely first. Takes a clean.parquet-shaped DataFrame."""
    m = joblib.load(path)
    frame = frame.assign(popularity_missing=frame.popularity.isna(),
                         **{c: frame[c].fillna("") for c in TEXT_COLS})
    prob = m.predict_proba(frame)
    return [list(m.classes_[i]) for i in np.argsort(-prob, axis=1)[:, :k]]


if __name__ == "__main__":
    genres = set(single.genre) | {g for s in multi.genres for g in s.split(";")}
    assert genres <= GENRE2FAM.keys(), f"unmapped genres: {genres - GENRE2FAM.keys()}"
    assert sum(len(v.split()) for v in FAMILIES.values()) == len(GENRE2FAM), "a genre is in two families"
    assert r["acc"] > 0.244, "tuned model does not beat baseline.py on the same split"
    assert r["fam_acc"] > r["acc"], "collapsing labels cannot lower accuracy"
    assert res["chance (stratified)", "random"][1]["acc"] < 0.05, "chance too high"
    assert len(predict_top3(single.head(5))[0]) == 3, "predict_top3 broken"
