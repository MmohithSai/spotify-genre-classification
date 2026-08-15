# Spotify genre classification

Predicting a track's genre from its audio features and metadata, on the
[maharshipandya/-spotify-tracks-dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
Kaggle dump (114,000 rows, 20 columns, 114 genres).

**Best model: 0.856 accuracy / 0.920 top-3 across 112 genres** — but 0.416 on artists the model
has never seen. Both numbers are below; the gap is the interesting part.

## Run it

```bash
pip install -r requirements.txt
python eda.py       # -> eda_report.txt, report.html, figures/
python clean.py     # -> clean.parquet   (downloads the dataset via kagglehub)
python baseline.py  # -> baseline_report.txt
python model.py     # -> model_report.txt, model.joblib   (~12 min)
```

`clean.parquet` and `model.joblib` are gitignored — both regenerate from the two scripts above.

## What each script does

| file | what it does |
|---|---|
| `eda.py` | Profiles the raw CSV. Found the three problems `clean.py` fixes. |
| `clean.py` | 114,000 raw rows → 89,438 tracks: drops identical rows, collapses the 24,259 duplicate `track_id`s into one multi-label row per track, drops re-releases, recodes sentinel zeros to NaN, adds derived features. |
| `baseline.py` | Audio features only, three models, one honest floor. |
| `model.py` | Adds `artists`/`track_name`/`album_name` as TF-IDF, scores an artist-grouped split, collapses 112 genres into 11 families. |

## Data decisions worth knowing

- **Duplicate tracks.** The raw file samples the same recording once per genre, so 24,259 `track_id`s
  appear more than once. Collapsed to one row per track with a `;`-joined genre string; 16,299 tracks
  end up multi-label. Not doing this leaks the same audio into both sides of a split.
- **Zeros that aren't zeros.** `popularity`, `tempo`, `time_signature`, `duration_ms` use `0` for
  "couldn't determine". Recoded to NaN — 14.1% of `popularity` was silent zeros. The *missingness*
  turns out to be genre signal itself (jazz is 68% NaN, three genres are 0%), so `model.py` feeds it
  in as a flag.
- **`key` is circular.** Encoded as `key_sin`/`key_cos` instead of an ordinal 0–11.
- **Multi-genre tracks are held out**, never trained on. They're scored separately with a fairer
  question: did the prediction land in *any* of the track's genres?

## Results

Trained on the 73,167 unambiguously single-genre tracks, 112 genres.

| model | split | acc | top-3 | macro F1 | family acc |
|---|---|---|---|---|---|
| chance (stratified) | random | 0.009 | 0.034 | 0.008 | 0.100 |
| audio: gradient boosting | random | 0.310 | 0.522 | 0.268 | 0.448 |
| audio: logistic regression | random | 0.313 | 0.510 | 0.230 | 0.483 |
| audio+text: tuned | random | **0.856** | **0.920** | **0.821** | 0.897 |
| audio+text: tuned | by-artist | 0.416 | 0.611 | 0.338 | 0.603 |

### The 0.440 gap

A TF-IDF-over-artists model can score high by memorising an artist→genre lookup instead of learning
anything about music. So every model is also scored on a `GroupShuffleSplit` where no artist appears
on both sides. That's the `by-artist` row, and it's the number to quote for "works on a new artist".

Text features still earn their keep there: audio alone manages 0.255 on the same unseen artists, so
they're worth +0.161 on genuinely new ones.

### Errors are mostly label arguments

The 112 genres collapse into 11 families (`metal`, `electronic`, `latin`, …). **29% of all errors
stay inside the right family** — cantopop↔mandopop, black-metal↔death-metal, minimal-techno↔techno.
Family accuracy is 0.897.

Best genres: `romance` 0.98, `children` 0.97, `honky-tonk` 0.97, `tango` 0.97.
Worst: `reggaeton` 0.50, `alt-rock` 0.52, `edm` 0.53, `indie-pop` 0.54 — the genres humans argue about.

On the held-out multi-genre tracks (16,213, mean 2.5 labels each), the prediction is one of the
track's genres 63.6% of the time — up from 17.7% for the audio-only baseline.

## Using the model

```python
import pandas as pd
from model import predict_top3

df = pd.read_parquet("clean.parquet")
predict_top3(df.head(5))   # -> [['k-pop', 'j-pop', 'pop'], ...]
```

`model.joblib` is a pickle — only load one you built yourself.

## Notes

Each script has an `assert`-based self-check under `if __name__ == "__main__"` that fails if the
pipeline regresses (chance too high, sentinels surviving, tuned model not beating the baseline).
Full printed output for each stage is in the `*_report.txt` files; `report.html` is a browsable
version of the EDA with the figures inline.
