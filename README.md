# Music genre classification on GTZAN, without the leaks

![tests](https://github.com/SUBHAM09713/music-genre-classification/actions/workflows/tests.yml/badge.svg)

Classify 30-second music clips into 10 genres. I compared hand-made audio features, a CNN trained
from scratch, and a pretrained audio–text model (CLAP), both zero-shot and with a trained classifier.

GTZAN is the best-known genre dataset, and also a well-documented trap. It contains repeated
clips and many tracks by the same artists. With a random split, the same artist, and sometimes the
same recording, lands in both training and test. So every model here is scored on an
**artist-filtered split**, and then on random splits of the *same clips* to show how much that
inflates the numbers.

**Result:** on the artist-filtered test set, a linear classifier on pretrained CLAP embeddings
reaches **78%**. A CNN trained from scratch gets about 65% (63–69% across three training runs), hand-made features 60%, and CLAP
zero-shot (no training at all) 57%. On random splits of the same clips, the trained models gain
7–20 points. The CNN gains most, rising to 85%, about as high as the CLAP classifier.

## Data

[GTZAN](https://huggingface.co/datasets/marsyas/gtzan) (Tzanetakis & Cook, 2002): 1,000 clips,
100 per genre (blues, classical, country, disco, hip-hop, jazz, metal, pop, reggae, rock), 30 s
each at 22 kHz. One file (`jazz.00054`) is corrupt and can't be read, so it is left out everywhere
(it sits in the filtered training part, which therefore has 442 clips).

**Split:** the fault-filtered split of Kereliuk, Sigtia & Sturm (2015),
[copied in `splits/`](splits/) from [their repository](https://github.com/coreyker/dnn-mgr).
It keeps each artist on one side only and drops 70 clips known to be duplicates, distorted or
mislabelled. That leaves **442 train / 197 validation / 290 test**. Model settings (SVM C,
logistic regression C, CNN epoch) are chosen on validation. Test is used once.

**Comparison:** the same 930 clips, split at random into parts of the same sizes, stratified by
genre. That's 5 different random splits, 3 of them for the CNN because it's the slow one.

## Models

| model | input | training |
|---|---|---|
| hand-made features + SVM | 106 numbers per clip: MFCC, chroma, spectral shape, zero-crossing rate, loudness (means and spreads), tempo | RBF SVM |
| CNN | 96-band log-mel spectrogram, random 3-second crops | 4-block CNN from scratch; a clip's prediction averages 10 crops |
| CLAP zero-shot | `laion/clap-htsat-unfused` | **none**: each clip is matched to the sentence "This is a *genre* song." |
| CLAP + logistic regression | CLAP's 512-number audio embedding (three 10-second windows, averaged) | logistic regression |

CLAP was pretrained to match audio with text captions. Its training data includes music whose
descriptions mention genres, so it has seen the *idea* of genres, though not these clips and not
this label set.

## Results

![artist-filtered vs random](assets/filtered_vs_random.png)

Test accuracy (10 genres, chance = 10%):

| model | artist-filtered split | random split, same clips (mean, min–max) | gain from leakage |
|---|---|---|---|
| hand-made features + SVM | 60.3% | 73.9% (72.1–76.6, 5 splits) | +13.6 |
| CNN from scratch | 65.4%* | 84.7% (84.5–85.2, 3 splits) | **+19.3** |
| CLAP zero-shot | 57.2% | 53.4% (49.3–55.9, 5 splits) | −3.8 |
| **CLAP embeddings + logistic regression** | **78.3%** | 85.2% (80.7–86.9, 5 splits) | +6.9 |

\*Mean of three training runs (seeds 0, 1, 2: 63.4%, 63.8%, 69.0%; `results/cnn_seeds.json`).
The CNN is the least stable model: identical settings, different random starts, a 5.5-point spread.
The other models are deterministic.

What this shows:

- **Random splits flatter models that can memorise.** The CNN learns the sound of particular
  recordings and artists. When those are on both sides of the split it nearly matches CLAP; when
  they aren't, it falls ~13 points behind. The same pattern shows up in the
  [speech emotion project](https://github.com/SUBHAM09713/speech-emotion-recognition).
- **Zero-shot is the control.** CLAP zero-shot trains on nothing, so it has nothing to leak. Its
  score doesn't rise on random splits; it's 4 points lower, which is within the spread between test
  sets. That confirms the trained models' gains come from the split, not from easier test clips.
- **Pretrained embeddings are the most robust choice.** CLAP + logistic regression is the best model
  on the fair split, and it loses the least when the leak is removed (7 points vs 14–20).
- **Zero-shot is useful but not enough.** 57% with no labelled data at all is far above chance (10%),
  but about 44 labelled clips per genre buy another 21 points.

![confusion matrix](assets/confusion.png)

Per genre (best model, artist-filtered test): classical and jazz are recognised perfectly. Metal
(89%), disco (86%) and hip-hop (85%) are strong. **Rock is the hardest at 41%**: it is spread
across almost every other label, especially hip-hop, disco, reggae and metal. That matches its
reputation as GTZAN's least coherent class. Blues (58%) is most often mistaken for reggae
(7 of 31 clips) or jazz (4).

## Limitations

- 290 test clips: a 95% confidence interval on an accuracy of ~80% is roughly ±5 points.
- GTZAN's labels are one person's judgement from 2002, and some genres overlap by nature (rock /
  metal / country, disco / pop).
- The CNN's settings other than the epoch were fixed in advance.
- The zero-shot result depends on the prompt wording. Only one prompt was tried, so the zero-shot
  number isn't tuned on the test set.

## Run it

```bash
pip install -r requirements.txt
python -m src.run        # downloads GTZAN (1.2 GB); ~40 min on a laptop with a 4 GB GPU
python -m src.cnn_seeds  # CNN run-to-run spread (3 seeds, ~20 min)
pytest -q
```

Writes `results/metrics.json`, `results/test_predictions.csv` (every test clip, every model) and the charts.

```
src/data.py     download, the filtered split, random splits of the same clips
src/models.py   features, SVM, CNN, CLAP (zero-shot and embeddings)
src/run.py      everything end to end
src/cnn_seeds.py  the CNN with three seeds
src/plots.py    charts
splits/         the artist-filtered split files
```
