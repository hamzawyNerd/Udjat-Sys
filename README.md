<img src="assets/udjat-eye.svg" width="64" alt="Udjat">

# Udjat (اسأل مصر)

**Live demo:** https://udjat-sys-dyr4wqfev7q82yyldkz6c5.streamlit.app

Search any Arabic name or topic to see the sentiment split of the collected comments and the matching press coverage.

Udjat is a research prototype for exploring Arabic public opinion. It collects public comments and headlines from selected sources, applies the project's sentiment models and Arabic text processing, groups similar comments, and presents the observed results in an Arabic Streamlit interface. It does not claim that a search sample represents the Egyptian population.

## What it does

1. Search a topic across the sources selected in the interface.
2. Classify comments using the available project model: the SVC view is binary (negative/positive), while AraBERT displays negative/positive/neutral.
3. Group similar Arabic comments with TF-IDF, two-dimensional LSA, and KMeans; show frequent terms and one representative comment per group.
4. Display news headlines separately from opinion comments.
5. Summarize the observed counts and groups in Arabic. Without an optional LLM key, the app uses a deterministic count-based template.

The interface has three tabs: **رأي الناس** (sentiment, opinion groups, and examples), **الصحافة** (headlines), and **الملخص** (summary and counts). Source fetching is cached for one hour and loaded models are cached for the Streamlit session.

## Research evidence and limits

The repository includes two distinct training artifacts:

| Model / data | Verified evidence from the supplied files |
|---|---|
| AraBERT three-class model | The source workbook contains 349,755 rows with `review` and integer `label`: `0` negative (150,875), `1` positive (145,876), `2` neutral (53,004). The training notebook filters non-string reviews, leaving 349,742; its recorded 85/15 split is 297,281 training and 52,461 validation rows (`random_state=42`). The only completed epoch output visible in the notebook reports training accuracy `0.7655`, validation accuracy `0.8122`, and validation loss `0.4648` at epoch 1. The output shows epoch 2 starting but no completed final run. |
| SVC binary model | The separate workbook has 58,753 rows and columns `review`, `label`, `sentiment`. Its first two rows are stray header/metadata rows; after dropping them, the 58,751 data rows contain 29,849 positive and 28,902 negative labels. The supplied files do not establish an SVC held-out score or split. |

The notebook also contains a prose claim of `96.37%` validation accuracy, but that is not supported by its recorded run output and is not reported here as a measured result. No independent test-set score was found for either model. AraBERT conversion was **skipped** in the inspected environment because TensorFlow is not installed. Its source config uses generic IDs `0=LABEL_0`, `1=LABEL_1`, `2=LABEL_2`; the training notebook maps these to negative, positive, and neutral, respectively.

### Model architectures and text processing

- **SVC baseline:** the packaged scikit-learn SVC consumes TF-IDF features. Its preprocessing follows `Udjat.py`: replace known emoji with Arabic descriptions; remove punctuation except Unicode word characters, whitespace, `!`, `$`, `?`, Arabic comma, and period; remove NLTK Arabic stopwords; strip Arabic diacritics with PyArabic; remove stopwords again; then apply NLTK's ISRI stemmer. The supplied files do not document the estimator's kernel or training configuration.
- **AraBERT:** the source config identifies `aubmindlab/bert-base-arabertv01` and `BertForSequenceClassification`, with 12 transformer layers, 12 attention heads, 768 hidden units, and three output labels. The training notebook uses ktrain's Transformer preprocessing with `maxlen=128` and the mapping documented above.
- **Opinion grouping:** comment text is cleaned with the project's Arabic clustering stopword list and ISRI stemming, transformed to TF-IDF, reduced to two LSA dimensions, then clustered with KMeans. The app selects a cluster count by silhouette score and reports frequent terms plus the comment nearest each cluster center.

The project owner identifies the AraBERT corpus as Arabic tweets collected and annotated by the author. The supplied artifacts do not document the collection dates or method, sampling procedure, annotation rubric, or annotator agreement. Notebook prose describes a hotel-review dataset, while its executed code loads the workbook described above; this inconsistency is unresolved. See [data/README.md](data/README.md) for the full data notes.

These are prototype classifiers and unsupervised clusters, not validated population measurements. Their outputs may reflect class imbalance, source selection, model error, and changing platform/API coverage. The complete training datasets are not included.

## Run locally

The pinned `scikit-learn==1.3.2` baseline is intended for Python 3.10 or 3.11. For example, on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
streamlit run app.py
```

At startup, the app checks for the NLTK `stopwords` corpus and downloads it if missing. The app needs the SVC artifacts in `models/`, which are included in this repository.

### Optional AraBERT conversion

Conversion was not run because TensorFlow was unavailable in the inspected environment. To convert the original TensorFlow checkpoint on a machine that has it, install compatible `tensorflow`, `torch`, and `transformers` packages, then run:

```powershell
python scripts/convert_arabert.py
```

The script loads `D:\OldDev\SA_FT\finetune\arabic_predictor` with `AutoModelForSequenceClassification.from_pretrained(..., from_tf=True)`, saves the model and tokenizer under `models/arabert_sentiment/`, and prints the config's `id2label`. The converted model directory is ignored by Git because the checkpoint is not shipped.

## Sources and configuration

| Source | Behavior | Configuration |
|---|---|---|
| YouTube | Searches videos published in the last 60 days, takes up to five results, and retrieves up to 300 top-level comments. | `YOUTUBE_API_KEY` |
| Google News | Searches the Google News RSS feed; `today_egypt()` is also available for Egypt headlines from the last day. | No key |
| Reddit | Searches both `r/Egypt` and Reddit sitewide. | `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` |
| Bluesky | Searches the public Bluesky API. | No key |
| Uploaded file | Accepts a CSV or JSON file containing comment text. Uploads remain in the current Streamlit session. | No key |
| X and Facebook | Explicit unavailable-source stubs; no scraping is attempted. | Not configured |

Add credentials only through Streamlit secrets, never in source files. For local use, create `.streamlit/secrets.toml` (ignored by Git) with the relevant values. Optional summaries use `GROQ_API_KEY` first, then `GEMINI_API_KEY`; with neither configured, no external summary service is called.

For Streamlit Community Cloud, use a Python 3.11 runtime, select this repository, set the app entry point to `app.py`, and add any API credentials under the app's **Secrets** settings. The Python version matters because the pinned scikit-learn baseline is not intended for Python 3.12 or newer. Sources requiring missing credentials are shown disabled with an Arabic explanation. Google News and Bluesky can be used without keys.

## Project layout

```text
app.py                         Streamlit interface
src/udjat/                     Normalization, inference, clustering, summaries
src/udjat/sources/             Source connectors and registry
models/                        SVC, TF-IDF, and clustering stopwords
models/arabert_sentiment/      Optional converted checkpoint (not committed)
data/sample_tweets.csv         Sanitized 3,000-row sample
scripts/convert_arabert.py     Optional TensorFlow-to-PyTorch conversion
tests/                         Focused unit tests
```

## License and artifact provenance

New project code is licensed under [GNU GPL-3.0-only](LICENSE). The copied SVC model, TF-IDF vectorizer, and clustering stopword list are included as project artifacts; the supplied source files do not establish separate redistribution terms for them. Confirm the applicable rights before redistributing those artifacts or using them commercially. The original AraBERT checkpoint and full training datasets are not included.
