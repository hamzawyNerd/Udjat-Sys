# Data notes

The repository contains one small, sanitized sample file: [`sample_tweets.csv`](sample_tweets.csv). It has exactly 3,000 rows and two columns, `text` and `label`. It is sampled reproducibly from the AraBERT workbook with pandas `sample(n=3000, random_state=42)`. `@handles` and URLs are removed from the sample text; no username or ID column is retained. The labels remain the source integer classes: `0` negative, `1` positive, and `2` neutral. The sample is for inspection and does not replace the training corpus.

## AraBERT three-class corpus

The inspected workbook has 349,755 rows and columns `review` and `label`. The raw label counts are:

| Label | Meaning in the training notebook | Rows |
|---:|---|---:|
| 0 | Negative | 150,875 |
| 1 | Positive | 145,876 |
| 2 | Neutral | 53,004 |

The training notebook discards non-string reviews, leaving 349,742 rows, then records an 85/15 train/validation split with `random_state=42`: 297,281 training rows and 52,461 validation rows. The supplied run output records epoch 1 only: training accuracy `0.7655`, validation accuracy `0.8122`, and validation loss `0.4648`. Epoch 2 begins in the output, but no completed final epoch or independent test evaluation is recorded. A separate notebook prose claim of `96.37%` is unsupported by the visible run output.

The project owner identifies this as a corpus of Arabic tweets collected and annotated by the author. The workbook and notebook do not establish the collection date range, sampling method, original source, annotation instructions, or annotator agreement. Notebook prose describes hotel reviews, but the executed cells load this workbook; the mismatch is retained as an unresolved provenance limitation rather than guessed away.

The original workbook is not distributed in this repository. Only the sanitized sample is included.

## SVC binary corpus

This is a different dataset, not a split of the AraBERT corpus. The inspected workbook contains 58,753 rows and columns `review`, `label`, and `sentiment`. Its first two rows are stray header/metadata rows; excluding them leaves 58,751 data rows, with 29,849 positive and 28,902 negative labels. The supplied files do not identify a train/validation/test split or a verified held-out SVC score. This workbook is not included in the repository.

## Model and evaluation notes

The packaged SVC and TF-IDF vectorizer are used for binary inference. `Udjat.py` decodes its emoji dictionary, removes punctuation except Unicode word characters, whitespace, `!`, `$`, `?`, Arabic comma, and period, removes NLTK Arabic stopwords, strips PyArabic diacritics, removes stopwords again, and applies the ISRI stemmer before vectorization. The serialized estimator's kernel and training configuration are not documented in the supplied source.

The AraBERT config identifies `aubmindlab/bert-base-arabertv01` and `BertForSequenceClassification` (12 transformer layers, 12 attention heads, hidden size 768, three output labels). Its notebook uses ktrain's Transformer preprocessing at `maxlen=128`. The config itself stores generic `id2label` names (`LABEL_0`, `LABEL_1`, `LABEL_2`); the notebook defines the semantic order as negative, positive, neutral.

For opinion grouping, the implementation cleans text with the supplied clustering stopword list, applies ISRI stemming, transforms text to TF-IDF, reduces it to two LSA dimensions, and selects a KMeans cluster count by silhouette score. It returns frequent terms and the comment nearest each cluster center.

No training script or SVC evaluation report was found in the supplied materials. TensorFlow was not installed in the inspected environment, so conversion of the AraBERT checkpoint was skipped. The optional conversion script is documented in the root README.

Do not interpret sample counts, model outputs, or discovered clusters as representative public-opinion estimates. The available files do not provide the sampling and annotation evidence needed for that conclusion.
