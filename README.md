# Truth Checker – Fake News Detector

MSc Data Science and Business Analysis – NLP capstone. A Gradio web app that reads a news article and estimates whether it
looks like the **Fake** or **Real** articles of a labelled dataset (TF-IDF + Logistic Regression), with class probabilities and the words that drove the decision.

> ⚠️ **This is a dataset-based text classifier, not a fact-checker.** It detects vocabulary and style patterns of its training data. It does not verify claims, sources or dates.

## Status of this repository (read first)
| Item | State |
|---|---|
| 5 notebooks, `app.py`, `text_utils.py` | Written. Notebooks were **executed end-to-end only on small synthetic data** to catch code errors. |
| Real dataset | **Not yet run.** The dataset was not available when the code was written. Column names and label meaning are *detected/verified inside Notebook 01*, not hard-coded. |
| `models/truth_checker_model.joblib` | **Not included** – you create it by running Notebook 04. |
| Gradio interface | Prediction logic tested with a stub; the Gradio UI itself was **not launched** (Gradio unavailable where this was built). Test it locally before the demo. |
| Results | **None reported.** All metrics come from Notebook 05 after you run it. Fill the table below from `results/summary_metrics.csv`. |
| Label coding (0 = Fake, 1 = Real) | Default only, unverified. Confirm on the [dataset card](https://huggingface.co/datasets/GonzaloA/fake_news), then set `LABEL_MAPPING_CONFIRMED = True` in Notebook 04. |

## Data
[GonzaloA/fake_news](https://huggingface.co/datasets/GonzaloA/fake_news) (~40k articles). Three CSVs already downloaded: `train.csv`, `evaluation.csv`, `test.csv`. They are **not** in this repository (170 MB; course limit 50 MB per file). The original splits are preserved; the test split is never used for training or tuning.

## Pipeline
```
CSV → 01 explore → 02 clean (title/text/label, dedupe, overlap flags) → 03 preprocess (text_utils.build_model_input)
    → 04 TF-IDF(1–2 grams) + Logistic Regression → models/truth_checker_model.joblib → 05 evaluate (evaluation + test)
                                                                                  └→ app.py (same text_utils, same model file)
```
Preprocessing is intentionally light (HTML entity/tag removal, whitespace, title + body). No stop-word removal or stemming; see Notebook 03 for the reasoning.

## Folder structure
```
nlp-capstone-truth-checker/
├── app.py                    adapted Gradio app (loads the trained model, does not retrain)
├── app_professor_skeleton.py professor's original, untouched
├── text_utils.py             preprocessing + prediction/explanation shared by notebooks and app
├── requirements.txt, README.md, .gitignore, presentation_script.md
├── notebooks/01…05 .ipynb
├── data/{raw,clean,processed}/   (git-ignored contents)
├── models/                   truth_checker_model.joblib, label_map.json, training_metadata.json
└── results/                  metrics, reports, confusion matrices, misclassified examples
```

## Run the workflow in Google Colab (recommended)
1. In Google Drive create `MyDrive/nlp-capstone-truth-checker/` and upload **this whole project folder's contents** (notebooks, `text_utils.py`, …).
2. Put `train.csv`, `evaluation.csv`, `test.csv` in `data/raw/` (drag and drop in drive.google.com; or let Notebook 01 show an upload dialog).
3. Open the notebooks from Drive **in order 01 → 05** (Run all). Each one starts with `drive.mount`, where **Google asks you to authorise Drive access** — needed in every notebook, every new session.
4. Hand-offs: 01 → `data/raw/schema.json` → 02 → `data/clean/` → 03 → `data/processed/` → 04 → `models/` → 05 → `results/`.
5. Before Notebook 04's save: verify the label meaning (Notebook 01, section 9) and set `LABEL_MAPPING_CONFIRMED = True`.
6. Download `models/` and `results/` from Drive into your local clone.

## Run the app locally
```bash
pip install -r requirements.txt       # pin scikit-learn to the version in models/training_metadata.json
python app.py                          # opens http://127.0.0.1:7860
```

## Deploy to Hugging Face Spaces
1. Create a Space → SDK **Gradio**. 2. Upload `app.py`, `text_utils.py`, `requirements.txt` and `models/` (the three files). 3. Add this header to the **Space's** README.md:
```yaml
---
title: Truth Checker
sdk: gradio
app_file: app.py
---
```
If the `.joblib` exceeds 50 MB, lower `max_features` in Notebook 04 or store it on the Hugging Face Hub. No secrets are needed; never commit a `.env` or API key.

## Results (fill from `results/summary_metrics.csv` after running Notebook 05)
| Split | Accuracy | Macro-F1 |
|---|---|---|
| evaluation | _to fill_ | _to fill_ |
| test | _to fill_ | _to fill_ |
| test, rows not in train | _to fill_ | _to fill_ |

## Modifications to the professor's skeleton (`app_professor_skeleton.py` → `app.py`)
| Skeleton | Adapted | Why |
|---|---|---|
| `train(csv)` trains at every launch (`--data` CLI) | Removed; `load_model()` loads `models/truth_checker_model.joblib` | Brief: never retrain at launch; app serves exactly the Notebook 04 model |
| `train_test_split` random 80/20 | Moved out; notebooks use the dataset's own train/evaluation/test | Preserve official splits; no test leakage |
| `classification_report` printed in app | Moved to Notebook 05 (+ files in `results/`) | Evaluation belongs with the held-out data |
| Pipeline built inside `train` | Built in Notebook 04 (same TF-IDF 1–2-grams, `min_df=2`, `sublinear_tf`, `LogisticRegression(max_iter=1000)`; added `max_features=200000`) | Smaller model file |
| Influential words: `x.toarray()` and `coef_[0]` for binary | `text_utils.predict_article`: sparse features; sign flipped when the predicted class is `classes_[0]` | In the skeleton, binary words always reflected class index 1; we need words for the *predicted* class |
| Input: one textbox | Optional title + article; same `build_model_input` as training | Same preprocessing at train and predict time |
| No input handling | Empty / non-string / very short / over-long / out-of-vocabulary handling | Brief: handle unexpected input |
| Generic title, product-review examples | Project title, disclaimer, limits text; no pre-made examples | Honest communication of limits |
| `--data` argument | Only `--share` kept | No training in the app |

## Work allocation
| Person | Role | Files |
|---|---|---|
| 1 | Data preparation | Notebooks 01, 02, 03, `text_utils.clean_text` |
| 2 | Machine learning | Notebooks 04, 05, error analysis, improvements |
| 3 | App and integration | `app.py`, `text_utils.predict_article`, tests, GitHub, presentation coordination |

Everyone must be able to explain every file (the teacher asks each member individually). Fill in actual contributions here before submission: _to fill_.

## AI assistant use
This project scaffold was generated with Claude. Every member must read, run and be able to modify the code; report in the presentation what was checked or corrected.
