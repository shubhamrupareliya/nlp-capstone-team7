# 8-minute presentation script – Truth Checker
(The course says slides are optional; this is a speaker script + optional slide outline. Rehearse with a timer. **Fill every `[ ]` from your real run.** Do not present numbers you did not produce.)

| Time | Part | Speaker | Say / show |
|---|---|---|---|
| 0:00–0:45 | Context & goal | P3 | Problem: false articles spread fast; a reader or journalist wants a quick signal. App: paste article → Fake/Real probability + influential words. **Not** a fact-checker. Alternative today: manual checking. |
| 0:45–1:30 | Course concepts | P1 | Preprocessing (HTML entities/tags, whitespace; why no stemming/stop-word removal). Representation: TF-IDF 1–2 grams (considered: embeddings → future work). Task: binary classification. |
| 1:30–2:30 | Data | P1 | GonzaloA/fake_news, [N] articles, splits train/eval/test [sizes], class balance [..], median length [..]. One real example per class. Cleaning: [rows removed]. Leakage check: [n rows of test also in train]. Limits: English, period, source differences (e.g. [Reuters share per class from NB01 §11]). |
| 2:30–3:30 | Code organisation | P3 | Show tree: 5 notebooks → parquet/model hand-offs on Drive; `text_utils.py` shared by training and app; `app.py` loads the joblib. Who wrote what. |
| 3:30–5:30 | Build & results | P2 | Pipeline diagram. Extract ≤15 lines: the `Pipeline` in NB04 or `predict_article`. Baseline vs final table: [accuracy/F1 eval & test, with and without in-train rows]. Error analysis: 2–3 real misclassified examples from `test_misclassified_examples.csv` and why. How AI assistant was used and what we corrected. |
| 5:30–7:30 | Live demo | P3 (+P2 driving text) | (1) typical article from test set; (2) harder: long/noisy or out-of-source article; (3) a failure case (from the misclassified CSV, or recent article from another outlet) with explanation. Backup 1-min recording ready. |
| 7:30–8:00 | Limits & conclusion | P2 | Two limits: dataset-bound patterns, no fact checking. Next: test on recent articles from other outlets, embeddings. One sentence on what we learned. |

## Demo checklist
- [ ] App launched and tested before the session; model file local; three inputs in a text file
- [ ] Backup screen recording
- [ ] README, notebooks open; repo public; no `.env`/keys

## Likely questions (answer honestly; "not tested" is acceptable)
1. Why TF-IDF + LR, and what did you compare against? 2. What do `min_df`, `ngram_range`, `C` do? 3. What happens with an unseen word? (ignored; out-of-vocabulary → `n_known_terms`)
4. Could test articles be in train? (we measured with `in_train`) 5. Why does 'accuracy' not mean the model detects truth? 6. Which code did the AI write and how did you check it?
7. How are the influential words computed? (TF-IDF value × logistic coefficient, for the predicted class)
