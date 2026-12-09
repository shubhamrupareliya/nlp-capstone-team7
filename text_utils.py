"""Shared text utilities for Truth Checker.

This single file is imported by Notebook 03 (to create the processed data),
Notebook 05 (to explain predictions) and app.py (to serve the model), so the
training-time and prediction-time preprocessing are guaranteed to be identical.
"""
import html
import re

import numpy as np

# Label coding is ONLY a default. Confirm it against the dataset card
# (https://huggingface.co/datasets/GonzaloA/fake_news) and Notebook 01 before
# trusting it. Notebook 04 writes the mapping actually used to models/label_map.json.
DEFAULT_LABEL_NAMES = {0: "Fake", 1: "Real"}

_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_WS_RE = re.compile(r"\s+")


def clean_text(value):
    """Decode HTML entities, strip HTML tags, normalise whitespace.

    Deliberately NOT done: lower-casing (TfidfVectorizer does it), stop-word
    removal, stemming, punctuation/number removal. They can carry signal
    (style, quotes, figures) and bigrams need the stop words.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    s = str(value)
    s = html.unescape(s)
    s = _TAG_RE.sub(" ", s)
    s = s.replace("\xa0", " ")
    return _WS_RE.sub(" ", s).strip()


def build_model_input(title, text):
    """Combine title and body into the single string the model is trained on."""
    title, text = clean_text(title), clean_text(text)
    if title and text:
        return f"{title}. {text}"
    return title or text


def predict_article(model, title, text, label_names=None, top_n=10):
    """Predict one article and list the words that pushed towards the predicted class.

    Works for a scikit-learn Pipeline whose first step is a TfidfVectorizer and
    whose last step is a LogisticRegression.
    """
    label_names = label_names or {str(k): v for k, v in DEFAULT_LABEL_NAMES.items()}
    model_input = build_model_input(title, text)
    if not model_input:
        raise ValueError("The article is empty.")

    tfidf, clf = model.steps[0][1], model.steps[-1][1]
    classes = list(clf.classes_)
    probs = model.predict_proba([model_input])[0]
    k = int(np.argmax(probs))

    x = tfidf.transform([model_input]).tocoo()
    if len(classes) == 2:  # coef_[0] is the weight towards classes_[1]
        w = clf.coef_[0] * (1.0 if k == 1 else -1.0)
    else:
        w = clf.coef_[k]
    contrib = x.data * w[x.col]
    order = np.argsort(contrib)[::-1][:top_n]
    names = tfidf.get_feature_names_out()
    words = [(str(names[x.col[i]]), float(contrib[i])) for i in order if contrib[i] > 0]

    name_of = lambda c: label_names.get(str(c), str(c))
    return {
        "model_input": model_input,
        "probabilities": {name_of(c): float(p) for c, p in zip(classes, probs)},
        "predicted": name_of(classes[k]),
        "words": words,
        "n_known_terms": int(x.nnz),
    }
