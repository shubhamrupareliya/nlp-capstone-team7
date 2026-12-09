"""Truth Checker - Fake News Detector (Gradio app).

Adapted from the professor's skeleton (app_professor_skeleton.py). The model is
trained once in notebooks/04_model_training.ipynb and loaded here:

    python app.py            # local
    python app.py --share    # temporary public link
"""
import argparse
import json
from pathlib import Path

import gradio as gr
import joblib

from text_utils import DEFAULT_LABEL_NAMES, predict_article

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "truth_checker_model.joblib"
LABEL_MAP_PATH = BASE_DIR / "models" / "label_map.json"
MAX_CHARS = 50_000
MIN_WORDS = 30

DISCLAIMER = (
    "**Important:** this tool is a statistical text classifier trained on a labelled dataset. "
    "It recognises vocabulary and style patterns of that dataset; it does **not** check facts, "
    "sources or dates. A 'Real' or 'Fake' output is not a verification of truth. "
    "Always check important claims with reliable sources."
)


def load_model(path=MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. Run notebooks/04_model_training.ipynb first "
            "and copy models/truth_checker_model.joblib into the project's models/ folder."
        )
    return joblib.load(path)


def load_label_names():
    if LABEL_MAP_PATH.exists():
        return json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    return {str(k): v for k, v in DEFAULT_LABEL_NAMES.items()}


def make_predict_fn(model, label_names):
    def predict(title, text):
        # handle empty / unexpected input without crashing the interface
        title = title if isinstance(title, str) else ""
        text = text if isinstance(text, str) else ""
        if not text.strip():
            return None, "", "Please paste a news article first."
        notes = []
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]
            notes.append(f"Text truncated to the first {MAX_CHARS:,} characters.")
        if len(text.split()) < MIN_WORDS:
            notes.append(f"Very short input (< {MIN_WORDS} words): the prediction is unreliable.")
        try:
            res = predict_article(model, title, text, label_names)
        except ValueError as e:
            return None, "", str(e)
        if res["n_known_terms"] == 0:
            notes.append("None of the words are in the model vocabulary "
                         "(the model was trained on English news): the prediction is meaningless.")
        words = ", ".join(f"{w} ({c:+.2f})" for w, c in res["words"]) or "No influential word found."
        return res["probabilities"], f"For the predicted class '{res['predicted']}': {words}", " ".join(notes)
    return predict


def build_interface(model, label_names):
    return gr.Interface(
        fn=make_predict_fn(model, label_names),
        inputs=[
            gr.Textbox(lines=1, label="Title (optional)"),
            gr.Textbox(lines=10, label="News article"),
        ],
        outputs=[
            gr.Label(num_top_classes=2, label="Prediction (probability of each class)"),
            gr.Textbox(label="Most influential words (contribution to the predicted class)"),
            gr.Textbox(label="Notes"),
        ],
        title="Truth Checker – Fake News Detector",
        description="Paste a news article; the model estimates whether it resembles the 'Fake' or "
                    "'Real' articles of its training dataset.\n\n" + DISCLAIMER,
        article="Model: TF-IDF (1-2 grams) + Logistic Regression, trained on GonzaloA/fake_news. "
                "Limits: English only, dataset-specific patterns, no fact checking.",
        flagging_mode="never",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    args = parser.parse_args()
    build_interface(load_model(), load_label_names()).launch(share=args.share)
