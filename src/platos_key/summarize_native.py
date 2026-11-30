"""Score the exploratory continuations after the language models are unloaded."""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .model import batches
from .native import DOSES


def summarize(rows, condition, kind, seed=3):
    by_key = {(row["prompt_id"], row["dose"]): row["score"] for row in rows
              if row["kind"] == kind and (row["condition"] == condition or row["dose"] == 0)}
    prompts = sorted({key[0] for key in by_key})
    values = np.array([[by_key[i, dose] for dose in DOSES] for i in prompts])
    doses = np.array(DOSES)
    per_prompt_slope = values @ doses / (doses @ doses)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(prompts), size=(5000, len(prompts)))
    return {
        "n": len(prompts), "means": values.mean(axis=0).tolist(),
        "slope": float(per_prompt_slope.mean()),
        "slope_ci95": np.quantile(per_prompt_slope[draws].mean(1), [0.025, 0.975]).tolist(),
    }


@torch.inference_mode()
def classifier_scores(tokenizer, classifier, rows):
    valid = [row for row in rows if row["continuation"].strip()]
    for idx in batches([len(r["continuation"]) for r in valid], 32):
        group = [valid[i] for i in idx]
        tokens = tokenizer([row["continuation"] for row in group], padding=True,
                           truncation=True, return_tensors="pt")
        probs = classifier(**tokens).logits.softmax(1)
        pos = next(i for i, label in classifier.config.id2label.items() if label == "POSITIVE")
        for row, value in zip(group, probs[:, pos].tolist()):
            row["score"] = value
    for row in rows:
        row.setdefault("score", 0.5)


def main():
    path = "models/sentiment"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    classifier = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
    result = {"status": "exploratory native-only pilot", "doses": DOSES, "models": {}}
    for model in ["qwen15", "granite2"]:
        result["models"][model] = {}
        for concept in ["valence", "selfother"]:
            run = json.loads(Path(f"cache/native-{model}-{concept}.json").read_text())
            rows = run["rows"]
            if concept == "valence":
                classifier_scores(tokenizer, classifier, rows)
            run["results"] = {
                kind: {
                    condition: summarize(rows, condition, kind)
                    for condition in sorted({row["condition"] for row in rows})
                } for kind in sorted({row["kind"] for row in rows})
            }
            result["models"][model][concept] = run
    Path("results/native-pilot.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
