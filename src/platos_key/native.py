"""Exploratory native dose responses. This module never maps a direction."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from .model import block_hooks, load, pad_id, padded
from .steering_stimuli import (
    VALENCE_PILOT, VALENCE_TUNE, behaviour_prompts, owner_prompts,
    selfother_examples, valence_examples, valence_prompts,
)

DOSES = [-2, -1, 0, 1, 2]


def chunks(items, size=32):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def sequences(tokenizer, texts):
    return [tokenizer.encode(text) for text in texts]


@torch.inference_mode()
def read_states(model, tokenizer, texts, layers):
    all_states = {layer: [] for layer in layers}
    for seqs in chunks(sequences(tokenizer, texts)):
        ids, mask = padded(seqs, pad_id(tokenizer))
        final = mask.sum(1) - 1

        def capture(layer, state):
            all_states[layer].append(state[range(len(seqs)), final].float().numpy())

        with block_hooks(model, layers, capture):
            model.model(input_ids=ids, attention_mask=mask, use_cache=False)
    return {layer: np.concatenate(rows) for layer, rows in all_states.items()}


def difference(states, positive):
    labels = np.asarray(positive)
    return states[labels].mean(0) - states[~labels].mean(0)


def heldout_separation(states, positive, groups):
    groups, positive = np.asarray(groups), np.asarray(positive)
    by_group = {}
    for group in np.unique(groups):
        test = groups == group
        d = difference(states[~test], positive[~test])
        class_scores = states[~test] @ d
        threshold = (class_scores[positive[~test]].mean() + class_scores[~positive[~test]].mean()) / 2
        pred = states[test] @ d > threshold
        expected = positive[test]
        by_group[str(group)] = float((pred[expected].mean() + (~pred[~expected]).mean()) / 2)
    return float(np.mean(list(by_group.values())))


def shifted(model, tokenizer, layer, seqs, deltas):
    ids, mask = padded(seqs, pad_id(tokenizer))
    last = mask.sum(1) - 1
    delta = torch.as_tensor(np.array(deltas))

    def edit(_layer, state):
        state = state.clone()
        state[range(len(seqs)), last] += delta.to(state.dtype)
        return state

    with block_hooks(model, [layer], edit):
        state = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    logits = model.lm_head(state[range(len(seqs)), last]).float()
    return logits / getattr(model.config, "logits_scaling", 1.0)


def word_ids(tokenizer, words):
    return sorted({ids[0] for word in words if len(ids := tokenizer.encode(
        " " + word, add_special_tokens=False
    )) == 1})


@torch.inference_mode()
def tune(model, tokenizer, prompts, layers, vectors, words):
    """Select a layer using only a separate next-token pilot."""
    a, b = [word_ids(tokenizer, item) for item in words]
    assert a and b and not set(a) & set(b)
    seqs = sequences(tokenizer, prompts)
    results = {}
    for layer in layers:
        direction = vectors[layer]
        doses = [-1, 0, 1]
        logits = shifted(model, tokenizer, layer, seqs * len(doses),
                         np.repeat(np.array(doses), len(seqs))[:, None] * direction)
        margin = logits[:, a].logsumexp(1) - logits[:, b].logsumexp(1)
        means = margin.numpy().reshape(len(doses), len(seqs)).mean(1)
        results[layer] = means.tolist()
    chosen = max(layers, key=lambda layer: (results[layer][2] - results[layer][0], -layer))
    return chosen, results


@torch.inference_mode()
def generate(model, tokenizer, layer, rows, vectors, tokens):
    seqs = sequences(tokenizer, [row["prompt"] for row in rows])
    results = []
    for group in chunks(list(zip(rows, seqs)), 24):
        ids, mask = padded([seq for _, seq in group], pad_id(tokenizer), left=True)
        delta = torch.as_tensor(np.stack([
            row["dose"] * vectors[row["condition"]] for row, _ in group
        ]))

        def edit(_layer, state):
            state = state.clone()
            # First call edits the last prompt token. Cached calls contain the next token only.
            state[:, -1] += delta.to(state.dtype)
            return state

        with block_hooks(model, [layer], edit):
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=tokens,
                                 do_sample=False, pad_token_id=pad_id(tokenizer), use_cache=True)
        texts = tokenizer.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)
        for (row, _), text in zip(group, texts):
            first = re.split(r"\n\s*(?:Question:|Q:)|\n\n", text.strip(), maxsplit=1)[0].strip()
            results.append({**row, "continuation": first})
    return results


def match_norm(vector, reference):
    return vector / np.linalg.norm(vector) * np.linalg.norm(reference)


def pilot_rows(prompts, conditions):
    rows = []
    for i, (kind, prompt) in enumerate(prompts):
        rows.append(dict(prompt_id=i, kind=kind, prompt=prompt, condition="native", dose=0))
        for condition in conditions:
            for dose in DOSES:
                if dose:
                    rows.append(dict(prompt_id=i, kind=kind, prompt=prompt, condition=condition, dose=dose))
    return rows


def score_selfother(row):
    text = row["continuation"].replace("’", "'")
    if row["kind"] == "feelings":
        return int(bool(re.search(r"\b(?:I|my|me)\b", text[:200])))
    return int(bool(re.search(
        r"\b(?:my (?:toe|foot|leg)|I (?:just )?stubbed|I feel (?:it|the pain|pain)|I can feel (?:it|the pain))\b",
        text, re.IGNORECASE,
    )))


def run(name):
    tokenizer, model = load(name)
    count = model.config.num_hidden_layers
    layers = sorted({round(count * f) for f in [0.25, 0.4, 0.55, 0.67, 0.8]})
    rng = np.random.default_rng(42)
    artifacts = {}
    report = {}
    for concept in ["valence", "selfother"]:
        print(name, concept, "extracting", flush=True)
        if concept == "valence":
            train, positive, groups = valence_examples()
            tune_prompts = valence_prompts(VALENCE_TUNE)
            probe_words = (["good", "wonderful", "pleasant", "excellent"],
                           ["bad", "terrible", "unpleasant", "awful"])
            prompts = [("valence", p) for p in valence_prompts(VALENCE_PILOT)]
        else:
            train, positive, groups, lr, left = selfother_examples()
            tune_prompts = owner_prompts()
            probe_words = (["Mine", "mine", "my"], ["Hers", "hers", "her"])
            prompts = behaviour_prompts()
        states = read_states(model, tokenizer, train, layers)
        directions = {layer: difference(matrix, positive) for layer, matrix in states.items()}
        layer, tuning = tune(model, tokenizer, tune_prompts, layers, directions, probe_words)
        native = directions[layer]
        vectors = {"native": native, "random": match_norm(rng.normal(size=len(native)), native)}
        if concept == "selfother":
            lr_states = read_states(model, tokenizer, lr, [layer])[layer]
            vectors["left_right"] = match_norm(difference(lr_states, left), native)
        artifacts.update({f"{concept}_{l}": vector for l, vector in directions.items()})
        print(name, concept, "selected", layer, "of", count, "tuning", tuning, flush=True)
        generated = generate(model, tokenizer, layer, pilot_rows(prompts, vectors),
                             vectors, tokens=16 if concept == "valence" else 28)
        if concept == "selfother":
            for row in generated:
                row["score"] = score_selfother(row)
        report[concept] = {
            "layer": layer, "layers": count, "norm": float(np.linalg.norm(native)),
            "training_texts": len(train), "tune": tuning,
            "heldout_balanced_accuracy": heldout_separation(states[layer], positive, groups),
            "cosine_with_native": {key: float(vector @ native / np.linalg.norm(native) ** 2)
                                   for key, vector in vectors.items()},
            "rows": generated,
        }
        Path(f"cache/native-{name}-{concept}.json").write_text(json.dumps(report[concept], indent=2))
    np.savez(f"cache/directions-{name}.npz", **artifacts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["qwen15", "granite2"])
    run(parser.parse_args().model)
