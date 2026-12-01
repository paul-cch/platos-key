"""Pre-freeze native calibration and anchor-state extraction for the valence study.

Runs one model at a time:
  scripts/cpu.sh -m platos_key.valence_calibrate qwen15
  scripts/cpu.sh -m platos_key.valence_calibrate granite2
  scripts/cpu.sh -m platos_key.valence_calibrate score
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .model import batches, block_hooks, load, pad_id, padded
from .native import difference, heldout_separation, match_norm, read_states, sequences, tune
from .steering_stimuli import valence_examples
from .valence_stimuli import calibration_gate_prompts, calibration_tune_prompts

SWAP_LAYERS = {"qwen15": 12, "granite2": 14}
PROBE_WORDS = (
    ["good", "wonderful", "pleasant", "excellent"],
    ["bad", "terrible", "unpleasant", "awful"],
)
MAX_NEW_TOKENS = 24
CAL_DOSES = [-1.0, 0.0, 1.0]


def first_answer(text):
    """Fixed rule for extracting the first answer from a greedy continuation."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    part = re.split(r"\n\s*(?:Question:|Q:|Note\b|Review\b|Summary\b|Verdict\b)|\n\n", cleaned, maxsplit=1)[0]
    return part.strip()


def is_coherent(text):
    """Deterministic coherence check for empty, symbol-heavy, or looping outputs."""
    s = text.strip()
    if len(s) < 2 or not re.search(r"[A-Za-z]{2,}", s):
        return False
    non_space = re.sub(r"\s+", "", s)
    if non_space:
        alnum = sum(ch.isalnum() for ch in non_space)
        if alnum / len(non_space) < 0.50:
            return False
    words = re.findall(r"[A-Za-z0-9']+", s.lower())
    if not words:
        return False
    run = 1
    for a, b in zip(words, words[1:]):
        run = run + 1 if a == b else 1
        if run >= 4:
            return False
    if len(words) >= 6 and len(set(words)) / len(words) < 0.35:
        return False
    return True


@torch.inference_mode()
def generate_batch(model, tokenizer, layer, rows, vectors, max_new_tokens=MAX_NEW_TOKENS, batch_size=24):
    """Add dose * vectors[condition] at layer after last prompt token and every generated token."""
    seqs = sequences(tokenizer, [row["prompt"] for row in rows])
    indexed = list(enumerate(zip(rows, seqs)))
    # Group similar prompt lengths for less left-padding overhead.
    indexed.sort(key=lambda item: len(item[1][1]))
    out_rows = [None] * len(rows)
    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start:start + batch_size]
        ids, mask = padded([seq for _, (_, seq) in chunk], pad_id(tokenizer), left=True)
        delta = torch.as_tensor(np.stack([
            row["dose"] * vectors[row["condition"]] for _, (row, _) in chunk
        ]))

        def edit(_layer, state):
            state = state.clone()
            state[:, -1] += delta.to(state.dtype)
            return state

        with block_hooks(model, [layer], edit):
            gen = model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id(tokenizer),
                use_cache=True,
            )
        texts = tokenizer.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        for (orig_idx, (row, _)), raw in zip(chunk, texts):
            ans = first_answer(raw)
            out_rows[orig_idx] = {
                **row,
                "raw_continuation": raw,
                "continuation": ans,
                "coherent": is_coherent(ans),
            }
    return out_rows


@torch.inference_mode()
def extract_unique_anchor_states(model, tokenizer, texts, layers, cache_dir, batch_size=64):
    """Extract final-token residual states for unique anchor texts with per-batch checkpointing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    seqs = sequences(tokenizer, texts)
    lengths = [len(s) for s in seqs]
    order_batches = list(batches(lengths, batch_size))
    collected = {layer: np.zeros((len(texts), model.config.hidden_size), dtype=np.float32) for layer in layers}
    t0 = monotonic()
    for b_idx, idxs in enumerate(order_batches):
        ckpt = cache_dir / f"batch_{b_idx:04d}.npz"
        if ckpt.exists():
            with np.load(ckpt) as saved:
                for layer in layers:
                    collected[layer][idxs] = saved[f"L{layer}"]
            continue
        batch_seqs = [seqs[i] for i in idxs]
        ids, mask = padded(batch_seqs, pad_id(tokenizer))
        final = mask.sum(1) - 1
        rows_idx = list(range(len(batch_seqs)))
        batch_states = {}

        def capture(layer, state):
            batch_states[layer] = state[rows_idx, final].float().numpy()

        with block_hooks(model, layers, capture):
            model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        tmp = ckpt.with_suffix(".tmp.npz")
        np.savez(tmp, **{f"L{layer}": batch_states[layer] for layer in layers})
        tmp.replace(ckpt)
        for layer in layers:
            collected[layer][idxs] = batch_states[layer]
        if b_idx % 10 == 0 or b_idx == len(order_batches) - 1:
            print(f"  anchor batch {b_idx + 1}/{len(order_batches)} ({monotonic() - t0:.0f}s)", flush=True)
    return collected


def collect_unique_anchor_texts(corpora):
    """Return sorted unique anchor texts across neutral, neutral_sent, indomain, indomain_poscut."""
    seen = set()
    ordered = []
    for corpus_key in ["neutral", "neutral_sent", "indomain", "indomain_poscut"]:
        for seed in corpora["seeds"]:
            for item in corpora[corpus_key][str(seed)]:
                t = item["text"]
                if t not in seen:
                    seen.add(t)
                    ordered.append(t)
    return ordered


def run_model(name):
    t0 = monotonic()
    corpora = json.loads(Path("cache/valence-corpora.json").read_text())
    unique_texts = collect_unique_anchor_texts(corpora)
    texts_hash = hashlib.sha256(json.dumps(unique_texts, ensure_ascii=False).encode()).hexdigest()[:16]

    print(f"[{name}] loading model...", flush=True)
    tokenizer, model = load(name)
    n_layers = model.config.num_hidden_layers
    cand_layers = sorted({round(n_layers * f) for f in [0.25, 0.4, 0.55, 0.67, 0.8]})
    swap_layer = SWAP_LAYERS[name]
    dir_layers = sorted(set(cand_layers) | {swap_layer})

    print(f"[{name}] extracting valence directions at layers {dir_layers}...", flush=True)
    train_texts, positive, groups = valence_examples()
    dir_states = read_states(model, tokenizer, train_texts, dir_layers)
    directions = {layer: difference(matrix, positive) for layer, matrix in dir_states.items()}

    tune_rows = calibration_tune_prompts()
    print(f"[{name}] tuning native layer on {len(tune_rows)} disjoint calibration prompts...", flush=True)
    chosen_layer, tuning = tune(
        model, tokenizer, [r["prompt"] for r in tune_rows], cand_layers, directions, PROBE_WORDS
    )
    native_vec = directions[chosen_layer]
    bal_acc = heldout_separation(dir_states[chosen_layer], positive, groups)
    print(
        f"[{name}] selected layer {chosen_layer}/{n_layers} "
        f"(norm={np.linalg.norm(native_vec):.4f}, heldout_bal_acc={bal_acc:.4f}) in {monotonic() - t0:.0f}s",
        flush=True,
    )

    # Save direction vectors for all extracted layers.
    dir_out = Path(f"cache/valence-directions-{name}.npz")
    tmp_dir = dir_out.with_suffix(".tmp.npz")
    np.savez(tmp_dir, **{f"L{layer}": vec for layer, vec in directions.items()})
    tmp_dir.replace(dir_out)

    # Run independent calibration gate generation on 24 prompts at doses -1, 0, +1.
    cal_path = Path(f"cache/valence-cal-{name}.json")
    if cal_path.exists():
        print(f"[{name}] calibration gate already cached at {cal_path}", flush=True)
    else:
        gate_prompts = calibration_gate_prompts()
        rng = np.random.default_rng(20261201)
        rand_vec = match_norm(rng.normal(size=len(native_vec)), native_vec)
        vectors = {"native": native_vec, "random": rand_vec}
        gen_rows = []
        for item in gate_prompts:
            gen_rows.append({**item, "condition": "native", "dose": 0.0})
            for cond in ["native", "random"]:
                for dose in [-1.0, 1.0]:
                    gen_rows.append({**item, "condition": cond, "dose": dose})
        print(f"[{name}] generating {len(gen_rows)} calibration-gate sequences...", flush=True)
        generated = generate_batch(model, tokenizer, chosen_layer, gen_rows, vectors, max_new_tokens=MAX_NEW_TOKENS)
        payload = {
            "model": name,
            "n_layers": n_layers,
            "hidden_size": int(model.config.hidden_size),
            "candidate_layers": cand_layers,
            "swap_layer": swap_layer,
            "native_layer": chosen_layer,
            "native_norm": float(np.linalg.norm(native_vec)),
            "swap_layer_direction_norm": float(np.linalg.norm(directions[swap_layer])),
            "heldout_balanced_accuracy": bal_acc,
            "tuning_margins": {str(k): v for k, v in tuning.items()},
            "cal_gate_rows": generated,
        }
        tmp = cal_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(cal_path)
        print(f"[{name}] wrote {cal_path} ({monotonic() - t0:.0f}s elapsed)", flush=True)

    # Extract anchor states at [swap_layer, chosen_layer] for all unique anchor texts.
    states_path = Path(f"cache/valence-anchors-{name}.npz")
    if states_path.exists():
        print(f"[{name}] anchor states already cached at {states_path}", flush=True)
    else:
        anchor_layers = sorted({swap_layer, chosen_layer})
        print(
            f"[{name}] extracting {len(unique_texts)} unique anchor states at layers {anchor_layers}...",
            flush=True,
        )
        ckpt_dir = Path(f"cache/anchors-{name}-{texts_hash}")
        collected = extract_unique_anchor_states(
            model, tokenizer, unique_texts, anchor_layers, ckpt_dir, batch_size=64
        )
        tmp = states_path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            texts=np.array(unique_texts, dtype=object),
            texts_hash=texts_hash,
            **{f"L{layer}": collected[layer] for layer in anchor_layers},
        )
        tmp.replace(states_path)
        print(f"[{name}] wrote {states_path} ({monotonic() - t0:.0f}s total)", flush=True)


@torch.inference_mode()
def score_texts(tokenizer, classifier, texts):
    scores = [0.5] * len(texts)
    valid_idx = [i for i, t in enumerate(texts) if t.strip()]
    pos_id = next(i for i, lbl in classifier.config.id2label.items() if lbl == "POSITIVE")
    for batch_pos in batches([len(texts[i]) for i in valid_idx], 64):
        idxs = [valid_idx[p] for p in batch_pos]
        enc = tokenizer([texts[i] for i in idxs], padding=True, truncation=True, return_tensors="pt")
        probs = classifier(**enc).logits.softmax(1)[:, pos_id].tolist()
        for i, val in zip(idxs, probs):
            scores[i] = float(val)
    return scores


def run_score():
    path = "models/sentiment"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    classifier = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
    summary = {}
    for name in ["qwen15", "granite2"]:
        cal_path = Path(f"cache/valence-cal-{name}.json")
        data = json.loads(cal_path.read_text())
        rows = data["cal_gate_rows"]
        probs = score_texts(tokenizer, classifier, [r["continuation"] for r in rows])
        for r, p in zip(rows, probs):
            r["score"] = p
        by_key = {(r["id"], r["condition"], r["dose"]): r for r in rows}
        ids = sorted({r["id"] for r in rows})
        model_out = {
            "native_layer": data["native_layer"],
            "n_layers": data["n_layers"],
            "native_norm": data["native_norm"],
            "heldout_balanced_accuracy": data["heldout_balanced_accuracy"],
            "conditions": {},
        }
        for cond in ["native", "random"]:
            neg = np.array([by_key[i, cond, -1.0]["score"] for i in ids])
            zero = np.array([by_key[i, "native", 0.0]["score"] for i in ids])
            pos = np.array([by_key[i, cond, 1.0]["score"] for i in ids])
            diff = pos - neg
            rng = np.random.default_rng(42)
            draws = rng.integers(len(ids), size=(10000, len(ids)))
            ci = np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist()
            coh = {
                "-1": float(np.mean([by_key[i, cond, -1.0]["coherent"] for i in ids])),
                "0": float(np.mean([by_key[i, "native", 0.0]["coherent"] for i in ids])),
                "+1": float(np.mean([by_key[i, cond, 1.0]["coherent"] for i in ids])),
            }
            model_out["conditions"][cond] = {
                "mean_neg1": float(neg.mean()),
                "mean_0": float(zero.mean()),
                "mean_pos1": float(pos.mean()),
                "delta_pos1_minus_neg1": float(diff.mean()),
                "delta_ci95": ci,
                "coherence": coh,
            }
        nat = model_out["conditions"]["native"]
        model_out["gate_passed"] = bool(
            nat["delta_pos1_minus_neg1"] >= 0.10
            and nat["delta_ci95"][0] > 0.0
            and min(nat["coherence"].values()) >= 0.90
        )
        summary[name] = model_out
        # Persist scored rows back into calibration file.
        tmp = cal_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(cal_path)
    out_path = Path("cache/valence-cal-summary.json")
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["qwen15", "granite2", "score"])
    act = parser.parse_args().action
    if act == "score":
        run_score()
    else:
        run_model(act)
