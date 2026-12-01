"""Build disjoint, position-controlled factual, neutral, and in-domain anchor corpora."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .model import load

SEEDS = [20261130, 20261201, 20261202]
KL_HOLD_OUT = 64


def clean_wikitext(text):
    text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    text = re.sub(r"\s+([.,;:!?\)])", r"\1", text)
    text = re.sub(r"(\()\s+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_yelp(text):
    text = text.replace("\\n", " ").replace('\\"', '"')
    text = re.sub(r"\s+", " ", text).strip()
    return text


def first_sentences(text, min_words=8, max_words=28):
    """Take 1-2 clean natural sentences in [min_words, max_words]."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    acc = []
    for sent in sents:
        candidate = " ".join(acc + [sent])
        words = candidate.split()
        if len(words) <= max_words:
            acc.append(sent)
            if len(words) >= min_words:
                return candidate
        elif not acc:
            # First sentence alone is longer than max_words; skip to keep natural sentence boundaries.
            return None
        else:
            break
    joined = " ".join(acc)
    if min_words <= len(joined.split()) <= max_words:
        return joined
    return None


def stable_rank(seed, item):
    return hashlib.sha256(f"{seed}:{item}".encode("utf-8")).hexdigest()


def position_bin(pos):
    if pos <= 2:
        return "1-2"
    if pos <= 4:
        return "3-4"
    if pos <= 6:
        return "5-6"
    if pos <= 9:
        return "7-9"
    return "10+"


def trim_to_token_pos(tokenizer, text, target_pos):
    """Trim text to a clean word boundary whose final token index is close to target_pos (>=1)."""
    words = text.split()
    if len(words) < 6:
        return None
    best = None
    best_dist = 10**9
    for n_words in range(6, min(len(words), 22) + 1):
        span = " ".join(words[:n_words])
        ids = tokenizer.encode(span)
        pos = len(ids) - 1
        if pos < 1:
            continue
        dist = abs(pos - target_pos)
        if dist < best_dist:
            best_dist = dist
            best = (span, pos)
        if pos > target_pos + 3:
            break
    return best


def sample_position_matched(pool_texts, target_positions, qwen_tok, granite_tok, seed):
    """Sample distinct texts trimmed to match target_positions bin distribution (all >= 6 words)."""
    ordered = sorted(pool_texts, key=lambda t: stable_rank(seed, t))
    target_bins = Counter(position_bin(p) for p in target_positions)
    # Build concrete list of target positions shuffled deterministically.
    rng = np.random.default_rng(seed)
    targets = list(target_positions)
    rng.shuffle(targets)

    selected = []
    used = set()
    # Match each target position greedily with an unused paragraph.
    cursor = 0
    for tgt_pos in targets:
        found = None
        while cursor < len(ordered):
            para = ordered[cursor]
            cursor += 1
            if para in used:
                continue
            trimmed = trim_to_token_pos(qwen_tok, para, int(tgt_pos))
            if trimmed is None:
                continue
            span, q_pos = trimmed
            g_pos = len(granite_tok.encode(span)) - 1
            if q_pos < 1 or g_pos < 1:
                continue
            used.add(para)
            found = {"text": span, "qwen_pos": int(q_pos), "granite_pos": int(g_pos), "target_pos": int(tgt_pos)}
            break
        if found is None:
            raise RuntimeError(f"Exhausted pool after {len(selected)}/{len(targets)} position-matched anchors")
        selected.append(found)
    return selected


def build_corpora():
    repl = json.loads(Path("results/replication.json").read_text())
    facts_by_id = {row["id"]: row for row in json.loads(Path("cache/facts.json").read_text())}
    fact_train_ids = list(repl["filtered"]["train_ids"])
    budget = min(512, len(fact_train_ids))
    fact_train_ids = fact_train_ids[:budget]

    q_cache = np.load("cache/qwen15.npz")
    g_cache = np.load("cache/granite2.npz")
    q_idx = {int(fid): i for i, fid in enumerate(q_cache["fact_ids"])}
    g_idx = {int(fid): i for i, fid in enumerate(g_cache["fact_ids"])}
    fact_q_pos = [int(q_cache["positions"][q_idx[fid]]) for fid in fact_train_ids]
    fact_g_pos = [int(g_cache["positions"][g_idx[fid]]) for fid in fact_train_ids]

    # Load tokenizers only (no model weights needed).
    from transformers import AutoTokenizer
    q_tok = AutoTokenizer.from_pretrained("models/qwen15", local_files_only=True)
    g_tok = AutoTokenizer.from_pretrained("models/granite2", local_files_only=True)

    # 1. WikiText-2 raw test -> hold out 64 clean paragraphs for neutral KL check first.
    wt_raw = json.loads(Path("data/wikitext2-raw-test.json").read_text())
    wt_paras = []
    seen_wt = set()
    for row in wt_raw:
        t = row["text"].strip()
        if not t or t.startswith("="):
            continue
        c = clean_wikitext(t)
        if len(c.split()) < 14 or not c.isascii():
            continue
        if c not in seen_wt:
            seen_wt.add(c)
            wt_paras.append(c)
    wt_ordered = sorted(wt_paras, key=lambda s: stable_rank(9999, s))
    neutral_kl = []
    for para in wt_ordered:
        sent = first_sentences(para, min_words=12, max_words=32)
        if sent is not None:
            q_len = len(q_tok.encode(sent))
            g_len = len(g_tok.encode(sent))
            if q_len >= 8 and g_len >= 8:
                neutral_kl.append({"text": sent, "source_para": para, "qwen_len": q_len, "granite_len": g_len})
        if len(neutral_kl) >= KL_HOLD_OUT:
            break
    kl_paras = {row["source_para"] for row in neutral_kl}
    wt_fit_pool = [p for p in wt_paras if p not in kl_paras]
    assert len(wt_fit_pool) >= budget, f"WikiText fit pool too small: {len(wt_fit_pool)}"

    # Also build natural full-sentence WikiText pool for context sensitivity check.
    wt_sent_pool = []
    for p in wt_fit_pool:
        s = first_sentences(p, min_words=8, max_words=28)
        if s is not None:
            qp = len(q_tok.encode(s)) - 1
            gp = len(g_tok.encode(s)) - 1
            if qp >= 1 and gp >= 1:
                wt_sent_pool.append({"text": s, "qwen_pos": qp, "granite_pos": gp})

    # 2. Yelp Polarity test -> clean natural short reviews balanced by label.
    yelp_raw = json.loads(Path("data/yelp-polarity-test-3000.json").read_text())
    yelp_by_label = {0: [], 1: []}
    yelp_para_by_label = {0: [], 1: []}
    seen_yelp = set()
    for row in yelp_raw:
        c = clean_yelp(row["text"])
        if not c.isascii() or len(c.split()) < 8 or c in seen_yelp:
            continue
        seen_yelp.add(c)
        lbl = int(row["label"])
        yelp_para_by_label[lbl].append(c)
        s = first_sentences(c, min_words=8, max_words=28)
        if s is not None:
            qp = len(q_tok.encode(s)) - 1
            gp = len(g_tok.encode(s)) - 1
            if qp >= 1 and gp >= 1:
                yelp_by_label[lbl].append({"text": s, "label": lbl, "qwen_pos": qp, "granite_pos": gp})

    half = budget // 2
    assert len(yelp_by_label[0]) >= half and len(yelp_by_label[1]) >= half, (
        len(yelp_by_label[0]), len(yelp_by_label[1])
    )

    neutral_by_seed = {}
    neutral_sent_by_seed = {}
    indomain_by_seed = {}
    indomain_poscut_by_seed = {}

    for seed in SEEDS:
        neutral_by_seed[str(seed)] = sample_position_matched(wt_fit_pool, fact_q_pos, q_tok, g_tok, seed)

        sent_ord = sorted(wt_sent_pool, key=lambda r: stable_rank(seed + 17, r["text"]))
        neutral_sent_by_seed[str(seed)] = sent_ord[:budget]

        neg_ord = sorted(yelp_by_label[0], key=lambda r: stable_rank(seed + 31, r["text"]))[:half]
        pos_ord = sorted(yelp_by_label[1], key=lambda r: stable_rank(seed + 31, r["text"]))[:budget - half]
        combined = neg_ord + pos_ord
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(combined))
        indomain_by_seed[str(seed)] = [combined[i] for i in perm]

        # Position-cut Yelp reviews matching factual anchor position distribution (half neg, half pos).
        neg_cut = sample_position_matched(yelp_para_by_label[0], fact_q_pos[:half], q_tok, g_tok, seed + 53)
        pos_cut = sample_position_matched(yelp_para_by_label[1], fact_q_pos[half:], q_tok, g_tok, seed + 59)
        for item in neg_cut:
            item["label"] = 0
        for item in pos_cut:
            item["label"] = 1
        cut_all = neg_cut + pos_cut
        perm2 = np.random.default_rng(seed + 61).permutation(len(cut_all))
        indomain_poscut_by_seed[str(seed)] = [cut_all[i] for i in perm2]

    out = {
        "budget": budget,
        "seeds": SEEDS,
        "source_sha256": {
            "wikitext2": hashlib.sha256(Path("data/wikitext2-raw-test.json").read_bytes()).hexdigest(),
            "yelp": hashlib.sha256(Path("data/yelp-polarity-test-3000.json").read_bytes()).hexdigest(),
            "replication": hashlib.sha256(Path("results/replication.json").read_bytes()).hexdigest(),
        },
        "factual": {
            "train_ids": fact_train_ids,
            "qwen_pos_summary": _pos_summary(fact_q_pos),
            "granite_pos_summary": _pos_summary(fact_g_pos),
            "sample_prefixes": [facts_by_id[i]["before"] + facts_by_id[i]["subject"] for i in fact_train_ids[:5]],
        },
        "neutral_kl": [{"text": r["text"], "qwen_len": r["qwen_len"], "granite_len": r["granite_len"]} for r in neutral_kl],
        "neutral": neutral_by_seed,
        "neutral_sent": neutral_sent_by_seed,
        "indomain": indomain_by_seed,
        "indomain_poscut": indomain_poscut_by_seed,
        "pool_sizes": {
            "wikitext_fit_paragraphs": len(wt_fit_pool),
            "wikitext_sentences": len(wt_sent_pool),
            "yelp_neg_sentences": len(yelp_by_label[0]),
            "yelp_pos_sentences": len(yelp_by_label[1]),
        },
    }
    dest = Path("cache/valence-corpora.json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)
    print(f"wrote {dest} (budget={budget}, pools={out['pool_sizes']})", flush=True)
    for name, items in [
        ("fact", [{"qwen_pos": q, "granite_pos": g} for q, g in zip(fact_q_pos, fact_g_pos)]),
        ("neutral[s0]", neutral_by_seed[str(SEEDS[0])]),
        ("neutral_sent[s0]", neutral_sent_by_seed[str(SEEDS[0])]),
        ("indomain[s0]", indomain_by_seed[str(SEEDS[0])]),
        ("indomain_poscut[s0]", indomain_poscut_by_seed[str(SEEDS[0])]),
    ]:
        print(
            f"  {name:20s} qwen_pos={_pos_summary([r['qwen_pos'] for r in items])}"
            f" granite_pos={_pos_summary([r['granite_pos'] for r in items])}",
            flush=True,
        )


def _pos_summary(positions):
    arr = np.asarray(positions, dtype=np.float64)
    return {
        "min": int(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 2),
    }


if __name__ == "__main__":
    build_corpora()
