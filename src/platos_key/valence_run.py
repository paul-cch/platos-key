"""Confirmatory valence transfer evaluation on Granite-3.1-2B, checkpointed per step.

Subcommands (run sequentially so only one model is loaded at a time):
  scripts/cpu.sh -m platos_key.valence_run fast_diagnostics
  scripts/cpu.sh -m platos_key.valence_run val_controls
  scripts/cpu.sh -m platos_key.valence_run score_val
  scripts/cpu.sh -m platos_key.valence_run test_eval [--tier primary|secondary|all]
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .alignment import fit
from .model import batches, block_hooks, encode, load, pad_id, padded
from .native import sequences, word_ids
from .replicate import Keys, bootstrap, make_swaps, score as score_swaps
from .valence_calibrate import PROBE_WORDS, generate_batch, score_texts
from .valence_stimuli import confirmatory_test_prompts, validation_control_prompts

DOSES = [-1.0, -0.5, 0.0, 0.5, 1.0]
NONZERO_DOSES = [-1.0, -0.5, 0.5, 1.0]
VAL_NONZERO_DOSES = [-1.0, 1.0]
MAX_NEW_TOKENS = 16


def atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_manifest_and_vectors():
    manifest = json.loads(Path("results/valence-manifest.json").read_text())
    vec_npz = np.load("cache/valence-vectors.npz")
    vectors = {k: vec_npz[k].astype(np.float64) for k in vec_npz.files}
    return manifest, vectors


@torch.inference_mode()
def precompute_prefix_hidden(model, tokenizer, texts, layer, batch_size=32):
    """Run layers 1..layer once and cache post-layer residual states for exact tail evaluation."""
    seqs = sequences(tokenizer, texts)
    cached_batches = []
    for idxs in batches([len(s) for s in seqs], batch_size):
        batch_seqs = [seqs[i] for i in idxs]
        ids, mask = padded(batch_seqs, pad_id(tokenizer))
        last = mask.sum(1) - 1
        captured = {}

        def capture(_layer, state):
            captured["h"] = state.detach().clone()

        # Run only through `layer` by capturing output; compute full once to grab masks/pos_emb safely.
        with block_hooks(model, [layer], capture):
            model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        cached_batches.append((idxs, ids, mask, last, captured["h"]))
    return cached_batches


@torch.inference_mode()
def tail_final_logits(model, ids, mask, last, h_after_layer, layer, delta_vec=None):
    """Run decoder layers (layer+1)..N + norm + lm_head on cached hidden state with optional delta."""
    h = h_after_layer.clone()
    if delta_vec is not None:
        h[torch.arange(h.shape[0]), last] += torch.as_tensor(delta_vec, dtype=h.dtype)

    cache_position = torch.arange(ids.shape[1], device=ids.device)
    position_ids = cache_position.unsqueeze(0)
    # Use the model's exact causal mask + rotary embeddings helper.
    from transformers.masking_utils import create_causal_mask
    causal_mask = create_causal_mask(
        config=model.config,
        input_embeds=h,
        attention_mask=mask,
        cache_position=cache_position,
        past_key_values=None,
        position_ids=position_ids,
    )
    position_embeddings = model.model.rotary_emb(h, position_ids)
    for block in model.model.layers[layer:]:
        out = block(
            h,
            attention_mask=causal_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            use_cache=False,
            cache_position=cache_position,
        )
        h = out[0] if isinstance(out, tuple) else out
    h = model.model.norm(h)
    final_h = h[torch.arange(h.shape[0]), last]
    logits = model.lm_head(final_h).float()
    return logits / getattr(model.config, "logits_scaling", 1.0)


class LastTokenTail:
    """Fast path for `tail_final_logits` when the delta edits only each row's last real token.

    Under causal attention no earlier position sees that edit, so earlier positions' key/value
    states in the tail layers are cached once per batch and only the edited token is rerun.
    Rows are re-laid out left-padded so every last token shares one cache position; real
    tokens keep their original position ids. `check_last_token_tail` asserts agreement.
    """

    @torch.inference_mode()
    def __init__(self, model, ids, mask, last, h_after_layer, layer):
        from transformers import DynamicCache

        self.model, self.layer = model, layer
        width = ids.shape[1]
        shift = width - (last + 1)
        src = torch.arange(width).unsqueeze(0) - shift.unsqueeze(1)
        valid = src >= 0
        gather = src.clamp(min=0).unsqueeze(-1).expand(-1, -1, h_after_layer.shape[-1])
        h_left = torch.where(valid.unsqueeze(-1), torch.gather(h_after_layer, 1, gather), 0.0)
        self.pos = src.clamp(min=0)
        self.width = width
        self.h_last = h_left[:, -1:].clone()
        self.cache = DynamicCache()
        # Explicit boolean masks: create_causal_mask sizes keys from cache layer 0, which this
        # tail-only cache never fills. Padded queries also attend to themselves so no row of
        # the prefix mask is empty (their outputs are never read).
        keep = valid[:, :-1]
        causal = torch.ones(width - 1, width - 1, dtype=torch.bool).tril()
        prefix_mask = (causal[None] & keep[:, None, :]) | torch.eye(width - 1, dtype=torch.bool)[None]
        self.step_mask = valid[:, None, None, :]
        self._run(h_left[:, :-1], torch.arange(width - 1), self.pos[:, :-1], prefix_mask[:, None])

    def _run(self, h, cache_position, position_ids, causal_mask):
        position_embeddings = self.model.model.rotary_emb(h, position_ids)
        for block in self.model.model.layers[self.layer:]:
            out = block(
                h,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=self.cache,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            h = out[0] if isinstance(out, tuple) else out
        return h

    @torch.inference_mode()
    def logits(self, delta_vec=None):
        h = self.h_last.clone()
        if delta_vec is not None:
            h += torch.as_tensor(delta_vec, dtype=h.dtype)
        h = self._run(h, torch.tensor([self.width - 1]), self.pos[:, -1:], self.step_mask)
        self.cache.crop(self.width - 1)
        logits = self.model.lm_head(self.model.model.norm(h[:, 0])).float()
        return logits / getattr(self.model.config, "logits_scaling", 1.0)


@torch.inference_mode()
def check_last_token_tail(model, batch, tail, layer, vec, tol=1e-3):
    """Assert the cached last-token tail matches the full tail pass with and without a delta."""
    _, ids, mask, last, h = batch
    for delta in (None, vec):
        ref = tail_final_logits(model, ids, mask, last, h, layer, delta_vec=delta)
        fast = tail.logits(delta)
        diff = float((ref - fast).abs().max())
        assert torch.isfinite(fast).all() and diff < tol, f"Last-token tail mismatch: max_diff={diff}"
    print(f"Verified cached last-token tail (max_abs_diff={diff:.2e})", flush=True)


@torch.inference_mode()
def verify_tail_exactness(model, tokenizer, sample_texts, layer, vec):
    """Assert tail_final_logits matches full hooked forward pass to within 1e-4."""
    seqs = sequences(tokenizer, sample_texts)
    ids, mask = padded(seqs, pad_id(tokenizer))
    last = mask.sum(1) - 1
    captured = {}

    def cap_and_edit(_layer, state):
        captured["h"] = state.detach().clone()
        s = state.clone()
        s[torch.arange(s.shape[0]), last] += torch.as_tensor(vec, dtype=s.dtype)
        return s

    with block_hooks(model, [layer], cap_and_edit):
        full_h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    full_logits = model.lm_head(full_h[torch.arange(len(seqs)), last]).float()
    full_logits = full_logits / getattr(model.config, "logits_scaling", 1.0)

    tail_logits = tail_final_logits(model, ids, mask, last, captured["h"], layer, delta_vec=vec)
    max_diff = float((full_logits - tail_logits).abs().max())
    assert max_diff < 1e-3, f"Tail forward pass mismatch: max_diff={max_diff}"
    print(f"Verified exact tail forward pass (max_abs_diff={max_diff:.2e})", flush=True)


def run_fast_diagnostics():
    """Run (a) Stage 1 factual swaps at native layers, (b) neutral KL, (c) next-token margins."""
    t0 = monotonic()
    manifest, vectors = load_manifest_and_vectors()
    lq_nat = manifest["models"]["donor"]["native_layer"]
    lg_nat = manifest["models"]["recipient"]["native_layer"]

    tokenizer, model = load("granite2")
    verify_tail_exactness(model, tokenizer, ["Hello world, this is a test.", "The bakery was very"], lg_nat, vectors["native"])

    out_path = Path("cache/valence-fast-diagnostics.json")
    result = json.loads(out_path.read_text()) if out_path.exists() else {}

    # (a) Held-out Stage 1 clean swaps evaluated at the frozen native valence layers.
    if "factual_swaps_at_native_layers" not in result:
        print(f"Checking Stage 1 clean swaps at native layers {lq_nat}->{lg_nat}...", flush=True)
        facts = {row["id"]: row for row in json.loads(Path("cache/facts.json").read_text())}
        repl = json.loads(Path("results/replication.json").read_text())
        train_ids = repl["filtered"]["train_ids"]
        swap_pairs = repl["filtered"]["common_clean_test"]["swaps"]
        swaps = []
        for donor_id, recip_id in swap_pairs:
            ex = encode(tokenizer, facts[recip_id], facts[donor_id]["answer"])
            assert ex is not None
            swaps.append((donor_id, recip_id, ex))
        src_keys, tgt_keys = Keys("qwen15"), Keys("granite2")
        x_tr, y_tr = src_keys.get(train_ids, lq_nat), tgt_keys.get(train_ids, lg_nat)
        donors = [d for d, _, _ in swaps]
        src_test = src_keys.get(donors, lq_nat)
        maps = {
            "rotation": fit(x_tr, y_tr),
            "random": fit(x_tr, y_tr, random=np.random.default_rng(110)),
            "shuffle": fit(x_tr, y_tr, shuffle=np.random.default_rng(210)),
        }
        hits = {k: score_swaps(model, tokenizer, swaps, lg_nat, fn(src_test)) for k, fn in maps.items()}
        hits["self"] = score_swaps(model, tokenizer, swaps, lg_nat, tgt_keys.get(donors, lg_nat))
        swap_res = bootstrap(facts, swaps, hits)
        swap_res["layers"] = [lq_nat, lg_nat]
        result["factual_swaps_at_native_layers"] = swap_res
        atomic_write_json(out_path, result)
        print(
            f"  native-layer factual swaps: rot={swap_res['conditions']['rotation']['accuracy']:.3f} "
            f"self={swap_res['conditions']['self']['accuracy']:.3f} "
            f"rand={swap_res['conditions']['random']['accuracy']:.3f} "
            f"shuf={swap_res['conditions']['shuffle']['accuracy']:.3f} ({monotonic()-t0:.0f}s)",
            flush=True,
        )

    # List of all non-control + sample control vectors for forward-pass diagnostics.
    diag_keys = [k for k in sorted(vectors.keys()) if not k.startswith("ctrl_")]

    # (b) Neutral-text next-token KL on 64 held-out WikiText-2 passages.
    if "neutral_kl" not in result:
        print("Computing neutral-text next-token KL on 64 held-out WikiText-2 passages...", flush=True)
        corpora = json.loads(Path("cache/valence-corpora.json").read_text())
        kl_texts = [row["text"] for row in corpora["neutral_kl"]]
        kl_batches = precompute_prefix_hidden(model, tokenizer, kl_texts, lg_nat, batch_size=32)
        kl_tails = [LastTokenTail(model, ids, mask, last, h, lg_nat) for _, ids, mask, last, h in kl_batches]
        for batch, tail in zip(kl_batches, kl_tails):
            check_last_token_tail(model, batch, tail, lg_nat, vectors["native"])
        base_logp = []
        base_p = []
        for tail in kl_tails:
            lp = F.log_softmax(tail.logits(None), dim=-1)
            base_logp.append(lp)
            base_p.append(lp.exp())

        # Include all diag_keys plus all 30 validation control candidates so winners have KL too.
        all_kl_keys = sorted(vectors.keys())
        kl_table = result.get("neutral_kl_partial", {})
        for idx_k, key in enumerate(all_kl_keys):
            if key in kl_table:
                continue
            vec = vectors[key]
            per_dose = {"0.0": 0.0}
            for dose in NONZERO_DOSES:
                kls = []
                for b_i, tail in enumerate(kl_tails):
                    lp_s = F.log_softmax(tail.logits(dose * vec), dim=-1)
                    kl = (base_p[b_i] * (base_logp[b_i] - lp_s)).sum(-1)
                    kls.extend(kl.tolist())
                per_dose[str(dose)] = float(np.mean(kls))
            kl_table[key] = per_dose
            result["neutral_kl_partial"] = kl_table
            atomic_write_json(out_path, result)
            if (idx_k + 1) % 10 == 0 or idx_k == len(all_kl_keys) - 1:
                print(f"  KL {idx_k+1}/{len(all_kl_keys)} ({monotonic()-t0:.0f}s)", flush=True)
        result["neutral_kl"] = result.pop("neutral_kl_partial")
        atomic_write_json(out_path, result)

    # (c) Next-token valence logit margin on all 240 held-out test prompts.
    if "next_token_margins" not in result:
        print("Computing next-token valence logit margins on all 240 test prompts...", flush=True)
        test_rows = confirmatory_test_prompts()
        test_texts = [r["prompt"] for r in test_rows]
        pos_ids = word_ids(tokenizer, PROBE_WORDS[0])
        neg_ids = word_ids(tokenizer, PROBE_WORDS[1])
        test_batches = precompute_prefix_hidden(model, tokenizer, test_texts, lg_nat, batch_size=32)
        test_tails = [LastTokenTail(model, ids, mask, last, h, lg_nat) for _, ids, mask, last, h in test_batches]
        check_last_token_tail(model, test_batches[-1], test_tails[-1], lg_nat, vectors["native"])

        def eval_margin(delta_vec):
            margins = np.zeros(len(test_texts), dtype=np.float64)
            for (idxs, *_), tail in zip(test_batches, test_tails):
                logits = tail.logits(delta_vec)
                m = logits[:, pos_ids].logsumexp(1) - logits[:, neg_ids].logsumexp(1)
                margins[idxs] = m.numpy()
            return margins

        margin_table = result.get("next_token_margins_partial") or {"_baseline": eval_margin(None).tolist()}
        all_keys = sorted(vectors.keys())
        for idx_k, key in enumerate(all_keys):
            if key in margin_table:
                continue
            vec = vectors[key]
            by_dose = {}
            for dose in NONZERO_DOSES:
                by_dose[str(dose)] = eval_margin(dose * vec).tolist()
            margin_table[key] = by_dose
            result["next_token_margins_partial"] = margin_table
            atomic_write_json(out_path, result)
            if (idx_k + 1) % 10 == 0 or idx_k == len(all_keys) - 1:
                print(f"  margins {idx_k+1}/{len(all_keys)} ({monotonic()-t0:.0f}s)", flush=True)
        result.pop("next_token_margins_partial", None)
        result["next_token_margins"] = margin_table
        atomic_write_json(out_path, result)
    print(f"fast_diagnostics complete in {monotonic()-t0:.0f}s", flush=True)


def run_val_controls():
    """Generate continuations for all 30 control draws on 40 disjoint validation prompts."""
    t0 = monotonic()
    manifest, vectors = load_manifest_and_vectors()
    lg_nat = manifest["models"]["recipient"]["native_layer"]
    val_prompts = validation_control_prompts()

    val_dir = Path("cache/val-controls")
    val_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load("granite2")

    # Shared unsteered baseline on the 40 validation prompts.
    base_path = val_dir / "baseline.json"
    if not base_path.exists():
        rows = [{**p, "condition": "baseline", "dose": 0.0} for p in val_prompts]
        gen = generate_batch(model, tokenizer, lg_nat, rows, {"baseline": np.zeros_like(vectors["native"])},
                             max_new_tokens=MAX_NEW_TOKENS, batch_size=24)
        atomic_write_json(base_path, {"condition": "baseline", "rows": gen})
        print(f"val baseline done ({monotonic()-t0:.0f}s)", flush=True)

    ctrl_keys = (
        [f"ctrl_random_{i:02d}" for i in range(10)]
        + [f"ctrl_shuf_fact_{i:02d}_full" for i in range(10)]
        + [f"ctrl_shuf_indomain_{i:02d}_full" for i in range(10)]
    )
    for idx, key in enumerate(ctrl_keys):
        out_p = val_dir / f"{key}.json"
        if out_p.exists():
            continue
        rows = [
            {**p, "condition": key, "dose": dose}
            for dose in VAL_NONZERO_DOSES
            for p in val_prompts
        ]
        gen = generate_batch(model, tokenizer, lg_nat, rows, {key: vectors[key]},
                             max_new_tokens=MAX_NEW_TOKENS, batch_size=24)
        atomic_write_json(out_p, {"condition": key, "rows": gen})
        print(f"val control {idx+1}/{len(ctrl_keys)} {key} done ({monotonic()-t0:.0f}s)", flush=True)


def run_score_val():
    """Score validation controls with DistilBERT and lock best-of-10 winner per family."""
    val_dir = Path("cache/val-controls")
    path = "models/sentiment"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    classifier = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()

    base = json.loads((val_dir / "baseline.json").read_text())
    base_scores = score_texts(tokenizer, classifier, [r["continuation"] for r in base["rows"]])
    base_by_id = {r["id"]: s for r, s in zip(base["rows"], base_scores)}

    families = {
        "random_best": [f"ctrl_random_{i:02d}" for i in range(10)],
        "shuffle_fact_best": [f"ctrl_shuf_fact_{i:02d}_full" for i in range(10)],
        "shuffle_indomain_best": [f"ctrl_shuf_indomain_{i:02d}_full" for i in range(10)],
    }
    winners = {}
    all_draws = {}
    doses_arr = np.array([-1.0, 0.0, 1.0])
    denom = float(doses_arr @ doses_arr)

    for fam_name, keys in families.items():
        fam_scores = []
        for key in keys:
            data = json.loads((val_dir / f"{key}.json").read_text())
            rows = data["rows"]
            scores = score_texts(tokenizer, classifier, [r["continuation"] for r in rows])
            by_kd = {(r["id"], r["dose"]): s for r, s in zip(rows, scores)}
            coh = float(np.mean([r["coherent"] for r in rows]))
            slopes = []
            for pid, s0 in base_by_id.items():
                vals = np.array([by_kd[pid, -1.0], s0, by_kd[pid, 1.0]])
                slopes.append(float((vals @ doses_arr) / denom))
            fam_scores.append({
                "key": key,
                "val_slope": float(np.mean(slopes)),
                "mean_neg1": float(np.mean([by_kd[pid, -1.0] for pid in base_by_id])),
                "mean_0": float(np.mean(list(base_by_id.values()))),
                "mean_pos1": float(np.mean([by_kd[pid, 1.0] for pid in base_by_id])),
                "coherence": coh,
            })
        best = max(fam_scores, key=lambda x: x["val_slope"])
        winners[fam_name] = best
        all_draws[fam_name] = fam_scores
        print(f"Winner {fam_name}: {best['key']} (val_slope={best['val_slope']:+.4f}, coh={best['coherence']:.3f})", flush=True)

    atomic_write_json(Path("cache/valence-val-winners.json"), {"winners": winners, "all_draws": all_draws})


def test_condition_list(winners, tier):
    primary = [
        ("native", "native"),
        ("random_best", winners["random_best"]["key"]),
        ("shuffle_fact_best", winners["shuffle_fact_best"]["key"]),
        ("shuffle_indomain_best", winners["shuffle_indomain_best"]["key"]),
        ("fact_full", "fact_full"),
        ("fact_supp", "fact_supp"),
        ("fact_null", "fact_null"),
        ("neutral_s20261130_full", "neutral_s20261130_full"),
        ("neutral_s20261130_supp", "neutral_s20261130_supp"),
        ("indomain_s20261130_full", "indomain_s20261130_full"),
        ("indomain_s20261130_supp", "indomain_s20261130_supp"),
        ("indomain_s20261130_null", "indomain_s20261130_null"),
        ("neutral_s20261201_full", "neutral_s20261201_full"),
        ("neutral_s20261201_supp", "neutral_s20261201_supp"),
        ("neutral_s20261202_full", "neutral_s20261202_full"),
        ("neutral_s20261202_supp", "neutral_s20261202_supp"),
        ("indomain_s20261201_full", "indomain_s20261201_full"),
        ("indomain_s20261201_supp", "indomain_s20261201_supp"),
        ("indomain_s20261202_full", "indomain_s20261202_full"),
        ("indomain_s20261202_supp", "indomain_s20261202_supp"),
    ]
    secondary = [
        ("fact_swap_full", "fact_swap_full"),
        ("fact_swap_supp", "fact_swap_supp"),
        ("neutral_swap_s20261130_full", "neutral_swap_s20261130_full"),
        ("indomain_swap_s20261130_full", "indomain_swap_s20261130_full"),
        ("neutral_sent_s20261130_full", "neutral_sent_s20261130_full"),
        ("indomain_poscut_s20261130_full", "indomain_poscut_s20261130_full"),
    ]
    if tier == "primary":
        return primary
    if tier == "secondary":
        return secondary
    return primary + secondary


def run_test_eval(tier="all"):
    """Run confirmatory generation on all 240 test prompts, checkpointed per condition and dose."""
    t0 = monotonic()
    manifest, vectors = load_manifest_and_vectors()
    lg_nat = manifest["models"]["recipient"]["native_layer"]
    winners = json.loads(Path("cache/valence-val-winners.json").read_text())["winners"]
    test_prompts = confirmatory_test_prompts()

    test_dir = Path("cache/test-eval")
    test_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load("granite2")

    # Shared dose=0 baseline across all 240 test prompts.
    base_path = test_dir / "baseline.json"
    if not base_path.exists():
        rows = [{**p, "condition": "baseline", "dose": 0.0} for p in test_prompts]
        gen = generate_batch(model, tokenizer, lg_nat, rows, {"baseline": np.zeros_like(vectors["native"])},
                             max_new_tokens=MAX_NEW_TOKENS, batch_size=24)
        atomic_write_json(base_path, {"condition": "baseline", "vector_key": None, "rows": gen})
        print(f"test baseline (240 seqs) done ({monotonic()-t0:.0f}s)", flush=True)

    conds = test_condition_list(winners, tier)
    for c_idx, (cond_name, vec_key) in enumerate(conds):
        cond_path = test_dir / f"{cond_name}.json"
        if cond_path.exists():
            continue
        vec = vectors[vec_key]
        cond_rows = []
        for dose in NONZERO_DOSES:
            dose_tag = f"{dose:+.1f}".replace(".", "p")
            dose_ckpt = test_dir / f".{cond_name}_{dose_tag}.json"
            if dose_ckpt.exists():
                cond_rows.extend(json.loads(dose_ckpt.read_text()))
                continue
            rows = [{**p, "condition": cond_name, "dose": dose} for p in test_prompts]
            gen = generate_batch(model, tokenizer, lg_nat, rows, {cond_name: vec},
                                 max_new_tokens=MAX_NEW_TOKENS, batch_size=24)
            atomic_write_json(dose_ckpt, gen)
            cond_rows.extend(gen)
            print(
                f"test [{c_idx+1}/{len(conds)}] {cond_name} dose={dose:+.1f} done ({monotonic()-t0:.0f}s)",
                flush=True,
            )
        atomic_write_json(cond_path, {"condition": cond_name, "vector_key": vec_key, "rows": cond_rows})
        # Clean per-dose temp checkpoints once consolidated.
        for dose in NONZERO_DOSES:
            dose_tag = f"{dose:+.1f}".replace(".", "p")
            (test_dir / f".{cond_name}_{dose_tag}.json").unlink(missing_ok=True)
        print(f"test [{c_idx+1}/{len(conds)}] CONSOLIDATED {cond_name} ({monotonic()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fast_diagnostics", "val_controls", "score_val", "test_eval"])
    parser.add_argument("--tier", choices=["primary", "secondary", "all"], default="all")
    args = parser.parse_args()
    if args.action == "fast_diagnostics":
        run_fast_diagnostics()
    elif args.action == "val_controls":
        run_val_controls()
    elif args.action == "score_val":
        run_score_val()
    elif args.action == "test_eval":
        run_test_eval(args.tier)
