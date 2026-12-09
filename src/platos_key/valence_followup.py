"""Exploratory follow-ups to the confirmatory valence run (approved by Paul on 9 December 2026).

None of these analyses is preregistered. They reuse the frozen manifest, panels, doses,
classifier and bootstrap from the confirmatory run.

1. Pinned-subspace controls for `fact_supp`: random directions inside the recipient
   subspace that the supported fact map can reach, and supported parts of shuffled-pair
   fact maps. Each family is selected best-of-10 on the 40-prompt validation panel.
2. More review nullspace draws: the SVD completions for the other two Yelp samples and
   three completions of the first sample's map drawn at random from the whole set of
   Procrustes optima (any orthonormal frame orthogonal to the pinned recipient subspace).
3. Geometric similarity against transfer: the orthogonal Procrustes (nuclear-norm)
   similarity used by Poli and Thomas, set against Stage 1 swap accuracy across layer
   pairs and against valence next-token margin retention across candidate layer pairs.

Subcommands, run in order so only one model is loaded at a time:
  scripts/cpu.sh -m platos_key.valence_followup vectors
  scripts/cpu.sh -m platos_key.valence_followup extract qwen15
  scripts/cpu.sh -m platos_key.valence_followup extract granite2
  scripts/cpu.sh -m platos_key.valence_followup margins
  scripts/cpu.sh -m platos_key.valence_followup val_controls
  scripts/cpu.sh -m platos_key.valence_followup score_val
  scripts/cpu.sh -m platos_key.valence_followup test_eval
  scripts/cpu.sh -m platos_key.valence_followup analyze
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.linalg import svd
from scipy.stats import spearmanr

from .alignment import fit, fit_analyzed
from .native import match_norm

SEEDS = ["20261130", "20261201", "20261202"]
Q_CANDS = [7, 11, 15, 19, 22]
G_CANDS = [10, 16, 22, 27, 32]
DOSES = [-1.0, -0.5, 0.0, 0.5, 1.0]
NONZERO_DOSES = [-1.0, -0.5, 0.5, 1.0]
VAL_NONZERO_DOSES = [-1.0, 1.0]
MAX_NEW_TOKENS = 16
N_DRAWS = 10
N_NULLQ = 3

VEC_PATH = Path("cache/followup-vectors.npz")
GEOM_PATH = Path("cache/followup-geometry.json")
VAL_DIR = Path("cache/followup-val")
TEST_DIR = Path("cache/followup-test")
WINNERS_PATH = Path("cache/followup-val-winners.json")
MARGINS_PATH = Path("cache/followup-margins.json")


def atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


_FACT_CACHE = {}


def fact_states(name, ids, layer):
    if name not in _FACT_CACHE:
        with np.load(f"cache/{name}.npz") as data:
            _FACT_CACHE[name] = ({int(fid): i for i, fid in enumerate(data["fact_ids"])}, data["keys"])
    idx, keys = _FACT_CACHE[name]
    return keys[[idx[int(f)] for f in ids], layer - 1].astype(np.float64)


def anchor_states(path, texts, layer):
    data = np.load(path, allow_pickle=True)
    idx = {t: i for i, t in enumerate(data["texts"])}
    return data[f"L{layer}"][[idx[t] for t in texts]].astype(np.float64)


# ---------------------------------------------------------------- vectors (no model)

def build_vectors():
    """Build follow-up steering vectors and check that the frozen ones reproduce exactly."""
    from .valence_freeze import get_fact_matrix, get_matrix, load_anchor_lookup

    manifest = json.loads(Path("results/valence-manifest.json").read_text())
    lq = manifest["models"]["donor"]["native_layer"]
    lg = manifest["models"]["recipient"]["native_layer"]
    frozen = np.load("cache/valence-vectors.npz")
    corpora = json.loads(Path("cache/valence-corpora.json").read_text())
    d_donor = np.load("cache/valence-directions-qwen15.npz")[f"L{lq}"].astype(np.float64)
    d_native = np.load("cache/valence-directions-granite2.npz")[f"L{lg}"].astype(np.float64)
    assert np.allclose(frozen["native"], d_native)

    x_fact = get_fact_matrix("qwen15", corpora["factual"]["train_ids"], lq)
    y_fact = get_fact_matrix("granite2", corpora["factual"]["train_ids"], lg)
    q_idx, q_mats = load_anchor_lookup("qwen15", [lq])
    g_idx, g_mats = load_anchor_lookup("granite2", [lg])

    vectors, geometry = {}, {}

    # Fact map: reproduce fact_supp, then define the reachable recipient subspace span(V_r).
    an = fit_analyzed(x_fact, y_fact, rtol=1e-8)
    v_supp = match_norm(an.supported.displacement(d_donor), d_native)
    assert np.allclose(v_supp, frozen["fact_supp"]), "fact_supp does not reproduce"
    r = an.rank
    vr = an.vt_cross[:r]  # rows span the recipient subspace the supported map lands in
    assert abs(np.linalg.norm(v_supp @ vr.T) - np.linalg.norm(v_supp)) < 1e-8 * np.linalg.norm(v_supp)
    geometry["fact_supported_rank"] = r

    for i in range(N_DRAWS):
        # 1a. Random direction inside span(V_r), norm-matched. Equivalent in distribution to a
        # random donor direction sent through the supported fact map.
        g = np.random.default_rng(4000 + i).normal(size=len(d_native))
        v = match_norm((g @ vr.T) @ vr, d_native)
        key = f"ctrl_random_supp_{i:02d}"
        vectors[key] = v
        geometry[key] = {"seed": 4000 + i, "cosine_native": cosine(v, d_native)}

        # 1b. Supported part of the same shuffled-pair fact maps as the frozen controls.
        an_s = fit_analyzed(x_fact, y_fact, rtol=1e-8, shuffle=np.random.default_rng(2000 + i))
        full = match_norm(an_s.full.displacement(d_donor), d_native)
        assert np.allclose(full, frozen[f"ctrl_shuf_fact_{i:02d}_full"]), f"shuffle {i} does not reproduce"
        v = match_norm(an_s.supported.displacement(d_donor), d_native)
        key = f"ctrl_shuf_fact_supp_{i:02d}"
        vectors[key] = v
        geometry[key] = {"seed": 2000 + i, "rank": an_s.rank, "cosine_native": cosine(v, d_native)}

    # 2. Review nullspace draws.
    for s in SEEDS:
        x = get_matrix(q_idx, q_mats, lq, corpora["indomain"][s])
        y = get_matrix(g_idx, g_mats, lg, corpora["indomain"][s])
        an_i = fit_analyzed(x, y, rtol=1e-8)
        v = match_norm(an_i.nullspace.displacement(d_donor), d_native)
        if s == SEEDS[0]:
            assert np.allclose(v, frozen[f"indomain_s{s}_null"]), "indomain null does not reproduce"
            # Random completions drawn from the whole set of Procrustes optima:
            # R = U_r V_r^T + U_perp W^T, with W a random orthonormal k-frame orthogonal to V_r.
            u_perp, vt_r = an_i.u_cross[:, an_i.rank:], an_i.vt_cross[:an_i.rank]
            k = u_perp.shape[1]
            for j in range(N_NULLQ):
                g = np.random.default_rng(5000 + j).standard_normal((len(d_native), k))
                g -= vt_r.T @ (vt_r @ g)
                w, rr = np.linalg.qr(g)
                w = w * np.where(np.diag(rr) < 0, -1, 1)
                r_full = an_i.u_cross[:, :an_i.rank] @ vt_r + u_perp @ w.T
                assert np.allclose(r_full @ r_full.T, np.eye(len(d_donor)), atol=1e-8)
                vq = match_norm(an_i.full.scale * ((d_donor @ u_perp) @ w.T), d_native)
                key = f"indomain_s{s}_nullq{j}"
                vectors[key] = vq
                geometry[key] = {"seed": 5000 + j, "rank": an_i.rank, "null_dim": k,
                                 "cosine_native": cosine(vq, d_native)}
        else:
            key = f"indomain_s{s}_null"
            vectors[key] = v
            geometry[key] = {"rank": an_i.rank, "cosine_native": cosine(v, d_native)}
        geometry[f"indomain_s{s}_null_svd"] = {"rank": an_i.rank, "cosine_native": cosine(v, d_native)}

    np.savez(VEC_PATH.with_suffix(".tmp.npz"), **vectors)
    VEC_PATH.with_suffix(".tmp.npz").replace(VEC_PATH)
    atomic_write_json(GEOM_PATH, geometry)
    for k, g in geometry.items():
        if isinstance(g, dict):
            print(f"{k}: cos_native={g['cosine_native']:+.4f}", flush=True)
    print(f"Saved {len(vectors)} vectors to {VEC_PATH}", flush=True)


def load_vectors():
    with np.load(VEC_PATH) as z:
        return {k: z[k].astype(np.float64) for k in z.files}


# ---------------------------------------------------------------- extraction (one model)

@torch.inference_mode()
def extract(name):
    """Final-token states for the first Yelp sample at every candidate layer."""
    from .model import load
    from .valence_calibrate import extract_unique_anchor_states

    corpora = json.loads(Path("cache/valence-corpora.json").read_text())
    texts = [row["text"] for row in corpora["indomain"][SEEDS[0]]]
    layers = Q_CANDS if name == "qwen15" else G_CANDS
    out = Path(f"cache/followup-anchors-{name}.npz")
    if out.exists():
        print(f"{out} exists", flush=True)
        return
    tokenizer, model = load(name)
    states = extract_unique_anchor_states(model, tokenizer, texts, layers, Path(f"cache/followup-anchors-{name}"))
    # Cross-check against the frozen anchor cache at the native layer.
    nat = 22 if name == "qwen15" else 27
    ref = anchor_states(f"cache/valence-anchors-{name}.npz", texts, nat)
    diff = float(np.abs(states[nat] - ref).max() / np.abs(ref).max())
    print(f"[{name}] native-layer anchor relative max diff vs frozen cache: {diff:.2e}", flush=True)
    assert diff < 1e-3
    np.savez(out.with_suffix(".tmp.npz"), texts=np.array(texts, dtype=object),
             **{f"L{layer}": states[layer] for layer in layers})
    out.with_suffix(".tmp.npz").replace(out)


# ---------------------------------------------------------------- next-token margins (Granite)

@torch.inference_mode()
def margins():
    """Next-token margins: follow-up vectors at the native layer, and a candidate layer grid."""
    from .model import load
    from .native import word_ids
    from .valence_calibrate import PROBE_WORDS
    from .valence_run import LastTokenTail, check_last_token_tail, precompute_prefix_hidden
    from .valence_stimuli import confirmatory_test_prompts

    t0 = monotonic()
    result = json.loads(MARGINS_PATH.read_text()) if MARGINS_PATH.exists() else {}
    prompts = confirmatory_test_prompts()
    texts = [p["prompt"] for p in prompts]
    corpora = json.loads(Path("cache/valence-corpora.json").read_text())
    fact_ids = corpora["factual"]["train_ids"]
    review_texts = [row["text"] for row in corpora["indomain"][SEEDS[0]]]
    q_dirs = np.load("cache/valence-directions-qwen15.npz")
    g_dirs = np.load("cache/valence-directions-granite2.npz")
    fvec = load_vectors()

    tokenizer, model = load("granite2")
    pos_ids, neg_ids = word_ids(tokenizer, PROBE_WORDS[0]), word_ids(tokenizer, PROBE_WORDS[1])

    for lg in G_CANDS:
        tag = f"L{lg}"
        if tag in result:
            continue
        d_native = g_dirs[tag].astype(np.float64)
        vecs = {"native": d_native,
                "random": match_norm(np.random.default_rng(6000 + lg).normal(size=len(d_native)), d_native)}
        for lq in Q_CANDS:
            d_donor = q_dirs[f"L{lq}"].astype(np.float64)
            pairs = {
                "fact": (fact_states("qwen15", fact_ids, lq), fact_states("granite2", fact_ids, lg)),
                "review": (anchor_states("cache/followup-anchors-qwen15.npz", review_texts, lq),
                           anchor_states("cache/followup-anchors-granite2.npz", review_texts, lg)),
            }
            for corpus, (x, y) in pairs.items():
                vecs[f"{corpus}_q{lq}"] = match_norm(fit(x, y).displacement(d_donor), d_native)
        if lg == 27:
            vecs.update({f"fu_{k}": v for k, v in fvec.items()})

        batches_ = precompute_prefix_hidden(model, tokenizer, texts, lg, batch_size=32)
        tails = [LastTokenTail(model, ids, mask, last, h, lg) for _, ids, mask, last, h in batches_]
        check_last_token_tail(model, batches_[-1], tails[-1], lg, d_native)

        def eval_margin(delta):
            out = np.zeros(len(texts))
            for (idxs, *_), tail in zip(batches_, tails):
                logits = tail.logits(delta)
                out[idxs] = (logits[:, pos_ids].logsumexp(1) - logits[:, neg_ids].logsumexp(1)).numpy()
            return out

        table = {"_baseline": eval_margin(None).tolist(), "_cos": {}}
        doses = NONZERO_DOSES if lg == 27 else VAL_NONZERO_DOSES
        for key, v in vecs.items():
            table[key] = {str(d): eval_margin(d * v).tolist() for d in doses}
            table["_cos"][key] = cosine(v, d_native)
        result[tag] = table
        atomic_write_json(MARGINS_PATH, result)
        del batches_, tails
        print(f"margins {tag}: {len(vecs)} vectors ({monotonic()-t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- generation (Granite)

def val_keys():
    return [f"ctrl_random_supp_{i:02d}" for i in range(N_DRAWS)] + \
           [f"ctrl_shuf_fact_supp_{i:02d}" for i in range(N_DRAWS)]


@torch.inference_mode()
def val_controls():
    from .model import load
    from .valence_calibrate import generate_batch
    from .valence_stimuli import validation_control_prompts

    t0 = monotonic()
    lg = json.loads(Path("results/valence-manifest.json").read_text())["models"]["recipient"]["native_layer"]
    vectors = load_vectors()
    prompts = validation_control_prompts()
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load("granite2")
    keys = val_keys()
    for idx, key in enumerate(keys):
        out = VAL_DIR / f"{key}.json"
        if out.exists():
            continue
        rows = [{**p, "condition": key, "dose": d} for d in VAL_NONZERO_DOSES for p in prompts]
        gen = generate_batch(model, tokenizer, lg, rows, {key: vectors[key]}, max_new_tokens=MAX_NEW_TOKENS, batch_size=24)
        atomic_write_json(out, {"condition": key, "rows": gen})
        print(f"val {idx+1}/{len(keys)} {key} ({monotonic()-t0:.0f}s)", flush=True)


def score_val():
    """Best-of-10 per family on validation slope, same rule as the confirmatory controls."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from .valence_calibrate import score_texts

    tok = AutoTokenizer.from_pretrained("models/sentiment", local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained("models/sentiment", local_files_only=True).eval()
    base = json.loads(Path("cache/val-controls/baseline.json").read_text())["rows"]
    base_scores = score_texts(tok, clf, [r["continuation"] for r in base])
    base_by_id = {r["id"]: s for r, s in zip(base, base_scores)}
    x = np.array([-1.0, 0.0, 1.0])
    winners, draws = {}, {}
    for fam, prefix in [("random_supp_best", "ctrl_random_supp_"), ("shuffle_fact_supp_best", "ctrl_shuf_fact_supp_")]:
        recs = []
        for i in range(N_DRAWS):
            key = f"{prefix}{i:02d}"
            rows = json.loads((VAL_DIR / f"{key}.json").read_text())["rows"]
            scores = score_texts(tok, clf, [r["continuation"] for r in rows])
            by = {(r["id"], r["dose"]): s for r, s in zip(rows, scores)}
            slopes = [float(np.array([by[p, -1.0], s0, by[p, 1.0]]) @ x / 2.0) for p, s0 in base_by_id.items()]
            recs.append({"key": key, "val_slope": float(np.mean(slopes)),
                         "coherence": float(np.mean([r["coherent"] for r in rows]))})
        winners[fam] = max(recs, key=lambda r: r["val_slope"])
        draws[fam] = recs
        print(f"{fam}: {winners[fam]['key']} val_slope={winners[fam]['val_slope']:+.4f}", flush=True)
    atomic_write_json(WINNERS_PATH, {"winners": winners, "all_draws": draws})


def test_conditions():
    w = json.loads(WINNERS_PATH.read_text())["winners"]
    return [("random_supp_best", w["random_supp_best"]["key"]),
            ("shuffle_fact_supp_best", w["shuffle_fact_supp_best"]["key"]),
            ("indomain_s20261201_null", "indomain_s20261201_null"),
            ("indomain_s20261202_null", "indomain_s20261202_null")] + \
           [(f"indomain_s20261130_nullq{j}", f"indomain_s20261130_nullq{j}") for j in range(N_NULLQ)]


@torch.inference_mode()
def test_eval():
    from .model import load
    from .valence_calibrate import generate_batch
    from .valence_stimuli import confirmatory_test_prompts

    t0 = monotonic()
    lg = json.loads(Path("results/valence-manifest.json").read_text())["models"]["recipient"]["native_layer"]
    vectors = load_vectors()
    prompts = confirmatory_test_prompts()
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load("granite2")
    conds = test_conditions()
    for c_idx, (name, key) in enumerate(conds):
        path = TEST_DIR / f"{name}.json"
        if path.exists():
            continue
        rows_all = []
        for d in NONZERO_DOSES:
            ck = TEST_DIR / f".{name}_{d:+.1f}.json"
            if ck.exists():
                rows_all.extend(json.loads(ck.read_text()))
                continue
            rows = [{**p, "condition": name, "dose": d} for p in prompts]
            gen = generate_batch(model, tokenizer, lg, rows, {name: vectors[key]}, max_new_tokens=MAX_NEW_TOKENS, batch_size=24)
            atomic_write_json(ck, gen)
            rows_all.extend(gen)
            print(f"test [{c_idx+1}/{len(conds)}] {name} dose={d:+.1f} ({monotonic()-t0:.0f}s)", flush=True)
        atomic_write_json(path, {"condition": name, "vector_key": key, "rows": rows_all})
        for d in NONZERO_DOSES:
            (TEST_DIR / f".{name}_{d:+.1f}.json").unlink(missing_ok=True)
        print(f"test [{c_idx+1}/{len(conds)}] CONSOLIDATED {name} ({monotonic()-t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- geometry (no model)

def procrustes_similarity(x, y):
    """Nuclear-norm orthogonal Procrustes similarity of centred, Frobenius-normalised states."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    x /= np.linalg.norm(x)
    y /= np.linalg.norm(y)
    # With x^T = q r, x^T y = q (r y), so the singular values of x^T y equal those of r y.
    _, r = np.linalg.qr(x.T)
    return float(svd(r @ y, compute_uv=False).sum())


def heldout_r2(x, y, folds=5, seed=0):
    """Cross-validated share of recipient variance explained by the centred, scaled rotation."""
    idx = np.random.default_rng(seed).permutation(len(x))
    err = tot = 0.0
    for k in range(folds):
        te = idx[k::folds]
        tr = np.setdiff1d(idx, te)
        a = fit(x[tr], y[tr])
        pred = a(x[te])
        err += float(((pred - y[te]) ** 2).sum())
        tot += float(((y[te] - y[tr].mean(0)) ** 2).sum())
    return 1.0 - err / tot


def similarity_record(x, y, n_null=3):
    sim = procrustes_similarity(x, y)
    nulls = [procrustes_similarity(x, y[np.random.default_rng(7000 + i).permutation(len(y))]) for i in range(n_null)]
    return {"procrustes_sim": sim, "null_sim": float(np.mean(nulls)), "excess_sim": sim - float(np.mean(nulls)),
            "heldout_r2": heldout_r2(x, y)}


# ---------------------------------------------------------------- analysis

def analyze():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from .valence_analyze import (DOSES as A_DOSES, NEG_DOSES, POS_DOSES, boot_family_means, ci,
                                  family_bootstrap_indices, load_or_score_condition, ols_slope)
    from .valence_stimuli import confirmatory_test_prompts

    prompts = confirmatory_test_prompts()
    pids = [p["id"] for p in prompts]
    fams, fam_matrix, draws = family_bootstrap_indices(prompts)
    tok = AutoTokenizer.from_pretrained("models/sentiment", local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained("models/sentiment", local_files_only=True).eval()
    base_rows = load_or_score_condition(Path("cache/test-eval/baseline.json"), tok, clf)["rows"]
    base = {r["id"]: float(r["score"]) for r in base_rows}
    base_coh = float(np.mean([r["coherent"] for r in base_rows]))

    def item_mats(path):
        data = load_or_score_condition(path, tok, clf)
        by = {(r["id"], float(r["dose"])): r for r in data["rows"]}
        mat = np.array([[base[p] if d == 0.0 else float(by[p, d]["score"]) for d in A_DOSES] for p in pids])
        coh = min([base_coh] + [float(np.mean([by[p, d]["coherent"] for p in pids])) for d in NONZERO_DOSES])
        return data["vector_key"], mat, coh

    margins_tab = json.loads(MARGINS_PATH.read_text())["L27"]
    frozen_margins = json.loads(Path("cache/valence-fast-diagnostics.json").read_text())["next_token_margins"]
    base_m = np.array(frozen_margins["_baseline"])

    def margin_slopes(vec_key, followup):
        tab = margins_tab if followup else frozen_margins
        k = f"fu_{vec_key}" if followup else vec_key
        if k not in tab:
            return None
        m = np.column_stack([np.array(tab[k]["-1.0"]), np.array(tab[k]["-0.5"]), base_m,
                             np.array(tab[k]["0.5"]), np.array(tab[k]["1.0"])])
        return np.array([ols_slope(row, A_DOSES) for row in m])

    conds = {}
    for name in ["native", "fact_full", "fact_supp", "random_best", "shuffle_fact_best", "indomain_s20261130_null"]:
        key, mat, coh = item_mats(Path(f"cache/test-eval/{name}.json"))
        conds[name] = (key, mat, coh, margin_slopes(key, False))
    for name, _ in test_conditions():
        key, mat, coh = item_mats(TEST_DIR / f"{name}.json")
        conds[name] = (key, mat, coh, margin_slopes(key, True))
    # The frozen baseline margins come from the same model, prompts and layer as the follow-up table.
    assert np.allclose(np.array(margins_tab["_baseline"]), base_m, atol=1e-3)

    slopes = {n: np.array([ols_slope(r, A_DOSES) for r in c[1]]) for n, c in conds.items()}
    boot = {n: boot_family_means(s, fam_matrix, draws) for n, s in slopes.items()}
    nat_b = boot["native"]
    nat_m = conds["native"][3]
    nat_mb = boot_family_means(nat_m, fam_matrix, draws)
    summary = {}
    for n, (key, mat, coh, ms) in conds.items():
        neg = np.array([ols_slope(r[:3], NEG_DOSES) for r in mat])
        pos = np.array([ols_slope(r[2:], POS_DOSES) for r in mat])
        rec = {"vector_key": key, "retention": float(slopes[n].mean() / slopes["native"].mean()),
               "retention_ci95": ci(boot[n] / nat_b), "neg_slope": float(neg.mean()), "pos_slope": float(pos.mean()),
               "dose_means": mat.mean(0).tolist(), "min_coherence": coh,
               "minus_0p15_native_ci95": ci(boot[n] - 0.15 * nat_b)}
        if ms is not None:
            rec["margin_retention"] = float(ms.mean() / nat_m.mean())
            rec["margin_retention_ci95"] = ci(boot_family_means(ms, fam_matrix, draws) / nat_mb)
        summary[n] = rec

    def contrast(a, b, alpha):
        diff = (boot[a] - boot[b]) / nat_b
        return {"a": a, "b": b, "alpha": alpha, "retention_diff": float(diff.mean()), "retention_diff_ci": ci(diff, alpha)}

    contrasts = {
        "fact_supp_minus_random_supp_975": contrast("fact_supp", "random_supp_best", 0.025),
        "fact_supp_minus_shuffle_fact_supp_975": contrast("fact_supp", "shuffle_fact_supp_best", 0.025),
        "fact_full_minus_random_supp_975": contrast("fact_full", "random_supp_best", 0.025),
        "random_supp_minus_random_95": contrast("random_supp_best", "random_best", 0.05),
    }
    null_names = ["indomain_s20261130_null", "indomain_s20261201_null", "indomain_s20261202_null"] + \
                 [f"indomain_s20261130_nullq{j}" for j in range(N_NULLQ)]
    # Pool by anchor sample first, as the confirmatory code pools seeds: sample 1 contributes the
    # mean of its SVD null and its random completions.
    s1 = np.mean([slopes[n] for n in null_names if n.startswith("indomain_s20261130")], axis=0)
    pooled_null = np.mean([s1, slopes["indomain_s20261201_null"], slopes["indomain_s20261202_null"]], axis=0)
    pb = boot_family_means(pooled_null, fam_matrix, draws)
    svd_null = np.mean([slopes[f"indomain_s{s}_null"] for s in SEEDS], axis=0)
    sb = boot_family_means(svd_null, fam_matrix, draws)
    null_summary = {
        "draws": {n: {"retention": summary[n]["retention"], "retention_ci95": summary[n]["retention_ci95"],
                      "falsifier_triggers": bool(summary[n]["retention"] > 0.15 or summary[n]["retention_ci95"][0] > 0)}
                  for n in null_names},
        "pooled_by_sample": {"retention": float(pooled_null.mean() / slopes["native"].mean()), "retention_ci95": ci(pb / nat_b)},
        "svd_nulls_three_samples": {"retention": float(svd_null.mean() / slopes["native"].mean()), "retention_ci95": ci(sb / nat_b)},
    }

    # Geometry vs transfer.
    repl = json.loads(Path("results/replication.json").read_text())["filtered"]
    train_ids = repl["train_ids"]
    grid = []
    for lq, lg, hits in repl["grid"]:
        rec = similarity_record(fact_states("qwen15", train_ids, lq), fact_states("granite2", train_ids, lg))
        grid.append({"q": lq, "g": lg, "val_hits": hits, "val_acc": hits / repl["validation_n"], **rec})
    fact_corr = {m: _spearman([g[m] for g in grid], [g["val_acc"] for g in grid], [g["g"] for g in grid])
                 for m in ("procrustes_sim", "excess_sim", "heldout_r2")}

    mgrid_all = json.loads(MARGINS_PATH.read_text())
    corpora = json.loads(Path("cache/valence-corpora.json").read_text())
    review_texts = [row["text"] for row in corpora["indomain"][SEEDS[0]]]
    fact_ids = corpora["factual"]["train_ids"]
    vgrid = []
    for lg in G_CANDS:
        tab = mgrid_all[f"L{lg}"]
        b = np.array(tab["_baseline"])
        x3 = np.array([-1.0, 0.0, 1.0])

        def mslope(k):
            return np.array([ols_slope(row, x3) for row in np.column_stack([np.array(tab[k]["-1.0"]), b, np.array(tab[k]["1.0"])])])

        nat_s = mslope("native")
        nat_sb = boot_family_means(nat_s, fam_matrix, draws)
        rnd = float(mslope("random").mean() / nat_s.mean())
        for lq in Q_CANDS:
            for corpus in ("fact", "review"):
                if corpus == "fact":
                    x, y = fact_states("qwen15", fact_ids, lq), fact_states("granite2", fact_ids, lg)
                else:
                    x = anchor_states("cache/followup-anchors-qwen15.npz", review_texts, lq)
                    y = anchor_states("cache/followup-anchors-granite2.npz", review_texts, lg)
                s = mslope(f"{corpus}_q{lq}")
                vgrid.append({"q": lq, "g": lg, "corpus": corpus,
                              "margin_retention": float(s.mean() / nat_s.mean()),
                              "margin_retention_ci95": ci(boot_family_means(s, fam_matrix, draws) / nat_sb),
                              "cos_native": tab["_cos"][f"{corpus}_q{lq}"], "random_retention_at_g": rnd,
                              **similarity_record(x, y)})
    val_corr = {}
    for corpus in ("fact", "review", "both"):
        rows = [v for v in vgrid if corpus == "both" or v["corpus"] == corpus]
        val_corr[corpus] = {m: _spearman([v[m] for v in rows], [v["margin_retention"] for v in rows],
                                         [(v["g"], v["corpus"]) for v in rows])
                            for m in ("procrustes_sim", "excess_sim", "heldout_r2", "cos_native")}

    out = {"note": "Exploratory follow-ups, not preregistered. Approved by Paul on 9 December 2026.",
           "n_boot": len(draws), "bootstrap_seed": 20261201,
           "winners": json.loads(WINNERS_PATH.read_text()),
           "geometry": json.loads(GEOM_PATH.read_text()),
           "conditions": summary, "contrasts": contrasts, "review_nullspace": null_summary,
           "fact_swap_grid": grid, "fact_swap_spearman": fact_corr,
           "valence_margin_grid": vgrid, "valence_margin_spearman": val_corr}
    atomic_write_json(Path("results/valence-followup.json"), out)
    print(json.dumps({"conditions": {k: (round(v["retention"], 3), [round(c, 3) for c in v["retention_ci95"]],
                                         round(v.get("margin_retention", float("nan")), 3)) for k, v in summary.items()},
                      "contrasts": {k: (round(v["retention_diff"], 3), [round(c, 3) for c in v["retention_diff_ci"]]) for k, v in contrasts.items()},
                      "nullspace": null_summary, "fact_swap_spearman": fact_corr, "valence_spearman": val_corr}, indent=1), flush=True)


def _spearman(a, b, blocks, n_perm=5000):
    """Spearman rho with a permutation p that shuffles predictor values only within blocks.

    Cells sharing a recipient layer share the denominator and recipient states, so the iid
    p-value is anti-conservative; the within-block test asks whether similarity ranks
    transfer among pairs that land on the same recipient layer."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rho = float(spearmanr(a, b)[0])
    groups = {}
    for i, k in enumerate(blocks):
        groups.setdefault(k, []).append(i)
    rng = np.random.default_rng(8000)
    hits = 0
    for _ in range(n_perm):
        perm = np.arange(len(a))
        for idx in groups.values():
            perm[idx] = rng.permutation(idx)
        hits += abs(spearmanr(a[perm], b)[0]) >= abs(rho) - 1e-12
    return {"rho": rho, "p_within_block_perm": (hits + 1) / (n_perm + 1), "n": len(a), "n_blocks": len(groups)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["vectors", "extract", "margins", "val_controls", "score_val", "test_eval", "analyze"])
    ap.add_argument("model", nargs="?", choices=["qwen15", "granite2"])
    a = ap.parse_args()
    if a.action == "extract":
        extract(a.model)
    else:
        {"vectors": build_vectors, "margins": margins, "val_controls": val_controls, "score_val": score_val,
         "test_eval": test_eval, "analyze": analyze}[a.action]()
