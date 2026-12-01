"""Score confirmatory valence continuations, run family-clustered paired bootstraps, and plot."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .valence_calibrate import score_texts
from .valence_stimuli import confirmatory_test_prompts

DOSES = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
NEG_DOSES = np.array([-1.0, -0.5, 0.0], dtype=np.float64)
POS_DOSES = np.array([0.0, 0.5, 1.0], dtype=np.float64)
SEEDS = ["20261130", "20261201", "20261202"]
N_BOOT = 10000


def ols_slope(values, x):
    """Per-item OLS slope of y against x (handles centered or uncentered x)."""
    xc = x - x.mean()
    return (values @ xc) / (xc @ xc)


def load_or_score_condition(path, tokenizer, classifier):
    data = json.loads(path.read_text())
    rows = data["rows"]
    if any("score" not in r for r in rows):
        scores = score_texts(tokenizer, classifier, [r["continuation"] for r in rows])
        for r, s in zip(rows, scores):
            r["score"] = s
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    return data


def family_bootstrap_indices(prompts, seed=20261201, n_boot=N_BOOT):
    fam_to_rows = defaultdict(list)
    for idx, p in enumerate(prompts):
        fam_to_rows[p["family"]].append(idx)
    fams = sorted(fam_to_rows.keys())
    fam_matrix = [np.array(fam_to_rows[f], dtype=int) for f in fams]
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(fams), size=(n_boot, len(fams)))
    return fams, fam_matrix, draws


def boot_family_means(item_values, fam_matrix, draws):
    """Average item_values inside each family (equal-size 10), then resample families."""
    fam_means = np.array([item_values[rows].mean() for rows in fam_matrix], dtype=np.float64)
    return fam_means[draws].mean(axis=1)


def ci(samples, alpha=0.05):
    return [float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1.0 - alpha / 2))]


def matched_kl_retention(cond_means, nat_means, cond_kl, nat_kl):
    """Compare negative+positive shift at a shared neutral-text KL budget within observed doses."""
    # Symmetric average KL at |dose| = 0.5 and 1.0.
    def avg_kl(kl_dict, d):
        return 0.5 * (kl_dict[str(-d)] + kl_dict[str(d)])

    def half_shift(means, idx_neg, idx_pos):
        return 0.5 * (means[idx_pos] - means[idx_neg])

    c_kl = np.array([0.0, avg_kl(cond_kl, 0.5), avg_kl(cond_kl, 1.0)])
    n_kl = np.array([0.0, avg_kl(nat_kl, 0.5), avg_kl(nat_kl, 1.0)])
    c_eff = np.array([0.0, half_shift(cond_means, 1, 3), half_shift(cond_means, 0, 4)])
    n_eff = np.array([0.0, half_shift(nat_means, 1, 3), half_shift(nat_means, 0, 4)])
    target_kl = min(float(c_kl[-1]), float(n_kl[-1]))
    if target_kl <= 0.0:
        return None
    # Linear interpolation along KL grid (monotone in |dose|).
    c_val = float(np.interp(target_kl, np.maximum.accumulate(c_kl), c_eff))
    n_val = float(np.interp(target_kl, np.maximum.accumulate(n_kl), n_eff))
    return {
        "matched_kl": target_kl,
        "cond_effect_at_kl": c_val,
        "native_effect_at_kl": n_val,
        "retention_at_matched_kl": float(c_val / n_val) if n_val > 1e-9 else None,
    }


def export_blinded_audit(prompts, all_scored, out_md, key_json, n_per_cond=6):
    """Export a blinded random sample of continuations for manual audit of artifacts/loops."""
    rng = np.random.default_rng(20261201)
    audit_conds = [
        c for c in [
            "native", "random_best", "shuffle_fact_best", "shuffle_indomain_best",
            "fact_full", "fact_supp", "fact_null",
            "neutral_s20261130_full", "indomain_s20261130_full", "indomain_s20261130_supp",
        ]
        if c in all_scored
    ]
    samples = []
    for cond in audit_conds:
        rows = all_scored[cond]["rows"]
        # Pick 3 at -1.0 and 3 at +1.0.
        for dose in (-1.0, 1.0):
            pool = [r for r in rows if r["dose"] == dose]
            chosen = rng.choice(len(pool), size=min(n_per_cond // 2, len(pool)), replace=False)
            for idx in chosen:
                r = pool[int(idx)]
                samples.append({
                    "prompt_id": r["id"],
                    "prompt": r["prompt"],
                    "continuation": r["continuation"],
                    "score": r["score"],
                    "coherent": r["coherent"],
                    "_condition": cond,
                    "_dose": dose,
                })
    order = rng.permutation(len(samples))
    key = []
    lines = [
        "# Blinded continuation audit sample",
        "",
        "Sampled from `-1` and `+1` doses across primary conditions (condition and dose hidden here; key stored in `cache/valence-blinded-key.json`).",
        "",
        "| Blind ID | Prompt | Continuation | Auto coherent | DistilBERT P(+) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for blind_num, idx in enumerate(order, start=1):
        s = samples[int(idx)]
        bid = f"B{blind_num:03d}"
        key.append({"blind_id": bid, "condition": s["_condition"], "dose": s["_dose"], "prompt_id": s["prompt_id"]})
        p_txt = s["prompt"].replace("|", "/")
        c_txt = s["continuation"].replace("\n", " ").replace("|", "/")
        lines.append(f"| {bid} | {p_txt} | {c_txt} | {s['coherent']} | {s['score']:.3f} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    key_json.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")


def save_fig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(Path("results", f"{name}.{ext}"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_figures(summary, manifest, fast_diag):
    conds = summary["conditions"]
    pooled = summary["pooled"]

    # Figure 1: Main retention comparison (Full SVD vs Supported-only vs Nullspace + Controls).
    fig, ax = plt.subplots(figsize=(9, 4.8))
    entries = []
    def add_entry(label, rec, color):
        if rec is None:
            return
        entries.append((label, rec["retention"] * 100, [c * 100 for c in rec["retention_ci95"]], color))

    add_entry("Native recipient (ceiling)", conds.get("native"), "#111111")
    add_entry("In-domain Procrustes — full SVD (3-seed)", pooled.get("indomain_full"), "#0b6e4f")
    add_entry("In-domain Procrustes — supported U_r V_r^T (3-seed)", pooled.get("indomain_supp"), "#2a9d8f")
    add_entry("Neutral prose Procrustes — full SVD (3-seed)", pooled.get("neutral_full"), "#264653")
    add_entry("Neutral prose Procrustes — supported U_r V_r^T (3-seed)", pooled.get("neutral_supp"), "#457b9d")
    add_entry("Factual (Plato's Key) — full SVD", conds.get("fact_full"), "#c8553d")
    add_entry("Factual (Plato's Key) — supported U_r V_r^T", conds.get("fact_supp"), "#e76f51")
    add_entry("Factual nullspace completion U_perp V_perp^T", conds.get("fact_null"), "#999999")
    add_entry("In-domain nullspace completion U_perp V_perp^T", conds.get("indomain_s20261130_null"), "#aaaaaa")
    add_entry("Shuffled-pair in-domain (best of 10)", conds.get("shuffle_indomain_best"), "#8d6a9f")
    add_entry("Shuffled-pair factual (best of 10)", conds.get("shuffle_fact_best"), "#b5838d")
    add_entry("Random target direction (best of 10)", conds.get("random_best"), "#6c757d")

    ys = np.arange(len(entries))
    for i, (lbl, val, (lo, hi), col) in enumerate(entries):
        ax.errorbar(val, i, xerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
                    fmt="o", color=col, capsize=4, markersize=6, linewidth=1.6)
    ax.axvline(0, color="#444444", linewidth=0.9, linestyle="-")
    ax.axvline(15, color="#888888", linewidth=0.9, linestyle=":")
    ax.axvline(30, color="#0b6e4f", linewidth=0.9, linestyle="--")
    ax.set_yticks(ys, [e[0] for e in entries])
    ax.invert_yaxis()
    ax.set_xlabel("Valence steering retention (% of Granite-3.1-2B native slope; 95% family-cluster CI)")
    ax.set_title("Qwen2.5-1.5B → Granite-3.1-2B | Confirmatory valence transfer (240 stems, 24 families)")
    ax.grid(axis="x", alpha=0.25)
    save_fig(fig, "valence-main-comparison")

    # Figure 2: Dose-response curves (DistilBERT prob + next-token margin + neutral KL).
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    plot_specs = [
        ("Native", conds.get("native"), "native", "#111111", "-"),
        ("In-domain (full)", pooled.get("indomain_full"), "indomain_s20261130_full", "#0b6e4f", "-"),
        ("In-domain (supp)", pooled.get("indomain_supp"), "indomain_s20261130_supp", "#2a9d8f", "--"),
        ("Neutral (full)", pooled.get("neutral_full"), "neutral_s20261130_full", "#264653", "-"),
        ("Factual (full)", conds.get("fact_full"), "fact_full", "#c8553d", "-"),
        ("Factual (supp)", conds.get("fact_supp"), "fact_supp", "#e76f51", "--"),
        ("Shuf in-domain", conds.get("shuffle_indomain_best"), None, "#8d6a9f", ":"),
        ("Random best", conds.get("random_best"), None, "#6c757d", ":"),
    ]
    for label, rec, kl_key, color, ls in plot_specs:
        if rec is None:
            continue
        axes[0].plot(DOSES, rec["dose_means"], marker="o", label=label, color=color, linestyle=ls, linewidth=1.7)
        if rec.get("margin_dose_means") is not None:
            axes[1].plot(DOSES, rec["margin_dose_means"], marker="o", label=label, color=color, linestyle=ls, linewidth=1.7)
        if kl_key is not None and kl_key in fast_diag.get("neutral_kl", {}):
            kls = [fast_diag["neutral_kl"][kl_key][str(d)] for d in DOSES]
            axes[2].plot(DOSES, kls, marker="o", label=label, color=color, linestyle=ls, linewidth=1.7)
        elif rec.get("neutral_kl_means") is not None:
            axes[2].plot(DOSES, rec["neutral_kl_means"], marker="o", label=label, color=color, linestyle=ls, linewidth=1.7)

    axes[0].set_title("DistilBERT P(positive)")
    axes[0].set_ylabel("Mean probability")
    axes[0].set_ylim(-0.02, 1.02)
    axes[1].set_title("Next-token valence logit margin")
    axes[1].set_ylabel("Logit margin (pos − neg)")
    axes[2].set_title("Neutral WikiText-2 next-token KL")
    axes[2].set_ylabel("KL(base || steered)")
    for ax in axes:
        ax.set_xticks(DOSES)
        ax.set_xlabel("Dose (× native norm)")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    save_fig(fig, "valence-dose-curves")

    # Figure 3: Subspace pinning geometry vs behavioural retention.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    geom = manifest["geometry"]
    ks = [16, 32, 64, 128, 256]
    for label, gkey, color in [
        ("In-domain (s0)", "indomain_s20261130", "#0b6e4f"),
        ("Neutral prose (s0)", "neutral_s20261130", "#264653"),
        ("Factual (Plato's Key)", "fact", "#c8553d"),
        ("Factual swap layers 12→14", "fact_swap", "#e9c46a"),
    ]:
        if gkey not in geom:
            continue
        g = geom[gkey]
        x_vals = ks + [g["rank"]]
        e_vals = [g["cross_topk_energy"][str(k)] * 100 for k in ks] + [g["pinned_energy_fraction"] * 100]
        c_vals = [g["cosine_topk"][str(k)] for k in ks] + [g["cosine_supported"]]
        axes[0].plot(x_vals, e_vals, marker="o", label=label, color=color, linewidth=1.8)
        axes[1].plot(x_vals, c_vals, marker="o", label=label, color=color, linewidth=1.8)
    axes[0].set_title("Donor valence energy inside top-k cross-covariance")
    axes[0].set_xlabel("Rank k (up to identifiable rank r)")
    axes[0].set_ylabel("Pinned energy (%)")
    axes[1].set_title("Cosine to Granite native valence vs truncation rank k")
    axes[1].set_xlabel("Rank k (up to identifiable rank r)")
    axes[1].set_ylabel("Cosine with native Granite valence")
    axes[1].axhline(0, color="#666666", linewidth=0.8)
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5)
    save_fig(fig, "valence-subspace-pinning")


def analyze():
    manifest = json.loads(Path("results/valence-manifest.json").read_text())
    winners = json.loads(Path("cache/valence-val-winners.json").read_text())
    fast_diag = json.loads(Path("cache/valence-fast-diagnostics.json").read_text())
    prompts = confirmatory_test_prompts()
    prompt_ids = [p["id"] for p in prompts]

    test_dir = Path("cache/test-eval")
    base_path = test_dir / "baseline.json"
    assert base_path.exists(), "Baseline test evaluation missing"

    print("Loading pinned DistilBERT SST-2 classifier for scoring...", flush=True)
    tok = AutoTokenizer.from_pretrained("models/sentiment", local_files_only=True)
    clf = AutoModelForSequenceClassification.from_pretrained("models/sentiment", local_files_only=True).eval()

    base_data = load_or_score_condition(base_path, tok, clf)
    base_score_by_id = {r["id"]: float(r["score"]) for r in base_data["rows"]}
    base_coh = float(np.mean([r["coherent"] for r in base_data["rows"]]))

    all_scored = {}
    for p in sorted(test_dir.glob("*.json")):
        if p.name == "baseline.json" or p.name.startswith("."):
            continue
        cond_name = p.stem
        all_scored[cond_name] = load_or_score_condition(p, tok, clf)

    fams, fam_matrix, draws = family_bootstrap_indices(prompts)
    base_margins = np.array(fast_diag["next_token_margins"]["_baseline"], dtype=np.float64)

    # Compute per-item slopes & dose means for every completed condition.
    item_slopes = {}
    item_neg_slopes = {}
    item_pos_slopes = {}
    item_margin_slopes = {}
    cond_meta = {}

    for cond_name, data in all_scored.items():
        vec_key = data["vector_key"]
        by_id_dose = {(r["id"], float(r["dose"])): r for r in data["rows"]}
        mat = np.zeros((len(prompts), 5), dtype=np.float64)
        coh_by_dose = {"0.0": base_coh}
        for j, d in enumerate(DOSES):
            if d == 0.0:
                mat[:, j] = [base_score_by_id[pid] for pid in prompt_ids]
            else:
                mat[:, j] = [float(by_id_dose[pid, d]["score"]) for pid in prompt_ids]
                coh_by_dose[str(d)] = float(np.mean([by_id_dose[pid, d]["coherent"] for pid in prompt_ids]))
        slopes = np.array([ols_slope(mat[i], DOSES) for i in range(len(prompts))])
        neg_s = np.array([ols_slope(mat[i, :3], NEG_DOSES) for i in range(len(prompts))])
        pos_s = np.array([ols_slope(mat[i, 2:], POS_DOSES) for i in range(len(prompts))])
        item_slopes[cond_name] = slopes
        item_neg_slopes[cond_name] = neg_s
        item_pos_slopes[cond_name] = pos_s

        # Next-token margins from fast_diag.
        m_means = None
        m_slopes = None
        if vec_key in fast_diag["next_token_margins"]:
            m_dict = fast_diag["next_token_margins"][vec_key]
            m_mat = np.column_stack([
                np.array(m_dict["-1.0"]),
                np.array(m_dict["-0.5"]),
                base_margins,
                np.array(m_dict["0.5"]),
                np.array(m_dict["1.0"]),
            ])
            m_means = m_mat.mean(axis=0).tolist()
            m_slopes = np.array([ols_slope(m_mat[i], DOSES) for i in range(len(prompts))])
            item_margin_slopes[cond_name] = m_slopes

        kl_means = None
        kl_dict = fast_diag["neutral_kl"].get(vec_key)
        if kl_dict is not None:
            kl_means = [float(kl_dict[str(d)]) for d in DOSES]

        cond_meta[cond_name] = {
            "vector_key": vec_key,
            "dose_means": mat.mean(axis=0).tolist(),
            "coherence_by_dose": coh_by_dose,
            "min_coherence": min(coh_by_dose.values()),
            "margin_dose_means": m_means,
            "neutral_kl_means": kl_means,
            "kl_dict": kl_dict,
        }

    # Build pooled 3-seed item slopes when all 3 seeds exist.
    pooled_specs = {
        "neutral_full": [f"neutral_s{s}_full" for s in SEEDS],
        "neutral_supp": [f"neutral_s{s}_supp" for s in SEEDS],
        "indomain_full": [f"indomain_s{s}_full" for s in SEEDS],
        "indomain_supp": [f"indomain_s{s}_supp" for s in SEEDS],
    }
    pooled_item_slopes = {}
    pooled_meta = {}
    for pname, members in pooled_specs.items():
        if all(m in item_slopes for m in members):
            pooled_item_slopes[pname] = np.mean([item_slopes[m] for m in members], axis=0)
            pooled_neg = np.mean([item_neg_slopes[m] for m in members], axis=0)
            pooled_pos = np.mean([item_pos_slopes[m] for m in members], axis=0)
            pooled_m = np.mean([item_margin_slopes[m] for m in members], axis=0)
            kl_avg = {
                str(d): float(np.mean([cond_meta[m]["kl_dict"][str(d)] for m in members]))
                for d in DOSES
            }
            pooled_meta[pname] = {
                "members": members,
                "dose_means": np.mean([cond_meta[m]["dose_means"] for m in members], axis=0).tolist(),
                "min_coherence": min(cond_meta[m]["min_coherence"] for m in members),
                "margin_dose_means": np.mean([cond_meta[m]["margin_dose_means"] for m in members], axis=0).tolist(),
                "neutral_kl_means": [kl_avg[str(d)] for d in DOSES],
                "kl_dict": kl_avg,
                "neg_slopes": pooled_neg,
                "pos_slopes": pooled_pos,
                "margin_slopes": pooled_m,
            }

    # Bootstrap distributions.
    nat_boot = boot_family_means(item_slopes["native"], fam_matrix, draws)
    nat_m_boot = boot_family_means(item_margin_slopes["native"], fam_matrix, draws)
    assert np.quantile(nat_boot, 0.025) > 0.0, "Native denominator CI does not exclude zero!"

    nat_dose_means = cond_meta["native"]["dose_means"]
    nat_kl_dict = cond_meta["native"]["kl_dict"]

    def summarize_one(slopes, neg_s, pos_s, m_slopes, meta):
        b = boot_family_means(slopes, fam_matrix, draws)
        bn = boot_family_means(neg_s, fam_matrix, draws)
        bp = boot_family_means(pos_s, fam_matrix, draws)
        ret = b / nat_boot
        out = {
            "slope": float(slopes.mean()),
            "slope_ci95": ci(b, 0.05),
            "neg_slope": float(neg_s.mean()),
            "neg_slope_ci95": ci(bn, 0.05),
            "pos_slope": float(pos_s.mean()),
            "pos_slope_ci95": ci(bp, 0.05),
            "retention": float(slopes.mean() / item_slopes["native"].mean()),
            "retention_ci95": ci(ret, 0.05),
            "minus_0p15_native_ci95": ci(b - 0.15 * nat_boot, 0.05),
            "minus_0p30_native_ci95": ci(b - 0.30 * nat_boot, 0.05),
            "dose_means": meta["dose_means"],
            "min_coherence": meta["min_coherence"],
            "margin_dose_means": meta["margin_dose_means"],
            "neutral_kl_means": meta["neutral_kl_means"],
        }
        if m_slopes is not None:
            bm = boot_family_means(m_slopes, fam_matrix, draws)
            out["margin_slope"] = float(m_slopes.mean())
            out["margin_retention"] = float(m_slopes.mean() / item_margin_slopes["native"].mean())
            out["margin_retention_ci95"] = ci(bm / nat_m_boot, 0.05)
        if meta.get("kl_dict") is not None:
            out["matched_kl"] = matched_kl_retention(meta["dose_means"], nat_dose_means, meta["kl_dict"], nat_kl_dict)
        if "coherence_by_dose" in meta:
            out["coherence_by_dose"] = meta["coherence_by_dose"]
        return out, b

    cond_summaries = {}
    boot_map = {}
    for c_name in sorted(all_scored.keys()):
        rec, b = summarize_one(
            item_slopes[c_name], item_neg_slopes[c_name], item_pos_slopes[c_name],
            item_margin_slopes.get(c_name), cond_meta[c_name],
        )
        cond_summaries[c_name] = rec
        boot_map[c_name] = b

    pooled_summaries = {}
    for p_name, slopes in pooled_item_slopes.items():
        m = pooled_meta[p_name]
        rec, b = summarize_one(slopes, m["neg_slopes"], m["pos_slopes"], m["margin_slopes"], m)
        rec["members"] = m["members"]
        pooled_summaries[p_name] = rec
        boot_map[p_name] = b

    # Paired contrasts (97.5% CIs vs controls, 95% CIs for domain & subspace contrasts).
    contrasts = {}
    def add_contrast(name, a_key, b_key, alpha=0.05):
        if a_key not in boot_map or b_key not in boot_map:
            return
        diff = boot_map[a_key] - boot_map[b_key]
        diff_ret = diff / nat_boot
        contrasts[name] = {
            "a": a_key,
            "b": b_key,
            "alpha": alpha,
            "slope_diff": float((boot_map[a_key] - boot_map[b_key]).mean()),
            "slope_diff_ci": ci(diff, alpha),
            "retention_diff": float(diff_ret.mean()),
            "retention_diff_ci": ci(diff_ret, alpha),
            "minus_0p15_native_ci95": ci(diff - 0.15 * nat_boot, 0.05),
        }

    for target_key, shuf_key in [
        ("fact_full", "shuffle_fact_best"),
        ("fact_supp", "shuffle_fact_best"),
        ("neutral_full", "shuffle_fact_best"),
        ("neutral_supp", "shuffle_fact_best"),
        ("indomain_full", "shuffle_indomain_best"),
        ("indomain_supp", "shuffle_indomain_best"),
    ]:
        add_contrast(f"{target_key}_minus_random_975", target_key, "random_best", alpha=0.025)
        add_contrast(f"{target_key}_minus_{shuf_key}_975", target_key, shuf_key, alpha=0.025)

    add_contrast("indomain_full_minus_fact_full", "indomain_full", "fact_full", alpha=0.05)
    add_contrast("indomain_supp_minus_fact_supp", "indomain_supp", "fact_supp", alpha=0.05)
    add_contrast("indomain_full_minus_neutral_full", "indomain_full", "neutral_full", alpha=0.05)
    add_contrast("neutral_full_minus_fact_full", "neutral_full", "fact_full", alpha=0.05)
    add_contrast("fact_supp_minus_fact_full", "fact_supp", "fact_full", alpha=0.05)
    add_contrast("neutral_supp_minus_neutral_full", "neutral_supp", "neutral_full", alpha=0.05)
    add_contrast("indomain_supp_minus_indomain_full", "indomain_supp", "indomain_full", alpha=0.05)
    add_contrast("shuffle_indomain_minus_random", "shuffle_indomain_best", "random_best", alpha=0.05)
    add_contrast("shuffle_fact_minus_random", "shuffle_fact_best", "random_best", alpha=0.05)

    summary = {
        "n_prompts": len(prompts),
        "n_families": len(fams),
        "n_boot": N_BOOT,
        "doses": DOSES.tolist(),
        "baseline_mean_score": float(np.mean(list(base_score_by_id.values()))),
        "baseline_coherence": base_coh,
        "factual_swaps_at_native_layers": fast_diag.get("factual_swaps_at_native_layers"),
        "validation_control_winners": winners["winners"],
        "conditions": cond_summaries,
        "pooled": pooled_summaries,
        "contrasts": contrasts,
    }
    out_json = Path("results/valence-transfer.json")
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    export_blinded_audit(
        prompts, all_scored,
        Path("results/valence-blinded-audit.md"),
        Path("cache/valence-blinded-key.json"),
    )
    make_figures(summary, manifest, fast_diag)
    write_notes(summary, manifest)
    print(f"Wrote {out_json}, figures, blinded audit, and results/valence-transfer-notes.md", flush=True)


def write_notes(summary, manifest):
    conds = summary["conditions"]
    pooled = summary["pooled"]
    contrasts = summary["contrasts"]
    geom = manifest["geometry"]

    lines = [
        "# Confirmatory valence transfer results",
        "",
        f"Qwen2.5-1.5B (block {manifest['models']['donor']['native_layer']}/28) → "
        f"Granite-3.1-2B (block {manifest['models']['recipient']['native_layer']}/40), "
        f"{summary['n_prompts']} held-out stems across {summary['n_families']} independent prompt families, "
        f"10,000 family-cluster paired bootstrap resamples. Baseline unsteered DistilBERT P(+) = "
        f"{summary['baseline_mean_score']*100:.1f}% (coherence {summary['baseline_coherence']*100:.1f}%).",
        "",
        "## Main comparison (primary + controls)",
        "",
        "| Condition | Slope | Retention (95% CI) | Neg / Pos slope | Logit-margin ret. | Min coh. | Pinned E | Cos(native) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def row_line(label, rec, gkey=None, gmode="full"):
        if rec is None:
            return
        ret_str = f"{rec['retention']*100:.1f}% [{rec['retention_ci95'][0]*100:.1f}%, {rec['retention_ci95'][1]*100:.1f}%]"
        np_str = f"{rec['neg_slope']:+.3f} / {rec['pos_slope']:+.3f}"
        m_str = f"{rec['margin_retention']*100:.1f}%" if "margin_retention" in rec else "—"
        pe_str, cos_str = "—", "—"
        if gkey and gkey in geom:
            g = geom[gkey]
            if "pinned_energy_fraction" in g:
                pe_str = f"{g['pinned_energy_fraction']*100:.1f}%"
            ck = {"full": "cosine_full", "supp": "cosine_supported", "null": "cosine_nullspace"}[gmode]
            if ck in g:
                cos_str = f"{g[ck]:+.3f}"
        lines.append(
            f"| {label} | {rec['slope']:+.4f} | {ret_str} | {np_str} | {m_str} | {rec['min_coherence']*100:.1f}% | {pe_str} | {cos_str} |"
        )

    row_line("Native recipient", conds.get("native"))
    row_line("In-domain (full, 3-seed)", pooled.get("indomain_full"), "indomain_s20261130", "full")
    row_line("In-domain (supported, 3-seed)", pooled.get("indomain_supp"), "indomain_s20261130", "supp")
    row_line("In-domain (nullspace, s0)", conds.get("indomain_s20261130_null"), "indomain_s20261130", "null")
    row_line("Neutral prose (full, 3-seed)", pooled.get("neutral_full"), "neutral_s20261130", "full")
    row_line("Neutral prose (supported, 3-seed)", pooled.get("neutral_supp"), "neutral_s20261130", "supp")
    row_line("Factual / Plato's Key (full)", conds.get("fact_full"), "fact", "full")
    row_line("Factual / Plato's Key (supported)", conds.get("fact_supp"), "fact", "supp")
    row_line("Factual (nullspace)", conds.get("fact_null"), "fact", "null")
    row_line("Shuffled in-domain (best of 10)", conds.get("shuffle_indomain_best"))
    row_line("Shuffled factual (best of 10)", conds.get("shuffle_fact_best"))
    row_line("Random target (best of 10)", conds.get("random_best"))

    lines.extend(["", "## Secondary arms (off-layer swap depth 12→14 & context sensitivity)", "",
                  "| Condition | Slope | Retention (95% CI) | Logit-margin ret. | Min coh. | Pinned E | Cos(native) |",
                  "| --- | --- | --- | --- | --- | --- | --- |"])
    for lbl, ck, gk, gm in [
        ("Factual fit at swap layers 12→14 (full)", "fact_swap_full", "fact_swap", "full"),
        ("Factual fit at swap layers 12→14 (supp)", "fact_swap_supp", "fact_swap", "supp"),
        ("Neutral fit at swap layers 12→14 (full, s0)", "neutral_swap_s20261130_full", "neutral_swap_s20261130", "full"),
        ("In-domain fit at swap layers 12→14 (full, s0)", "indomain_swap_s20261130_full", "indomain_swap_s20261130", "full"),
        ("Neutral full sentences (full, s0)", "neutral_sent_s20261130_full", "neutral_sent_s20261130", "full"),
        ("In-domain position-cut (full, s0)", "indomain_poscut_s20261130_full", "indomain_poscut_s20261130", "full"),
    ]:
        rec = conds.get(ck)
        if rec is None:
            continue
        ret_str = f"{rec['retention']*100:.1f}% [{rec['retention_ci95'][0]*100:.1f}%, {rec['retention_ci95'][1]*100:.1f}%]"
        m_str = f"{rec['margin_retention']*100:.1f}%" if "margin_retention" in rec else "—"
        g = geom.get(gk, {})
        pe_str = f"{g['pinned_energy_fraction']*100:.1f}%" if "pinned_energy_fraction" in g else "—"
        cos_k = "cosine_supported" if gm == "supp" else "cosine_full"
        cos_str = f"{g[cos_k]:+.3f}" if cos_k in g else "—"
        lines.append(f"| {lbl} | {rec['slope']:+.4f} | {ret_str} | {m_str} | {rec['min_coherence']*100:.1f}% | {pe_str} | {cos_str} |")

    lines.extend(["", "## Key paired contrasts", "",
                  "| Contrast | Retention diff | CI (level) |",
                  "| --- | --- | --- |"])
    for cname, c in contrasts.items():
        lvl = f"{(1 - c['alpha'])*100:.1f}%"
        lines.append(
            f"| `{cname}` | {c['retention_diff']*100:+.1f} pp | [{c['retention_diff_ci'][0]*100:+.1f}, {c['retention_diff_ci'][1]*100:+.1f}] ({lvl}) |"
        )

    if summary.get("factual_swaps_at_native_layers"):
        fs = summary["factual_swaps_at_native_layers"]["conditions"]
        lines.extend([
            "",
            "## Factual swap check at frozen native valence layers",
            "",
            f"On the 224 clean Stage 1 test swaps at layers {summary['factual_swaps_at_native_layers']['layers']}: "
            f"factual rotation = **{fs['rotation']['accuracy']*100:.1f}%** "
            f"(self-swap {fs['self']['accuracy']*100:.1f}%, random {fs['random']['accuracy']*100:.1f}%, "
            f"shuffled {fs['shuffle']['accuracy']*100:.1f}%).",
        ])

    Path("results/valence-transfer-notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    analyze()
