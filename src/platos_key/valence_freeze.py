"""Freeze calibration, fit Procrustes maps, compute subspace-pinning geometry, and lock manifest."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .alignment import fit_analyzed
from .native import match_norm
from .valence_stimuli import (
    calibration_gate_prompts,
    calibration_tune_prompts,
    confirmatory_test_prompts,
    validation_control_prompts,
    verify_disjoint,
)

SEEDS = [20261130, 20261201, 20261202]
SWAP_LAYERS = (12, 14)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_anchor_lookup(name, layers):
    data = np.load(f"cache/valence-anchors-{name}.npz", allow_pickle=True)
    texts = list(data["texts"])
    idx = {t: i for i, t in enumerate(texts)}
    mats = {layer: data[f"L{layer}"] for layer in layers}
    return idx, mats


def get_matrix(lookup_idx, mats, layer, items):
    rows = [lookup_idx[item["text"]] for item in items]
    return mats[layer][rows]


def get_fact_matrix(name, fact_ids, layer):
    with np.load(f"cache/{name}.npz") as data:
        idx = {int(fid): i for i, fid in enumerate(data["fact_ids"])}
        rows = [idx[int(fid)] for fid in fact_ids]
        return data["keys"][rows, layer - 1]


def freeze():
    counts = verify_disjoint()
    cal = json.loads(Path("cache/valence-cal-summary.json").read_text())
    for model_name in ("qwen15", "granite2"):
        assert cal[model_name]["gate_passed"], f"Native calibration gate failed for {model_name}: {cal[model_name]}"

    lq_nat = int(cal["qwen15"]["native_layer"])
    lg_nat = int(cal["granite2"]["native_layer"])
    lq_swap, lg_swap = SWAP_LAYERS

    q_dirs = np.load("cache/valence-directions-qwen15.npz")
    g_dirs = np.load("cache/valence-directions-granite2.npz")
    d_donor = q_dirs[f"L{lq_nat}"].astype(np.float64)
    d_native = g_dirs[f"L{lg_nat}"].astype(np.float64)
    d_donor_swap = q_dirs[f"L{lq_swap}"].astype(np.float64)

    corpora = json.loads(Path("cache/valence-corpora.json").read_text())
    fact_ids = corpora["factual"]["train_ids"]

    q_idx, q_mats = load_anchor_lookup("qwen15", sorted({lq_swap, lq_nat}))
    g_idx, g_mats = load_anchor_lookup("granite2", sorted({lg_swap, lg_nat}))

    vectors = {"native": d_native}
    geometry = {}

    def register_map(prefix, x_src, y_tgt, donor_vec, include_null=False, shuffle_rng=None):
        an = fit_analyzed(x_src, y_tgt, rtol=1e-8, shuffle=shuffle_rng)
        diag = an.vector_diagnostics(donor_vec, native_target_vec=d_native)
        geometry[prefix] = diag
        vectors[f"{prefix}_full"] = match_norm(an.full.displacement(donor_vec), d_native)
        if shuffle_rng is None:
            v_supp = an.supported.displacement(donor_vec)
            if np.linalg.norm(v_supp) > 0:
                vectors[f"{prefix}_supp"] = match_norm(v_supp, d_native)
            if include_null:
                v_null = an.nullspace.displacement(donor_vec)
                if np.linalg.norm(v_null) > 0:
                    vectors[f"{prefix}_null"] = match_norm(v_null, d_native)
        return diag

    # 1. Primary native-layer fits (L_qwen_native -> L_granite_native).
    x_fact_nat = get_fact_matrix("qwen15", fact_ids, lq_nat)
    y_fact_nat = get_fact_matrix("granite2", fact_ids, lg_nat)
    register_map("fact", x_fact_nat, y_fact_nat, d_donor, include_null=True)

    for seed in SEEDS:
        s = str(seed)
        x_neu = get_matrix(q_idx, q_mats, lq_nat, corpora["neutral"][s])
        y_neu = get_matrix(g_idx, g_mats, lg_nat, corpora["neutral"][s])
        register_map(f"neutral_s{s}", x_neu, y_neu, d_donor, include_null=(seed == SEEDS[0]))

        x_ind = get_matrix(q_idx, q_mats, lq_nat, corpora["indomain"][s])
        y_ind = get_matrix(g_idx, g_mats, lg_nat, corpora["indomain"][s])
        register_map(f"indomain_s{s}", x_ind, y_ind, d_donor, include_null=(seed == SEEDS[0]))

    # 2. Context sensitivity at native layers (seed 0 for generation, all 3 seeds for geometry).
    for corpus_key in ("neutral_sent", "indomain_poscut"):
        for seed in SEEDS:
            s = str(seed)
            x_c = get_matrix(q_idx, q_mats, lq_nat, corpora[corpus_key][s])
            y_c = get_matrix(g_idx, g_mats, lg_nat, corpora[corpus_key][s])
            register_map(f"{corpus_key}_s{s}", x_c, y_c, d_donor, include_null=False)

    # 3. Off-layer fits at Stage 1 swap layers (12 -> 14), applied to frozen native donor displacement.
    x_fact_swap = get_fact_matrix("qwen15", fact_ids, lq_swap)
    y_fact_swap = get_fact_matrix("granite2", fact_ids, lg_swap)
    register_map("fact_swap", x_fact_swap, y_fact_swap, d_donor, include_null=False)
    # Also record swap-layer map applied to donor's swap-layer valence direction as geometric reference.
    an_fact_swap = fit_analyzed(x_fact_swap, y_fact_swap, rtol=1e-8)
    geometry["fact_swap_on_swapdir"] = an_fact_swap.vector_diagnostics(d_donor_swap, native_target_vec=d_native)

    s0 = str(SEEDS[0])
    register_map(
        f"neutral_swap_s{s0}",
        get_matrix(q_idx, q_mats, lq_swap, corpora["neutral"][s0]),
        get_matrix(g_idx, g_mats, lg_swap, corpora["neutral"][s0]),
        d_donor,
    )
    register_map(
        f"indomain_swap_s{s0}",
        get_matrix(q_idx, q_mats, lq_swap, corpora["indomain"][s0]),
        get_matrix(g_idx, g_mats, lg_swap, corpora["indomain"][s0]),
        d_donor,
    )

    # 4. Control families (10 seeded draws each) for validation selection.
    for i in range(10):
        rng_r = np.random.default_rng(1000 + i)
        vec_r = match_norm(rng_r.normal(size=len(d_native)), d_native)
        vectors[f"ctrl_random_{i:02d}"] = vec_r
        geometry[f"ctrl_random_{i:02d}"] = {
            "seed": 1000 + i,
            "cosine_full": float((vec_r @ d_native) / (np.linalg.norm(vec_r) * np.linalg.norm(d_native))),
        }

        register_map(
            f"ctrl_shuf_fact_{i:02d}",
            x_fact_nat,
            y_fact_nat,
            d_donor,
            shuffle_rng=np.random.default_rng(2000 + i),
        )
        register_map(
            f"ctrl_shuf_indomain_{i:02d}",
            get_matrix(q_idx, q_mats, lq_nat, corpora["indomain"][s0]),
            get_matrix(g_idx, g_mats, lg_nat, corpora["indomain"][s0]),
            d_donor,
            shuffle_rng=np.random.default_rng(3000 + i),
        )

    vec_path = Path("cache/valence-vectors.npz")
    tmp_v = vec_path.with_suffix(".tmp.npz")
    np.savez(tmp_v, **{k: v.astype(np.float64) for k, v in vectors.items()})
    tmp_v.replace(vec_path)

    test_prompts = confirmatory_test_prompts()
    val_prompts = validation_control_prompts()
    stimuli_hash = hashlib.sha256(
        json.dumps(
            {
                "cal_tune": calibration_tune_prompts(),
                "cal_gate": calibration_gate_prompts(),
                "val": val_prompts,
                "test": test_prompts,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    manifest = {
        "status": "frozen_pre_transfer",
        "models": {
            "donor": {"name": "Qwen/Qwen2.5-1.5B", "revision": "8faed761d45a263340a0528343f099c05c9a4323", "native_layer": lq_nat, "swap_layer": lq_swap},
            "recipient": {"name": "ibm-granite/granite-3.1-2b-base", "revision": "bcf4e33e7debde263041db41869f9cdbeaae3f01", "native_layer": lg_nat, "swap_layer": lg_swap},
            "classifier": {"name": "distilbert/distilbert-base-uncased-finetuned-sst-2-english", "revision": "714eb0fa89d2f80546fda750413ed43d93601a13"},
        },
        "doses": [-1.0, -0.5, 0.0, 0.5, 1.0],
        "max_new_tokens": 16,
        "budget": corpora["budget"],
        "seeds": SEEDS,
        "panel_counts": counts,
        "calibration_gate": cal,
        "input_sha256": {
            "corpora": sha256_file("cache/valence-corpora.json"),
            "replication": sha256_file("results/replication.json"),
            "stimuli": stimuli_hash,
            "vectors": sha256_file(vec_path),
            "preregistration": sha256_file("docs/preregistration.md"),
        },
        "geometry": geometry,
    }
    manifest_path = Path("results/valence-manifest.json")
    tmp_m = manifest_path.with_suffix(".tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print("=== FROZEN GEOMETRY SUMMARY (native layers", lq_nat, "->", lg_nat, ") ===", flush=True)
    for key in [
        "fact",
        "neutral_s20261130",
        "neutral_s20261201",
        "neutral_s20261202",
        "indomain_s20261130",
        "indomain_s20261201",
        "indomain_s20261202",
        "neutral_sent_s20261130",
        "indomain_poscut_s20261130",
        "fact_swap",
        "neutral_swap_s20261130",
        "indomain_swap_s20261130",
    ]:
        g = geometry[key]
        print(
            f"  {key:24s} rank={g['rank']:3d} PR={g['cross_participation_ratio']:5.1f} "
            f"pinnedE={g['pinned_energy_fraction']:.3f} "
            f"cos_full={g['cosine_full']:+.3f} cos_supp={g['cosine_supported']:+.3f} "
            f"cos_null={g['cosine_nullspace']:+.3f} normR={g['unnormalized_norm_ratio_full']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    freeze()
