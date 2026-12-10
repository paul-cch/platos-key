"""How strongly each anchor set pins the donor valence direction (exploratory, 10 December).

For a key fitted on anchors X (Qwen block 22) and Y (Granite block 27), take the
singular values of the centred cross-covariance X^T Y relative to the largest.
Count strong (> 1e-2) and moderate-or-stronger (> 1e-3) directions, and the share
of the unit donor valence direction's energy that lies in each set (E2, E3).
"""
import json
from pathlib import Path

import numpy as np

from .facts import normalize

THRESHOLDS = (1e-2, 1e-3, 1e-8)


def geometry(x, y, direction):
    x = x - x.mean(0)
    y = y - y.mean(0)
    u, s, _ = np.linalg.svd(x.T @ y, full_matrices=False)
    relative = s / s[0]
    energy = (direction @ u) ** 2
    out = {}
    for t in THRESHOLDS:
        keep = relative > t
        out[f"count_{t:g}"] = int(keep.sum())
        out[f"energy_{t:g}"] = float(energy[keep].sum())
    return out


def summarize(rows):
    keys = rows[0].keys()
    return {
        k: {"median": float(np.median([r[k] for r in rows])),
            "min": float(min(r[k] for r in rows)), "max": float(max(r[k] for r in rows))}
        for k in keys
    }


def main():
    facts = {f["id"]: f for f in json.loads(Path("cache/facts.json").read_text())}
    q = np.load("cache/qwen15.npz")
    g = np.load("cache/granite2.npz")
    q_row = {int(k): i for i, k in enumerate(q["fact_ids"])}
    g_row = {int(k): i for i, k in enumerate(g["fact_ids"])}
    q_pos = {int(k): int(p) for k, p in zip(q["fact_ids"], q["positions"])}
    g_pos = {int(k): int(p) for k, p in zip(g["fact_ids"], g["positions"])}
    clean = sorted(
        i for i in set(q_row) & set(g_row)
        if not facts[i]["answer_in_subject"] and q_pos[i] > 0 and g_pos[i] > 0
    )
    # The state is read at the last subject token, so equal prefixes give equal rows.
    distinct = {}
    for i in clean:
        distinct.setdefault((normalize(facts[i]["before"]), normalize(facts[i]["subject"])), i)
    pool = sorted(distinct.values())
    q_keys, g_keys = q["keys"], g["keys"]
    x_all = q_keys[[q_row[i] for i in pool], 21].astype(np.float64)
    y_all = g_keys[[g_row[i] for i in pool], 26].astype(np.float64)

    direction = np.load("cache/valence-directions-qwen15.npz")["L22"].astype(np.float64)
    direction /= np.linalg.norm(direction)

    result = {"clean_facts": len(clean), "distinct_prefixes": len(pool), "fact_subsets": {}}
    for n in (256, 506, 690):
        rows = []
        for seed in range(20):
            idx = np.random.default_rng(seed).choice(len(pool), n, replace=False)
            rows.append(geometry(x_all[idx], y_all[idx], direction))
        result["fact_subsets"][str(n)] = summarize(rows)
        print(n, result["fact_subsets"][str(n)]["energy_0.01"], flush=True)
    result["fact_all"] = geometry(x_all, y_all, direction)

    repl = json.loads(Path("results/replication.json").read_text())
    train = repl["filtered"]["train_ids"]
    result["fact_frozen_506"] = geometry(
        q_keys[[q_row[i] for i in train], 21].astype(np.float64),
        g_keys[[g_row[i] for i in train], 26].astype(np.float64), direction)

    qa = np.load("cache/valence-anchors-qwen15.npz", allow_pickle=True)
    ga = np.load("cache/valence-anchors-granite2.npz", allow_pickle=True)
    qa_row = {t: i for i, t in enumerate(qa["texts"])}
    ga_row = {t: i for i, t in enumerate(ga["texts"])}
    corpora = json.loads(Path("cache/valence-corpora.json").read_text())
    for corpus in ("neutral", "indomain"):
        result[corpus] = {}
        for seed, rows in corpora[corpus].items():
            texts = [r["text"] if isinstance(r, dict) else r for r in rows]
            result[corpus][seed] = geometry(
                qa["L22"][[qa_row[t] for t in texts]].astype(np.float64),
                ga["L27"][[ga_row[t] for t in texts]].astype(np.float64), direction)
    Path("results/pinning-geometry.json").write_text(json.dumps(result, indent=2) + "\n")
    print("wrote results/pinning-geometry.json")


if __name__ == "__main__":
    main()
