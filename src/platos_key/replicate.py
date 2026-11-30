"""Fit on training facts, pick layers and control draws on validation, score test."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .alignment import fit
from .facts import normalize
from .model import batches, block_hooks, encode, greedy_hits, load


class Keys:
    def __init__(self, name):
        with np.load(f"cache/{name}.npz") as source:
            self.keys = source["keys"]
            self.layer_count = int(source["n_layers"])
            self.encodable = int(source["encodable"])
            self.index = {int(key): row for row, key in enumerate(source["fact_ids"])}
            self.first_token = {
                int(key) for key, pos in zip(source["fact_ids"], source["positions"]) if pos == 0
            }

    def get(self, ids, layer):
        return self.keys[[self.index[key] for key in ids], layer - 1]


def rank(seed, *values):
    return hashlib.sha256(repr((seed, *values)).encode()).digest()


def make_swaps(facts, pool, tokenizer):
    """Use a stable first eligible match with the same relation and pre-subject text."""
    groups = defaultdict(list)
    for key in pool:
        row = facts[key]
        groups[row["relation"], row["before"]].append(key)
    swaps = []
    for donor in pool:
        row = facts[donor]
        alternatives = []
        want = normalize(row["answer"])
        for recipient in groups[row["relation"], row["before"]]:
            other = facts[recipient]
            have = normalize(other["answer"])
            if normalize(row["subject"]) == normalize(other["subject"]):
                continue
            if want.startswith(have) or have.startswith(want):
                continue
            alternatives.append(recipient)
        for recipient in sorted(alternatives, key=lambda x: rank(1, donor, x)):
            example = encode(tokenizer, facts[recipient], row["answer"])
            if example is not None:
                swaps.append((donor, recipient, example))
                break
    return sorted(swaps, key=lambda item: rank(2, item[0]))


@torch.inference_mode()
def score(model, tokenizer, swaps, layer, values):
    examples = [item[2] for item in swaps]
    hits = np.zeros(len(examples), dtype=bool)
    for batch in batches([len(ex.ids) for ex in examples], 64):
        group = [examples[i] for i in batch]
        pos = [ex.subject for ex in group]
        patch = torch.from_numpy(values[batch])

        def replace(_layer, state):
            state = state.clone()
            state[range(len(group)), pos] = patch.to(state.dtype)
            return state

        with block_hooks(model, [layer], replace):
            hits[batch] = greedy_hits(model, tokenizer, group)
    return hits


def bootstrap(facts, swaps, hits):
    """Resample relation/answer clusters and keep all conditions paired."""
    groups = defaultdict(list)
    for index, (donor, _, _) in enumerate(swaps):
        fact = facts[donor]
        groups[fact["relation"], normalize(fact["answer"])].append(index)
    group_sizes = np.array([len(rows) for rows in groups.values()])
    count = len(group_sizes)
    draws = np.random.default_rng(42).integers(count, size=(5000, count))
    totals = group_sizes[draws].sum(1)
    rates = {}
    summary = {}
    for method, values in hits.items():
        group_hits = np.array([values[rows].sum() for rows in groups.values()])
        rates[method] = group_hits[draws].sum(1) / totals
        summary[method] = {
            "hits": int(values.sum()), "n": len(values), "accuracy": float(values.mean()),
            "ci95": np.quantile(rates[method], [0.025, 0.975]).tolist(),
        }
    deltas = {}
    for method in rates.keys() - {"rotation"}:
        deltas[method] = np.quantile(rates["rotation"] - rates[method], [0.025, 0.975]).tolist()
    keep = rates["self"] > 0
    return {
        "conditions": summary, "clusters": count, "rotation_minus_ci95": deltas,
        "retention": summary["rotation"]["accuracy"] / summary["self"]["accuracy"] if keep.any() else None,
        "retention_ci95": np.quantile((rates["rotation"][keep] / rates["self"][keep]), [0.025, 0.975]).tolist()
        if keep.any() else None,
    }


def experiment(facts, source, target, model, tokenizer, joint, clean, filtered, val_cap):
    eligible = clean if filtered else joint
    by_fold = {fold: [i for i in eligible if facts[i]["fold"] == fold]
               for fold in ["train", "validation", "test"]}
    train = by_fold["train"]
    validation = make_swaps(facts, by_fold["validation"], tokenizer)[:val_cap]
    test = make_swaps(facts, by_fold["test"], tokenizer)
    # This common panel holds test subjects and recipient contexts fixed across fits.
    common = make_swaps(facts, [i for i in clean if facts[i]["fold"] == "test"], tokenizer)
    print("Filtered", filtered, "facts", {k: len(v) for k, v in by_fold.items()},
          "validation/test swaps", len(validation), len(test), flush=True)
    val_donors = [item[0] for item in validation]
    depth = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55]
    donors = sorted({max(1, round(source.layer_count * d)) for d in depth})
    targets = sorted({max(1, round(target.layer_count * d)) for d in depth})
    settings = [
        1, filtered, val_cap, train, [(i, j, ex.ids) for i, j, ex in validation],
        [(p.stat().st_size, p.stat().st_mtime_ns) for p in (Path("cache/qwen15.npz"), Path("cache/granite2.npz"))],
    ]
    fingerprint = hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:16]
    progress = Path("cache", f"validation-{fingerprint}.json")
    saved = json.loads(progress.read_text()) if progress.exists() else {"grid": [], "controls": {}}
    grid = {(a, b): hits for a, b, hits in saved["grid"]}
    controls = saved["controls"]
    start = monotonic()

    def save_progress():
        temporary = progress.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "grid": [[a, b, n] for (a, b), n in sorted(grid.items())],
            "controls": controls,
        }))
        temporary.replace(progress)

    def compare(a, b):
        if (a, b) in grid:
            return
        map_ = fit(source.get(train, a), target.get(train, b))
        hits = score(model, tokenizer, validation, b, map_(source.get(val_donors, a)))
        grid[a, b] = int(hits.sum())
        save_progress()
        print(f"{'clean' if filtered else 'raw'} validation {a:2}->{b:2}  {hits.sum()}/{len(hits)}  {monotonic() - start:.0f}s",
              flush=True)

    def best():
        return min(grid, key=lambda layers: (-grid[layers], layers))

    for a in donors:
        for b in targets:
            compare(a, b)
    a, b = best()
    for x in range(max(a - 1, 1), min(a + 1, source.layer_count) + 1):
        for y in range(max(b - 1, 1), min(b + 1, target.layer_count) + 1):
            if (x, y) not in grid:
                compare(x, y)
    a, b = best()
    x, y = source.get(train, a), target.get(train, b)
    maps = {"rotation": fit(x, y)}
    control_draws = {}
    val_states = source.get(val_donors, a)
    for method, first_seed in [("random", 110), ("shuffle", 210)]:
        seeds = list(range(first_seed, first_seed + 8))
        counts = []
        for seed in seeds:
            key = f"{a},{b},{method},{seed}"
            if key not in controls:
                candidate = fit(x, y, **{method: np.random.default_rng(seed)})
                controls[key] = int(score(model, tokenizer, validation, b, candidate(val_states)).sum())
                save_progress()
                print(f"{method} seed {seed}: {controls[key]}/{len(validation)}", flush=True)
            counts.append(controls[key])
        winner = int(np.argmax(counts))
        maps[method] = fit(x, y, **{method: np.random.default_rng(seeds[winner])})
        control_draws[method] = {"seeds": seeds, "hits": counts, "winner": winner}

    def report(swaps):
        first = [item[0] for item in swaps]
        source_values = source.get(first, a)
        hits = {name: score(model, tokenizer, swaps, b, fn(source_values))
                for name, fn in maps.items()}
        hits["self"] = score(model, tokenizer, swaps, b, target.get(first, b))
        results = bootstrap(facts, swaps, hits)
        results["swaps"] = [[i, j] for i, j, _ in swaps]
        results["raw_hits"] = {name: values.astype(int).tolist() for name, values in hits.items()}
        rel = [facts[i]["relation"] for i in first]
        results["relations"] = {
            relation: {"n": rel.count(relation), **{
                name: sum(int(hit) for r, hit in zip(rel, values) if r == relation)
                for name, values in hits.items()
            }} for relation in sorted(set(rel))
        }
        return results

    result = report(test)
    common_result = result if filtered else report(common)
    print("Test", a, b, result["conditions"], flush=True)
    return {
        "train_ids": train, "fold_counts": {k: len(v) for k, v in by_fold.items()},
        "validation_n": len(validation), "validation_hits": grid[a, b], "layers": [a, b],
        "scale": maps["rotation"].scale, "control_draws": control_draws,
        "test": result, "common_clean_test": common_result,
        "grid": [[a, b, n] for (a, b), n in sorted(grid.items())],
    }


def position_norms(keys, joint, flagged, layer):
    ordinary = [i for i in joint if i not in flagged]
    typical = np.median(np.linalg.norm(keys.get(ordinary, layer), axis=1))
    all_flagged = sorted(keys.first_token.intersection(joint))
    return {
        "typical_norm": float(typical),
        "first_token_norm_over_typical": {
            i: float(v / typical)
            for i, v in zip(all_flagged, np.linalg.norm(keys.get(all_flagged, layer), axis=1))
        },
    }


def main(val_cap, branch):
    facts = {row["id"]: row for row in json.loads(Path("cache/facts.json").read_text())}
    source, target = Keys("qwen15"), Keys("granite2")
    joint = sorted(source.index.keys() & target.index.keys())
    first_token = source.first_token | target.first_token
    lexical = {i for i in joint if facts[i]["answer_in_subject"]}
    clean = [i for i in joint if i not in first_token | lexical]
    tokenizer, model = load("granite2")
    own_examples = [encode(tokenizer, facts[i]) for i in joint[:24]]
    assert greedy_hits(model, tokenizer, own_examples, check_head=True).all()
    result = {
        "models": ["qwen15", "granite2"],
        "input_sha256": hashlib.sha256(Path("data/counterfact.json").read_bytes()).hexdigest(),
        "facts": len(facts), "recalled": [len(source.index), len(target.index)],
        "encodable": [source.encodable, target.encodable], "joint": len(joint),
        "first_token": sorted(set(joint) & first_token), "answer_in_subject": len(lexical),
        "filter_overlap": len(lexical & first_token), "clean": len(clean),
        "joint_relations": dict(Counter(facts[i]["relation"] for i in joint)),
        "fact_hash": hashlib.sha256(Path("cache/facts.json").read_bytes()).hexdigest(),
    }
    out = Path("results/replication.json")
    if branch and out.exists():
        previous = json.loads(out.read_text())
        assert all(previous[key] == value for key, value in result.items())
        result = previous
    for name in [branch] if branch else ["filtered", "unfiltered"]:
        result[name] = experiment(facts, source, target, model, tokenizer, joint, clean,
                                  name == "filtered", val_cap)
        a, b = result[name]["layers"]
        result[name]["first_token_norms"] = [
            position_norms(source, joint, first_token, a),
            position_norms(target, joint, first_token, b),
        ]
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        temporary.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-cap", type=int, default=96)
    parser.add_argument("--branch", choices=["filtered", "unfiltered"])
    args = parser.parse_args()
    main(args.val_cap, args.branch)
