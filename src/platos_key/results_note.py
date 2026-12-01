"""Write local working notes from completed result files."""
import json
from pathlib import Path

import numpy as np

from .facts import normalize


def pct(value):
    return f"{100 * value:.1f}%"


def accuracy(result):
    interval = "–".join(pct(value) for value in result["ci95"])
    return f'{pct(result["accuracy"])} ({result["hits"]}/{result["n"]}, {interval})'


def paired_swap_difference(clean, raw, facts):
    assert clean["swaps"] == raw["swaps"]
    delta = np.array(clean["raw_hits"]["rotation"]) - np.array(raw["raw_hits"]["rotation"])
    clusters = {}
    for row, (donor, _) in enumerate(clean["swaps"]):
        fact = facts[donor]
        cluster = (fact["relation"], normalize(fact["answer"]))
        clusters.setdefault(cluster, []).append(row)
    sizes = np.array([len(rows) for rows in clusters.values()])
    differences = np.array([delta[rows].sum() for rows in clusters.values()])
    draws = np.random.default_rng(42).integers(len(clusters), size=(5000, len(clusters)))
    replicates = differences[draws].sum(1) / sizes[draws].sum(1)
    return delta.mean(), np.quantile(replicates, [0.025, 0.975])


def comparison(data):
    clean, raw = data["filtered"], data["unfiltered"]
    lines = [
        "# Factual state transfer", "",
        "Qwen2.5-1.5B base → Granite-3.1-2B base on the hp-workstation CPU.",
        "The table gives the hit rate and a 95% bootstrap interval over relation/answer clusters.", "",
        "| Test panel | Layer pair | Factual rotation | Self-swap | Random | Shuffled |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, run, panel in [
        ("Filtered", clean, "test"),
        ("Unfiltered", raw, "test"),
        ("Unfiltered on the common clean panel", raw, "common_clean_test"),
    ]:
        layers = " → ".join(map(str, run["layers"]))
        scores = [accuracy(run[panel]["conditions"][m]) for m in ["rotation", "self", "random", "shuffle"]]
        lines.append("| " + " | ".join([name, layers, *scores]) + " |")

    facts = {row["id"]: row for row in json.loads(Path("cache/facts.json").read_text())}
    delta, (lower, upper) = paired_swap_difference(clean["test"], raw["common_clean_test"], facts)
    lines += [
        "",
        f'Both models recalled {data["joint"]} of {data["facts"]:,} candidate facts. '
        f'The filters flagged {len(data["first_token"])} first-token positions and '
        f'{data["answer_in_subject"]} answers inside their subject, '
        f'with {data["filter_overlap"]} in both sets. {data["clean"]} facts remained.',
        "",
        f'The filtered run kept {pct(clean["test"]["retention"])} of its self-swap accuracy '
        f'and the unfiltered run kept {pct(raw["test"]["retention"])}. '
        f'The filtered procedure scores {100 * delta:+.1f} percentage points higher '
        f'on identical clean swaps (paired 95% CI {100 * lower:+.1f} to {100 * upper:+.1f}). '
        "This comparison includes any effect of reselecting layers.",
        "",
        "| Filter branch | Train facts | Validation accuracy | Donor-answer clusters in test |",
        "| --- | --- | --- | --- |",
    ]
    for name, run in [("Filtered", clean), ("Unfiltered", raw)]:
        val = run["validation_hits"] / run["validation_n"]
        lines.append(f'| {name} | {run["fold_counts"]["train"]} | {pct(val)} | {run["test"]["clusters"]} |')
    lang = {"P37", "P103", "P364"}
    relations = clean["test"]["relations"]
    n_language = sum(row["n"] for rel, row in relations.items() if rel in lang)
    hits_language = sum(row["rotation"] for rel, row in relations.items() if rel in lang)
    n_hot = sum(row["n"] for row in relations.values())
    hits_hot = sum(row["rotation"] for row in relations.values())
    lines += [
        "",
        f"The three language relations defined in P0rt’s comparison account for "
        f"{n_language}/{n_hot} clean swaps and {hits_language}/{hits_hot} mapped hits here.",
        "",
        "Stanford reported 34–46% factual transfer, 41% median, and 55% median self-swap. "
        "Its strongest control per pair ranged from 0.6% to 2.2% across 11 controls. "
        "P0rt reported 31.1–38.4% transfer, 34.5–45.6% self-swap and 5.8–8.6% for its best control. "
        "Its controls include a mean key. The blog did not test this pairing, and "
        "the studies differ in checkpoints, prompts, relation mix and layer search. "
        "Raw accuracy also depends on how easy it is for the recipient to use its own donor state. "
        "[Source details](../docs/sources.md)",
        "",
        "The test intervals condition on this model pair, subject split, and chosen maps. "
        "The bootstrap groups repeated donor answers within relations and does not model every reused recipient context.",
        "",
    ]
    return "\n".join(lines)


def native_notes(data):
    lines = [
        "# Exploratory native steering", "",
        "Doses multiply each model’s native mean difference norm.",
        "Slope intervals resample prompts inside each pilot panel.",
        "First-person phrasing and own-pain terms are keyword proxies. Check the original continuations for ownership.", "",
        "| Model | Outcome | Block | Condition | Means at −2, −1, 0, +1, +2 | Slope and 95% CI |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, concepts in data["models"].items():
        for run in concepts.values():
            for kind, results in run["results"].items():
                for condition, summary in results.items():
                    means = ", ".join(pct(value) for value in summary["means"])
                    lower, upper = summary["slope_ci95"]
                    lines.append(
                        f'| {name} | {kind} | {run["layer"]} | {condition} | {means} | '
                        f'{summary["slope"]:+.3f} [{lower:+.3f}, {upper:+.3f}] |'
                    )
    lines += ["", "[Pre-registration draft](../docs/preregistration.md)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    for source, target, render in [
        ("replication", "replication-notes", comparison),
        ("native-pilot", "native-pilot-notes", native_notes),
    ]:
        root = Path("results")
        data = json.loads((root / f"{source}.json").read_text())
        (root / f"{target}.md").write_text(render(data))
