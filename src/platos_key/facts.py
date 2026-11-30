"""Select CounterFact records and assign whole subjects to folds."""
import json
import random
import unicodedata
from pathlib import Path

# The Stanford post gives examples but no complete relation inventory.
# These are the 16 CounterFact relations used by P0rt's reproduction.
RELATIONS = (
    "P17", "P27", "P495", "P37", "P103", "P1412", "P364", "P176",
    "P178", "P449", "P413", "P106", "P136", "P937", "P36", "P131",
)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def select(path, limit=8800):
    records = json.loads(Path(path).read_text())
    unique = {}
    for record in records:
        row = record["requested_rewrite"]
        relation, subject = row["relation_id"], row["subject"]
        if relation not in RELATIONS or row["prompt"].count("{}") != 1:
            continue
        key = (relation, normalize(subject))
        unique.setdefault(key, (record["case_id"], row))
    rows = random.Random(20261130).sample(list(unique.values()), min(limit, len(unique)))
    subjects = sorted({normalize(row["subject"]) for _, row in rows})
    random.Random(0).shuffle(subjects)
    fold = {}
    for index, subject in enumerate(subjects):
        fold[subject] = "train" if index < int(0.55 * len(subjects)) else (
            "validation" if index < int(0.75 * len(subjects)) else "test"
        )
    facts = []
    for case_id, row in rows:
        before, after = row["prompt"].split("{}")
        subject, answer = row["subject"], row["target_true"]["str"]
        facts.append({
            "id": case_id, "subject": subject, "relation": row["relation_id"],
            "before": before, "after": after, "answer": answer,
            "fold": fold[normalize(subject)],
            "answer_in_subject": normalize(answer) in normalize(subject),
        })
    return sorted(facts, key=lambda fact: fact["id"])


if __name__ == "__main__":
    facts = select("data/counterfact.json")
    Path("cache/facts.json").write_text(json.dumps(facts, indent=2) + "\n")
    print(f"Selected {len(facts)} facts")
