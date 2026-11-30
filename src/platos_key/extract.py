"""Record each model's recalled facts and the subject state after every block."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .model import batches, block_hooks, encode, greedy_hits, load


def save_states(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


@torch.inference_mode()
def extract(name, batch_size):
    fact_bytes = Path("cache/facts.json").read_bytes()
    facts = json.loads(fact_bytes)
    model_path = Path("models", name)
    files = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in model_path.iterdir() if p.is_file())
    manifest = json.dumps([1, name, batch_size, torch.__version__, files]).encode()
    fingerprint = hashlib.sha256(fact_bytes + manifest).hexdigest()[:16]
    checkpoints = Path("cache", f"extract-{name}-{fingerprint}")
    checkpoints.mkdir(exist_ok=True)
    print(name, "loading", flush=True)
    tokenizer, model = load(name)
    encoded = [(fact["id"], encode(tokenizer, fact)) for fact in facts]
    encoded = [(fact_id, ex) for fact_id, ex in encoded if ex is not None]
    print(name, "encoded", len(encoded), "of", len(facts), flush=True)
    layers = range(1, model.config.num_hidden_layers + 1)
    ids, positions, keys = [], [], []
    start = monotonic()
    for number, indices in enumerate(batches([len(ex.ids) for _, ex in encoded], batch_size)):
        checkpoint = checkpoints / f"{number:04}.npz"
        if checkpoint.exists():
            with np.load(checkpoint) as saved:
                ids.extend(saved["fact_ids"])
                positions.extend(saved["positions"])
                keys.append(saved["keys"])
            continue
        items = [encoded[i] for i in indices]
        examples = [ex for _, ex in items]
        pos = [ex.subject for ex in examples]
        rows = list(range(len(items)))
        states = []

        def capture(_layer, state):
            states.append(state[rows, pos].float().numpy())

        with block_hooks(model, layers, capture):
            hits = greedy_hits(model, tokenizer, examples)
        if number == 0:
            greedy_hits(model, tokenizer, examples[:4], check_head=True)
        batch_ids = np.array([fact_id for fact_id, _ in items])[hits]
        batch_pos = np.array(pos)[hits]
        batch_keys = np.stack(states, axis=1)[hits]
        save_states(checkpoint, fact_ids=batch_ids, positions=batch_pos, keys=batch_keys)
        ids.extend(batch_ids)
        positions.extend(batch_pos)
        keys.append(batch_keys)
        if number % 10 == 0:
            print(f"{name} batch {number} recalled {len(ids)} in {monotonic() - start:.0f}s", flush=True)
    path = Path(f"cache/{name}.npz")
    save_states(path, fact_ids=ids, positions=positions, keys=np.concatenate(keys),
                encodable=len(encoded), n_layers=len(layers))
    print(f"{name} recalled {len(ids)}/{len(encoded)} in {monotonic() - start:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["qwen15", "granite2"])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    extract(args.model, args.batch_size)
