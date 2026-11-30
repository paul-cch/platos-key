"""Record each model's recalled facts and the subject state after every block."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .model import batches, block_hooks, encode, greedy_hits, load


@torch.inference_mode()
def extract(name, batch_size):
    facts = json.loads(Path("cache/facts.json").read_text())
    print(name, "loading", flush=True)
    tokenizer, model = load(name)
    encoded = [(fact["id"], encode(tokenizer, fact)) for fact in facts]
    encoded = [(fact_id, ex) for fact_id, ex in encoded if ex is not None]
    print(name, "encoded", len(encoded), "of", len(facts), flush=True)
    layers = range(1, model.config.num_hidden_layers + 1)
    ids, positions, keys = [], [], []
    start = monotonic()
    for number, indices in enumerate(batches([len(ex.ids) for _, ex in encoded], batch_size)):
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
        if hits.any():
            ids.extend(fact_id for (fact_id, _), hit in zip(items, hits) if hit)
            positions.extend(np.array(pos)[hits])
            keys.append(np.stack(states, axis=1)[hits].astype(np.float32))
        if number % 10 == 0:
            print(f"{name} batch {number} recalled {len(ids)} in {monotonic() - start:.0f}s", flush=True)
    path = Path(f"cache/{name}.npz")
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, fact_ids=ids, positions=positions, keys=np.concatenate(keys),
             encodable=len(encoded), n_layers=len(layers))
    temporary.replace(path)
    print(f"{name} recalled {len(ids)}/{len(encoded)} in {monotonic() - start:.0f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["qwen15", "granite2"])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    extract(args.model, args.batch_size)
