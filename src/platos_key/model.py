"""Load a frozen model and read or replace a decoder block's residual stream."""
import os
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(min(4, int(os.environ.get("PLATOS_THREADS", "4"))))
torch.set_num_interop_threads(1)


def load(name, dtype=torch.float32):
    path = f"models/{name}"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype, local_files_only=True, attn_implementation="sdpa"
    ).eval()
    return tokenizer, model


@dataclass
class Example:
    ids: list[int]
    subject: int
    answer_start: int


def encode(tokenizer, fact, answer=None):
    """Align the subject and answer against token IDs in the actual prompt."""
    prefix = fact["before"] + fact["subject"]
    prompt = prefix + fact["after"]
    answer = fact["answer"] if answer is None else answer
    subject = tokenizer.encode(prefix)
    prompt_ids = tokenizer.encode(prompt)
    answer_ids = tokenizer.encode(prompt.rstrip() + " " + answer)
    if prompt_ids[:len(subject)] != subject or answer_ids[:len(prompt_ids)] != prompt_ids:
        return None
    if not subject or len(prompt_ids) >= len(answer_ids):
        return None
    return Example(answer_ids, len(subject) - 1, len(prompt_ids))


def padded(sequences, pad_id, left=False):
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, seq in enumerate(sequences):
        dest = slice(width - len(seq), width) if left else slice(0, len(seq))
        ids[row, dest] = torch.tensor(seq)
        mask[row, dest] = 1
    return ids, mask


def batches(lengths, size):
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(order), size):
        yield order[start:start + size]


def pad_id(tokenizer):
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


@contextmanager
def block_hooks(model, layers, edit):
    def make_hook(layer):
        def hook(_module, _inputs, output):
            state = output[0] if isinstance(output, tuple) else output
            updated = edit(layer, state)
            if updated is None:
                return None
            return (updated, *output[1:]) if isinstance(output, tuple) else updated
        return hook

    handles = [
        model.model.layers[layer - 1].register_forward_hook(make_hook(layer))
        for layer in layers
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def greedy_hits(model, tokenizer, examples, check_head=False):
    """Teacher forcing is exact for whether greedy decoding starts with this answer."""
    ids, mask = padded([item.ids[:-1] for item in examples], pad_id(tokenizer))
    state = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    rows, cols, targets, end = [], [], [], []
    for row, item in enumerate(examples):
        answer_ids = item.ids[item.answer_start:]
        rows.extend([row] * len(answer_ids))
        cols.extend(range(item.answer_start - 1, len(item.ids) - 1))
        targets.extend(answer_ids)
        end.append(len(targets))
    best = model.lm_head(state[rows, cols]).argmax(-1)
    if check_head:
        full = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        assert torch.equal(best, full[rows, cols].argmax(-1)), "Optimized LM head disagrees"
    correct = best == torch.tensor(targets)
    return np.array([bool(correct[start:stop].all()) for start, stop in zip([0, *end], end)])
