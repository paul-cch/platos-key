# Plato’s Key on two small base models

This project tests whether Granite-3.1-2B can use a factual representation from Qwen2.5-1.5B. A donor state for one subject replaces a recipient state for another. We count a hit when Granite starts its answer with the donor’s answer.

1. Choose 8,800 CounterFact facts and split whole subjects into training, validation, and test. Ask both models each fact. Keep the facts that both answer correctly.
2. Save the hidden state after each decoder block at the last subject token. That token is where the swap happens. Save the model states to disk so the two models can run in separate processes.
3. At each candidate pair of blocks, subtract each model’s mean training state. Find the rotation that brings paired states into agreement. Match the overall spread with one scale, then add the recipient’s mean back.
4. Use validation swaps to choose the layers. Test on new subjects. Compare the mapped state with Granite’s own donor-subject state, random rotations, and rotations fitted after shuffling the training pairs.
5. Run the same procedure with the two artefact filters disabled. Compare both procedures on a common clean test panel as well as their own test sets.

The Stanford post did not release its prompts and full relation inventory. This run uses the 16 CounterFact relations from P0rt’s rerun. [Sources and study scope](docs/sources.md)

## Reproduce the local run

Use Python 3.12 and leave about 11 GB free on disk for models, dependencies, and states. Float32 Granite needs roughly 10 GB for loaded weights.

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
python3 scripts/fetch.py qwen15 granite2 sentiment
mkdir -p data cache
curl -fL https://rome.baulab.info/data/dsets/counterfact.json -o data/counterfact.json
scripts/cpu.sh -m platos_key.facts
scripts/cpu.sh -m platos_key.extract qwen15
scripts/cpu.sh -m platos_key.extract granite2
scripts/cpu.sh -m platos_key.replicate
```

`scripts/cpu.sh` sets four threads and runs at a lower scheduling priority. Run the model commands in sequence. The extraction cache stores states and recall IDs. `results/replication.json` records aggregate scores, per-swap hits, validation scores, test intervals, and input hashes. To rerun a single artefact branch, pass `--branch filtered` or `--branch unfiltered`.

After fetching the checkpoints and building the facts, `scripts/run-local.sh` runs the full local pipeline. Restart the same command after an interruption. It reuses saved extraction batches, validation scores, and completed phases.

The exploratory native steering checks use the same local checkpoints. The classifier runs in a separate process after generation.

```bash
scripts/cpu.sh -m platos_key.native qwen15
scripts/cpu.sh -m platos_key.native granite2
scripts/cpu.sh -m platos_key.summarize_native
```

To rebuild the figures and working tables from the saved results, run:

```bash
scripts/cpu.sh -m platos_key.figures
scripts/cpu.sh -m platos_key.results_note
```

The interpretation notes compare the filtered and unfiltered runs and review the native completions. [Results and choices](results/interpretation.md)

The proposed experiment compares factual, neutral-text, and in-domain map fits. [Pre-registration draft](docs/preregistration.md)

## License

MIT; see [LICENSE](LICENSE). The self/other stimuli in `stimuli/selfother.json` come from SauersML under their own MIT licence, in [stimuli/LICENSE-SauersML.txt](stimuli/LICENSE-SauersML.txt). Datasets and model checkpoints fetched by the scripts keep their own licences.
