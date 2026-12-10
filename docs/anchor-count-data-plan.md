# Data plan: a factual key with more anchors than dimensions

Status: **shelved, 10 December 2026. Not run.** Paul chose to record the pre-data geometry instead of running the test; see [Pinning geometry](../results/interpretation.md#pinning-geometry-10-december). The plan is kept in case the question is reopened.

This plan builds the anchor sets for the [anchor-count addendum](preregistration-addendum-anchor-count.md). The aim is a clean factual fit pool of 1,710 to 2,304 distinct anchors at the native valence layers: Qwen block 22 and Granite block 27. At 1,710, a 90% subset still has more than 1,537 rows, enough for a centred key of full rank 1,536. The exact full-rank cutoff is 1,708, so the floor leaves a two-row margin. The cap of 2,304 is 1.5 times the dimension. It keeps the review samples, the extraction and the margin stage at a known size.

Full rank does not guarantee that every direction is well determined, which the addendum measures directly. The fits use 90% subsets, which are 1.0 to 1.35 times the dimension. Five fresh matched sets of Yelp review anchors are built alongside.

## What we have now

1. Stage 1 sampled 8,800 facts from 16 CounterFact relations. 8,788 were tokenization-stable, 1,309 were recalled by both models, and 917 survived the two artefact filters. The clean facts split by subject into 506 training, 184 validation and 227 test facts.
2. The yield from a stable prompt to a clean anchor was 10.4% overall. It varies by relation from 0% to about 40%: P176 gives 3.5%, P178 30.7% and P103 39.5%.
3. The state is read at the last subject token, so it sees only the text up to and including the subject. Two facts with the same pre-subject text and the same subject therefore give identical rows. The 506 training facts contain 502 distinct prefixes, which is why the fact key's rank was 501, not 505. The 690 clean training and validation facts contain 686.
4. The cached Yelp pool (3,000 test rows) is nearly used up. The three confirmatory review samples and the three position-cut samples drew on up to about 2,600 of those reviews (1,251 distinct sentences and 1,356 distinct position-cut spans).

## Sources, in a fixed order

Sources are added in this order. A later source is fetched only if the stopping rule is not yet met.

1. **The rest of CounterFact (on disk).** CounterFact holds 21,232 unique relation–subject pairs across its 34 single-slot relations. Stage 1 sampled 8,800 of the 12,630 in its 16 relations, which leaves 12,432:
   - 3,830 in the Stage 1 relations. At their Stage 1 per-relation yields these give about 400 clean facts.
   - 8,602 in 18 relations Stage 1 never tested, with unknown yield.

   At the overall 10.4% yield the source gives about 1,300 before deduplication. 84% of these prompts start with the subject (10,459 of 12,432), against 58% in the Stage 1 training set, so deduplication will cost more than before. With the 686 Stage 1 facts this probably falls short of 2,048, so **source 2 is the expected path, not a contingency.**
2. **LAMA T-REx:**
   - about 34,000 Wikidata facts over 41 relations, under CC BY-NC 4.0;
   - archive at `https://dl.fbaipublicfiles.com/LAMA/data.zip` (75 MB, reachable on 10 December).

   Prompt construction:
   - *before* is the template text before `[X]`. *after* is the text between `[X]` and `[Y]`, with trailing whitespace stripped. `encode()` rejects prompts that end in a space.
   - A template is kept only if `[Y]` is followed by nothing or by a single ` .`. Templates with other text after `[Y]` are dropped (for example `[Y] citizen` or `by profession`). The template list is checked against `relations.jsonl` once it is downloaded.
   - LAMA rows get integer IDs from 1,000,000 plus their row index, disjoint from CounterFact case IDs (0–21,918).
   - **Guard:** if fewer than 90% of LAMA candidates encode in both tokenizers, stop and fix the construction. A construction bug must not pass as a low yield.
3. **Reserve, not planned:** PopQA (`akariasai/PopQA`, about 14,000 questions). Its question templates would need rewriting as cloze prompts. It is used only after reporting to Paul.

## Filters, identical to Stage 1

Each candidate goes through the Stage 1 code path (`encode`, `greedy_hits`):

1. tokenization-stable in both models;
2. recalled by both models, meaning greedy decoding starts with the full expected answer token sequence;
3. the answer is not inside the subject;
4. the last subject token is not at position zero in either model.

## Deduplication and held-out subjects

1. **One row per prefix, after all four filters.** Rows are keyed by normalised pre-subject text plus normalised subject. Within a key, Stage 1 rows take precedence, then the lowest ID among clean rows. Deduplicating before filtering could keep a row that is later filtered out and discard a clean row with the same state. The number of rows dropped per source is recorded.
2. **Across sources.** A LAMA fact whose relation and normalised subject already appear in CounterFact is dropped, whether or not the CounterFact fact was recalled.
3. **Stage 1 test subjects stay held out.** Any candidate whose normalised subject is in the Stage 1 test fold is excluded from fitting. This keeps the factual-swap check in the addendum clean.
4. **Stage 1 training and validation facts join the pool.** That adds 686 distinct prefixes. No layer is chosen on facts in this study, so the validation fold has no other use.

## Stopping rule

1. Extract source 1 and count the deduplicated clean fit pool, including the Stage 1 facts.
2. If the pool has fewer than 2,048 rows, extract source 2 and count again.
3. If the pool is still under 2,048 but at least 1,710, proceed with the whole pool, and record the shortfall in the manifest.
4. Under 1,710, a 90% subset could not safely reach full rank. Stop and report to Paul before using PopQA.
5. If the deduplicated pool exceeds 2,304, draw a seeded random subset of 2,304 (seed 9300). That subset becomes the pool. The Stage 1 facts get no precedence in the draw.
6. The rule depends only on counts, never on any valence result or geometry.

## Relation mix

The clean pool leans on a few relations. In the 917 clean Stage 1 facts, P103 (native language) has 248, P27 (citizenship) 153 and P37 (official language) 140. P176 (manufacturer) is large among recalled facts but mostly removed by the answer-in-subject filter. The primary key keeps the Stage 1 recipe and does not cap relations.

`results/anchor-count-pool.json` reports the clean-pool relation counts. The addendum's sensitivity key drops the three relations with the most rows in the final clean pool, identified at freeze.

## Matched review anchors

1. Extend `fetch_split` in `scripts/fetch_corpora.py` to take a row count, and fetch 30,000 rows of the Yelp Polarity test split into `data/yelp-polarity-test-30000.json`. The existing 3,000-row file is left alone. The cached rows gave about 89% usable reviews and 46% positives, so 30,000 rows leave room for five samples at the largest size.
2. Apply the confirmatory cleaning: ASCII, the first 1–2 sentences of 8–28 words, last token at position ≥ 1 in both models.
3. **New relative to the confirmatory cleaning:** deduplicate by extracted sentence as well as by cleaned review. The confirmatory seed 20261130 sample contained one duplicated sentence, which is why its rank was 504.
4. Exclude every review whose cleaned text was used in any of the three confirmatory review samples or the three position-cut samples. The exclusion is keyed on the cleaned review, not the sentence.
5. Draw five independent, disjoint, label-balanced samples (seeds 9010–9014), each the size of the top factual level *N*\* defined in the addendum. When a size is odd, the extra row is negative. Each sample's nested sub-ladder is label-stratified in the same way. Labels balance the samples only and never enter the fit. If the pool cannot fill five disjoint samples, fetch more rows from the same split before freeze.

## Extraction

1. **Changes to `extract.py`:**
   - a `--facts` input and an `--out` output, defaulting to `cache/anchorcount-{name}.npz`, so the Stage 1 caches are never overwritten;
   - a sorted `--layers` list, which goes into the checkpoint fingerprint so stale checkpoints cannot be reused;
   - a saved `layers` array.

   The readers in `replicate.py`, `valence_freeze.py` and `valence_followup.py` map layer to column through that array instead of `layer - 1`.
2. **Saved blocks.** States are saved at Qwen blocks 7, 11, 12, 15, 19, 22 and Granite blocks 10, 14, 16, 22, 27, 32. These are the valence grid layers plus the Stage 1 swap layers. Saving six blocks cuts disk use about sixfold.
3. **Yelp path.** Yelp states go through `valence_calibrate.extract_unique_anchor_states` (final token) at the same six blocks.
4. **Reproduction gate.** Stage 1 checkpoints store only the recalled rows, so the gate rebuilds the input batches instead. For each model, it rebuilds Stage 1 batches 0 and 121 (Qwen) and 0 and 118 (Granite) from `cache/facts.json` with `encode` and `batches(lengths, 64)`. It then re-runs those 64-fact batches in order through the modified script. Those checkpoints hold 2 and 25 recalled rows in Qwen and 16 and 30 in Granite. The checks:
   - the set of hits must equal each checkpoint's stored fact IDs exactly;
   - the states of the recalled rows must match to max|Δ| / max|ref| ≤ 1e-5 at every saved block.
5. **House limits:** four threads, `nice`, one model in memory at a time, resumable batch checkpoints, and `timeout --signal=TERM 6900` chunks.

## Time and disk estimates

Stage 1 extraction took 2,056 s in Qwen and 4,159 s in Granite for 8,788 prompts, about 0.23 s and 0.47 s per prompt. Yelp anchors ran at 0.6–1.3 s per text.

| Step | Items | Qwen | Granite |
|---|---|---|---|
| Source 1 | ~12,400 prompts | ~50 min | ~1.6 h |
| Source 2 (expected) | up to ~34,000 prompts | up to ~2.2 h | up to ~4.5 h |
| Yelp, five samples | 5 × *N*\*, so 7,700–10,400 texts | ~1.5–2 h | ~1.3–3.7 h |

Yelp ran at 0.68 s per text in Qwen and 0.59–1.29 s in Granite. Extraction totals about 5–8 h without source 2, and 12–15 h with it. Recall runs near 20% per model, so the saved states come to well under 1 GB, against about 32 GB free.

## Outputs

1. `cache/facts-anchorcount.json`: every candidate with its source, relation, prefix key, ID and fold flag.
2. `cache/anchorcount-{qwen15,granite2}.npz`: recalled IDs, positions, the saved `layers` array and states.
3. `cache/anchorcount-yelp.json` and the matching Yelp state files.
4. `results/anchor-count-pool.json`: counts at each step for each source, including:
   - candidates, encodable, recalled by each model, joint, filtered and deduplicated;
   - relation mix;
   - the stopping-rule decision.

Everything stays local. Nothing is pushed, published or sent to anyone.
