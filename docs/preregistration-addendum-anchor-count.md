# Addendum: does a factual key with more anchors than dimensions carry valence?

Status: **shelved, 10 December 2026. Not run, not frozen.** Paul chose to record the pre-data geometry as an exploratory note instead; see [Pinning geometry](../results/interpretation.md#pinning-geometry-10-december). If the question is reopened, this draft would need approval and a frozen manifest before any valence evaluation, as the [original preregistration](preregistration.md) did. The geometry marked *pre-data* below was computed on 10 December from existing Stage 1 and confirmatory caches, before approval.

## Why this addendum

In the confirmatory run, the factual key fitted on 506 anchors kept 45% of Granite's native valence slope on generated text and 26% on the next-word margin. Keys fitted on 506 Yelp reviews kept 127% and 94% (three seeds pooled). Exploratory follow-ups showed two more things:

- the arbitrary nullspace part of these maps does nothing on average;
- the fact key's supported part beats controls confined to its own slice on the margin, 26% against about 0%.

[Results and follow-ups](../results/interpretation.md)

Every map had fewer anchors (506) than donor dimensions (1,536). Two readings fit those data:

1. **Coverage.** The fact key fails mainly because it pins too little of the donor space. With more of the space well determined, it would carry much more valence.
2. **Content.** The fact key fails because factual subject states barely vary along valence-relevant directions. More facts mostly add weakly determined directions, so the gap to the review key stays.

Centring *N* rows leaves rank at most *N* − 1. A key fitted on at least 1,537 distinct anchors in general position can therefore reach full rank 1,536. At that point the arbitrary completion acts on nothing in the donor space, and the supported/nullspace split from H3 collapses.

Full rank is not the same as being well determined, though. Directions with tiny singular values are fixed only nominally. This addendum therefore measures coverage directly instead of equating it with *N*.

## What is known before this addendum

Behaviour at *N* = 506, native layers, from the confirmatory run:

| Key | Generation retention | Margin retention |
|---|---|---|
| Fact, full map | 45.4% (19.2–80.2) | 26.5% (23.7–29.2) |
| Fact, supported part | 66.7% (38.2–107.0) | 26.4% |
| Review, full map, 3 seeds pooled | 127.5% (101.3–164.5) | 93.6% (92.1–95.3); 88.7–102.6% by seed |
| Review, full map, seed 20261130 | 149.9% (114.2–200.2) | 102.6% |
| Best random direction | 39.6% | 19.9% |
| Best shuffled factual map | 28.7% (3.3–57.6) | −5.5% |

*Pre-data geometry.* For each key, the singular values of the centred cross-covariance *X*ᵀ*Y* are taken relative to the largest. "Strong" directions are those above 10⁻². "Moderate or stronger" directions are those above 10⁻³. *E*₂ and *E*₃ are the share of the unit donor valence direction's energy that lies in each set. The fact rows draw from the 913 distinct clean Stage 1 facts. Each size uses 20 random subsets (numpy `default_rng` seeds 0–19) and shows the median with the range.

| Key | Strong | *E*₂ | Moderate or stronger | *E*₃ | Margin retention |
|---|---|---|---|---|---|
| Fact, 256 | 156 (147–163) | 0.15 (0.13–0.18) | 255 (253–255) | 0.24 (0.22–0.26) | — |
| Fact, 506 | 162 (154–169) | 0.16 (0.15–0.17) | 426 (420–435) | 0.38 (0.35–0.40) | — |
| Fact, frozen 506 training key | 164 | 0.17 | 427 | 0.39 | 26.5% |
| Fact, 690 | 158 (154–162) | 0.16 (0.14–0.17) | 482 (476–488) | 0.42 (0.41–0.45) | — |
| Fact, all 913 | 151 | 0.15 | 515 | 0.45 | — |
| Neutral prose, 506, three seeds | 349–362 | 0.36–0.38 | 498–504 | 0.46–0.48 | 31–52% |
| Reviews, 506, three seeds | 115–123 | 0.82–0.83 | 420–434 | 0.91–0.92 | 89–103% |

Three patterns stand out:

1. Adding facts does not add strong directions. *E*₂ stays flat, within draw noise, at about 0.15.
2. *E*₃ rises slowly, from 0.24 at 256 facts to 0.45 at 913.
3. Review keys put most of the valence direction into a small strong subspace.

On these figures the content reading is the expected result. This addendum tests that prediction rather than assuming it.

## Anchor sets

Anchor sets come from the [data plan](anchor-count-data-plan.md). Let *P* be the clean factual fit pool, deduplicated and capped at 2,304 rows, and let *N*max = |*P*|, between 1,710 and 2,304. *N*\* = ⌊0.9 · *N*max⌋ falls between 1,539 and 2,073.

1. **Factual ladder.**
   - Levels: *N* ∈ {506, 768, 1,024, 1,280, 1,536, *N*\*}.
   - Every level uses five random subsets of *P* (seeds 9000–9004), nested within each seed. For example, the 768 set for seed 9000 contains its 506 set.
   - A single fit on the whole pool is also reported, descriptively.
2. **Review ladder.** Five independent, disjoint, label-balanced Yelp samples of size *N*\* (seeds 9010–9014; data plan). Each sample has its own nested, label-stratified ladder at the same levels.
3. **Reference.** The frozen confirmatory 506-anchor keys, rebuilt from frozen vectors and not refitted.

The fact arm's inference is conditional on the pool *P*. Its five subsets share most of their rows at *N*\*. The review arm's samples are independent draws.

## Maps and vectors

The fit follows the frozen confirmatory procedure:

- centred, scaled orthogonal Procrustes on float64 states at Qwen block 22 and Granite block 27;
- the frozen Qwen valence direction as the donor direction;
- the carried vector *v* = *s* · *d*donor · *R*, norm-matched to the frozen native norm (5.67).

The supported map *R*supp = *U*ᵣ*V*ᵣᵀ and the full map are both fitted at every level; at full rank they coincide. **The decision quantities use the supported map.** The full map's arbitrary completion adds noise the size of a random direction at the low levels and is absent at *N*\*. The full map is reported alongside.

Geometry recorded for every key:

1. Numerical rank (threshold 10⁻⁸, as frozen), the counts above 10⁻² and 10⁻³, and *E*₂, *E*₃ and *E*ᵣ.
2. Cosine of *v* to the native Granite direction.
3. Stability:
   - the cosine between each subset's *v* and the whole-pool *v*;
   - at *N*\*, the cosine between the *v* from two disjoint halves of *P* (seed 9100).
4. Corrected Procrustes similarity, as in the follow-ups: the excess over the mean of three shuffled pairings (seeds 7000–7002).

## Readouts

1. **Primary for this addendum: next-word margin retention.** For each of the 240 confirmatory test prompts, take the slope of the signed valence logit margin against dose (±0.5, ±1 and baseline). Retention is the mean carried item slope divided by the mean native item slope. Probe words and dose grid are the confirmatory ones. It uses the `LastTokenTail` path from the confirmatory margin diagnostics, which was added in `cbfd826` after the freeze and matched the frozen full tail to 1.7e-5.
2. **Secondary: generated sentiment, run only under the condition below.**

**This swaps the primary readout from the original preregistration, and the swap was chosen after seeing confirmatory data.** The reasons:

- Norm-matched arbitrary directions keep about 40% on generated sentiment, which leaves little room to see a change.
- Single random draws on the margin range from −10% to +20%.
- The margin is deterministic and cheap enough to run at every level and subset.

**H4's verdict comes from the margin alone.** If a generation result exists and disagrees in sign or outcome category, the summary says so, and the disagreement is not resolved by choosing a readout.

## Controls

1. **At every level, for each fact subset:**
   - three shuffled-pair keys (shuffle seeds 2000–2002), scored on the supported map;
   - in-slice random directions inside that key's supported recipient slice span(*V*ᵣ), norm-matched: ten draws at 506 and *N*\* (seeds 4100–4109) and three at the other levels (seeds 4100–4102).

   The slice grows with *N*, so these controls change with the level. The full distribution of draws is reported, not only the mean. Review keys get no per-level controls, because the confirmatory run already established them.
2. **The *N*\* control gate.** Ten shuffled-pair keys are fitted on the seed 9000 *N*\* subset (seeds 2000–2009), and ten in-slice random directions are drawn in its slice (seeds 4100–4109). The best of each is chosen by signed margin slope on the frozen 40-prompt validation panel. The seed 9000 *N*\* fact key must beat both on the test panel, with the 97.5% interval of the difference above zero. **If the gate fails, H4 is reported as outcome 4 (inconclusive), whatever *F* is.**

## Hypothesis H4 and decision rules

All quantities are margin retentions of supported maps from the new pools:

| Quantity | Definition |
|---|---|
| *R*fact(*N*) | mean over the five fact subsets at level *N* |
| *R*rev(*N*) | mean over the five review samples at level *N* |
| Δfact | *R*fact(*N*\*) − *R*fact(506) |
| Δrev | *R*rev(*N*\*) − *R*rev(506) |
| DiD | Δfact − Δrev; the review arm absorbs gains that come from any key getting more anchors |
| Gap₅₀₆ | *R*rev(506) − *R*fact(506) |
| ***F*** | DiD / Gap₅₀₆, the fraction of the 506-anchor gap that more facts close beyond what reviews gain |

**Inference.** A two-stage paired bootstrap: 10,000 draws, seed 20261210, 95% intervals.

- Each draw resamples the 24 test families with replacement.
- Each draw also resamples, with replacement, the five fact subsets and the five review samples, keeping all levels of a seed together.
- Five draws with replacement understate the between-sample variance by a factor of 4/5. Each resampled arm mean's deviation from its full-sample mean is therefore scaled by √(5/4).
- Gap₅₀₆ is near 68 points and well separated from zero, so the ratio is stable.

The expected 95% half-width of *F* is about 0.1–0.15. That estimate comes from the spread of the 506-anchor review keys (SD about 8 points) and the fact subsets.

**Outcomes:**

1. **More facts close most of the gap:** the lower bound of *F* is at least 0.5, and the lower bound of Δfact is above 0.
2. **More facts close some of the gap:** the lower bound of *F* is above 0.15 but below 0.5, and the lower bound of Δfact is above 0.
3. **No fact-specific gain beyond the review arm:** the upper bound of *F* is below 0.15.
4. **Inconclusive:** any other pattern. This includes an *F* that qualifies for outcome 1 or 2 while Δfact does not, which is reported as "the gap narrows because reviews fall". It also includes a failed *N*\* control gate.

Every outcome statement reports Δfact and Δrev with their intervals beside *F*.

**Geometry rider.** It sets the wording of outcome 3 and is fixed now. It uses the mean *E*₃ of the five fact subsets at *N*\*.

- At 0.80 or above, which is near the reviews' 0.91, outcome 3 reads **"pinned but not carried"**: the valence direction is well determined, yet the map still does not carry it.
- Below 0.80, it reads **"facts do not pin the valence direction"**: more facts add only weakly determined directions, so coverage of the valence direction is never reached.

Both are versions of the content reading.

**Prediction, stated before any data.** Outcome 3, worded "facts do not pin the valence direction". From the pre-data trend, *E*₂ should stay near 0.15, and *E*₃ should end near 0.5–0.6.

**Mechanism decomposition, secondary.** For each subset seed *s*:

- Split *d*donor into *d*∥, its projection onto the supported donor span *U*ᵣ of that seed's 506 subset, and the remainder *d*⊥.
- Carry each part through the 506 and *N*\* supported maps of the same seed, unnormalised, at the full vector's scale.
- Write the change from *R*fact(506) to the *N*\* retention as three margin terms:
  - **re-estimation**: slope(*d*∥ through *R*\*) − slope(*d*∥ through *R*₅₀₆);
  - **coverage**: slope(*d*⊥ through *R*\*), since *d*⊥ carries nothing through the 506 supported map;
  - **normalisation**: the difference between the normalised and unnormalised 506 vectors.
- Re-estimation set against coverage is the test. The split is repeated with *U* taken at the 10⁻³ threshold, the *E*₃ set, which matches this addendum's definition of coverage. Slopes are additive in the vector, so the parts are checked to sum to the total.

**Pool-shift check, descriptive.** The new pool differs from the Stage 1 training set: it adds new relations, LAMA templates and more prompts that open with the subject. The mean margin of the five new-pool 506 fact subsets is reported beside the frozen key's 26.5%. Δfact, DiD and *F* are read only within the new pool. Margin retention is also reported by source: Stage 1, new CounterFact and LAMA.

## Conditional generation check

Generation runs only if the margin outcome is 1 or 2. It uses:

- the seed 9000 *N*\* fact key, the one the control gate tests;
- the best of its ten shuffled-pair keys, chosen on the validation panel by the frozen generation rule;
- the frozen DistilBERT readout, generation settings and 240-stem test panel;
- the frozen `random_best`, native and baseline generations, reused from the confirmatory run with the same panel, code and settings.

It is read against the original H1 rule: at least 30% of the native slope; beats `random_best` and the shuffled control, with 97.5% intervals above zero; at least 90% coherence. The rule's supported-part sign clause holds automatically at full rank.

The change from the frozen 45.4% is reported but labelled as confounded by the change of pool. This check does not decide H4. Under outcome 3 or 4 no generation runs, which saves about 3–4 h.

## Gates that stop the run

1. **Extraction reproduction.** Defined in the data plan: the rebuilt Stage 1 batches must give identical hit sets and states within a relative 1e-5.
2. **Frozen-vector reproduction.** The frozen 506 fact and review vectors must rebuild exactly from the frozen anchors, as in the follow-ups.
3. **Factual-swap check.**
   - Fit a key on the whole pool *P* at Stage 1's swap layers, Qwen 12 and Granite 14.
   - Score it on the 224 held-out Stage 1 clean swaps. A new fixed-layer entry point reuses `make_swaps`, `score` and the answer matcher, with no grid search.
   - Compare its per-swap hits with Stage 1's stored per-swap random and shuffled hits, using the paired cluster bootstrap in `replicate.py` (seed 42, 5,000 draws).
   - It must beat both. If it does not, the pipeline is suspect: stop and report to Paul before any valence evaluation.
4. **Pool size.** A pool under 1,710 clean anchors stops the run (data plan).

## Exploratory, reported separately

1. A fact key without the three relations that have the most rows in *P*, identified at freeze. It is fitted at the largest size the rest allows, beside a review sample of the same size.
2. Margin retention across the 5 × 5 valence layer grid at *N*\*, for the seed 9000 fact key and the seed 9010 review key, beside corrected similarity and *E*₃.
3. Whether margin retention across all keys follows *E*₂, *E*₃ or raw *N* most closely.

## Freeze

Before any valence evaluation, a freeze step writes `results/anchor-count-manifest.json`. It holds:

- every anchor ID list by level and seed, and the review texts;
- SHA-256 hashes of the state caches and carried vectors;
- the geometry above and the control seeds;
- the clean-pool relation counts;
- the git commit of this addendum.

The manifest is committed locally first. Because geometry is computed at freeze, it will hint at the result. Cosine to native predicted margin retention with ρ = 0.92 pooled over fact and review keys on the valence grid, and 0.54 within fact keys alone. The decision rules are fixed now so that the hint cannot move them.

## Compute and limits

1. **Compute.** Estimated from about 415 margin vectors at 33–47 s each:

   | Stage | Estimate |
   |---|---|
   | Extraction (data plan) | 5–8 h without LAMA, 12–15 h with it |
   | Margins for ladders, controls, decomposition and selection | about 4–6 h |
   | Conditional generation | about 3–4 h |

   Without generation, the total is about 9–14 h without LAMA, or 16–21 h with it, run in resumable chunks.
2. **Scope.** The results cover one ordered pair of small base models, one concept and fixed native layers. A positive result would show that coverage matters for this pair and concept. It would not show that a factual key is general.
3. **Local only.** All work stays local, with no pushes or posting, and the house compute limits apply.

## Decisions for Paul

1. **Approve or decline the run as designed.** Recommended: approve the extraction and margin stages. The pre-data geometry already predicts outcome 3, so the run mainly tests that prediction, at about 9–21 h of CPU depending on whether LAMA is needed.
2. **Primary readout.** The draft makes the margin primary for H4, a change made after seeing data and disclosed above. The alternative keeps generation primary. That costs about 3–4 h more and adds about 40 points of noise from arbitrary directions. Recommended: the margin.
3. **LAMA licence.** LAMA T-REx is CC BY-NC 4.0. That is fine for this local, non-commercial study, but any publication would need to credit it.
