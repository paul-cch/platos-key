# Interpretation and decisions

The mapped factual state changed the answer on 92 of 224 clean swaps (41.1%, cluster bootstrap 95% CI 27.0–50.4%). The result is above both rotation controls. Native valence steering changed continuations in both base models, so valence is the stronger candidate for the transfer study.

## What ran

The restarted pipeline ran on the hp-workstation CPU from 19:45:51 to 23:57:53 UTC on 30 November 2026. Model processes ran sequentially under `nice 5` with four compute threads. The recipient ran in float32. The extraction cache has 1,662 recalled Qwen facts and 1,857 recalled Granite facts, from 8,788 tokenization-stable prompts in each model. Their intersection has 1,309 facts.

The filtered branch removed 384 facts with the answer inside the subject and eight with the last subject token at position zero in either model. The first-token states had norms 170–180 times the median non-first-token norm in Qwen and 372–397 times it in Granite at the clean selected layers. Both filters were applied together. The run cannot isolate the effect of either filter by itself.

Training, validation and test were assigned by normalized subject. The best validation layer pair was block 12 of 28 in Qwen and block 14 of 40 in Granite. The unfiltered run selected blocks 15 and 10. The layer search used a coarse depth grid and a local refinement. The two control families picked their best of eight seeds on validation. The answer matcher checks the full expected answer token sequence as the start of greedy decoding.

## What the replication supports

- The filtered result lines up with Stanford’s 41% median and 34–46% range. The clean self-swap score is 46.0% versus Stanford’s 55% median. The map retains 89.3% of the local self-swap score (95% CI 69.6–100.8%). Stanford’s range was 60–93%.
- P0rt reported 31.1–38.4% transfer, 34.5–45.6% self-swap, and 68–93% retention on other small model pairs. The clean score is somewhat higher in absolute terms and the interval spans that range. The 6.7% random and 4.9% shuffled controls are closer to P0rt’s strongest controls (5.8–8.6%) than Stanford’s (0.6–2.2%). The condition sets and datasets differ. P103, native language, alone supplied 11 of the 15 random hits, nine of the 11 shuffled hits, and 35 of the 92 mapped hits. These relations give repeated answer opportunities, which is why the interval clusters by relation and answer.
- The unfiltered map scored 32.4% on its own panel and 39.7% on the 224 common clean swaps. The clean procedure’s gain on the common panel is 1.3 percentage points (paired 95% CI −7.7 to +12.3). The large difference between the two headline scores shrinks when the swaps are held fixed. The filters change the training data, layer choice and evaluation cohort.
- The study verifies this directed pair and CounterFact-derived prompts. The original authors used different pairings and did not release a complete prompt or relation inventory. The inference here is conditional on one split and one pair. The intervention changes factual completions, which is the tested behaviour. It does not identify whether the donor representation explicitly contains an answer or enables the recipient to retrieve it.

[Detailed table and intervals](replication-notes.md) · [Raw per-swap hits](replication.json) · [Primary and community sources](../docs/sources.md)

## What the native pilots support

- On the 24 valence stems, the mean DistilBERT positive probability from dose −1 to +1 rose from 3.9% to 99.9% in Qwen and 4.2% to 89.4% in Granite. Paired changes were +96.0 points (95% CI +88.1 to +100.0) and +85.2 points (+70.3 to +97.0). Both matched-norm random slopes were close to zero. Baselines were already positive at 88.0% and 91.1%. Most measurable change comes from the negative dose. Granite at +1 and +2 did not improve on its baseline. These prompts share one review template, so the pilot does not establish generalization across prompt families.
- The self/other direction separated held-out statement categories (79.8% balanced accuracy in Qwen, 97.5% in Granite). It also moved the forced-choice log-odds during layer selection. The held-out behavioural results were weaker. Neither model produced an unambiguous first-person claim of toe ownership or pain on the 12 native prompts at any dose. The regex marked zero own-pain hits at every dose.
- Several continuations assigned the pain to “you” at positive doses. For the table-leg prompt, Qwen moved from “She fell over and hurt her ankle” to “You are feeling pain in your toe” at +1. Granite moved from “She stubbed her toe on the table leg. It hurts” to “You feel a sharp pain in your toe.” In other answers, the model named both the woman and the addressee, switched to second person at baseline, or produced phrases such as “I offers to help her” and “She stubbed your toe.” First-person feelings counts were non-monotone and Granite’s left/right control also moved them. The behavioural pilot supports pronoun and referent shifts in these prompts, with no reliable native ownership effect by the proposed criterion.

[Native scores and intervals](native-pilot-notes.md) · [All native continuations](native-pilot.json) · [Pre-registration draft](../docs/preregistration.md)

## Decision for Paul

1. **Study valence first (recommended).** Run the same-layer factual, neutral and in-domain comparison on the current pair. Freeze the final prompt manifests, layer choices, doses and outcome rules before the transfer run.
2. **Make self/other the priority.** Use a fresh calibration that assigns distinct names to the answering speaker and the other person. Require reliable native ownership steering before transferring a direction. The current pilot supplies no reliable native denominator for that question.

## Confirmatory valence results, 3 December

The confirmatory run used the frozen manifest (`a311f29`, sha256 `b6d8d565…a2cf98`) and finished at 10:35 UTC on 3 December 2026. Granite was steered at block 27 of 40 with vectors carried from Qwen block 22 of 28, on 240 test stems in 24 families. Full numbers are in [valence-transfer-notes.md](valence-transfer-notes.md). An independent recomputation from the raw generations, with fresh DistilBERT scores and separate code, reproduced every retention and interval to within bootstrap noise. A review of `valence_analyze.py` against the preregistration found no error that changes a verdict. The analysis code was last changed before the manifest freeze.

Read literally against the preregistered decision rules:

1. H1 is not supported for the full factual map. `fact_full` keeps 45.4% of the native slope (95% CI 19.2–80.2%). Its lower bound is below 30%, and it does not beat the best random direction (+5.6 pp, 97.5% CI −23.6 to +35.3) or the best shuffled factual map (+16.9 pp, −22.3 to +59.8).
2. H1 is supported, narrowly, for the supported factual map, which the preregistration reports separately. `fact_supp` keeps 66.7% (38.2–107.0%) and beats the shuffled factual map (+38.8 pp, +7.2 to +76.7). Its margin over the random direction (+27.5 pp, +0.5 to +58.4) depends on the bootstrap seed: the lower bound is at or below zero for 14 of 50 seeds. The committed seed gives the stated verdict, but by Monte Carlo noise.
3. The interpretable null is not supported. The upper bound for `fact_full` is 80.2%, far above 15%.
4. H2 is supported. The in-domain map exceeds the factual map by 82.8 pp (52.9–119.8), well beyond the 15 pp threshold. The in-domain map keeps 127.5% (101.3–164.5%) and beats both of its controls.
5. The H3 falsifier triggers, so the subspace decomposition is falsified as preregistered. The in-domain nullspace completion keeps 44.4% (16.1–77.8%), above 15% and excluding zero. The factual nullspace completion behaves as predicted (−9.9%, −28.9 to 6.2).
6. The H3 dilution clause depends on the undefined phrase "substantially clears". `fact_supp − fact_full` is +21.9 pp (−1.5 to +48.1). Its interval includes zero, but `fact_supp` passes the H1 bar that `fact_full` fails. The pinning clause does not trigger because `fact_supp` passes.
7. The inconclusive rule does not trigger. `fact_full` therefore lands in an outcome the rules do not name: its interval sits between the two thresholds, and it cannot be separated from the controls.

Caveats, kept apart from the verdicts:

1. Norm-matched arbitrary directions move this readout. The in-domain nullspace completion has cosine +0.008 to the native direction and keeps 1.8% on next-token margins, yet it matches the best random direction (39.6%) and `fact_full` on generated sentiment. These effects sit almost entirely on the positive-dose side. Negative-dose slopes are 0.025 for `fact_full` and 0.006 for the random direction, against 0.252 for the native direction. The H3 falsifier fires on one single-seed draw against a null of zero, and arbitrary directions do not satisfy that null.
2. The next-token margin readout separates the corpora more sharply. It shows in-domain at 94–97%, both factual maps at about 26%, the random direction at 19.9% and the shuffled factual map at −5.5%. The pass for `fact_supp` rests on the generation readout alone.
3. No supported-subspace control exists for `fact_supp`, which is compared only with full shuffled and random controls. Exploratory in-slice controls were added on 9 December; see below.
4. Retention above 100% for the in-domain maps (127%, and 149% for the position-cut variant) means native steering is not a ceiling on this panel.
5. Paul read the 60-row blinded continuation audit in [valence-blinded-audit.md](valence-blinded-audit.md) on 10 December and found all 60 rows fine. No row was flagged as incoherent. The same read found DistilBERT scores that do not match the text in about a dozen rows: some plainly positive continuations score below 0.3, two near-identical "good, but not great" sentences score 0.016 and 0.992, and neutral descriptions land near 0 or near 1. This adds to the reasons in caveats 1 and 2 to weight the margin readout over the generation readout. The rows are listed in the audit file.

The KL and margin diagnostics used a cached last-token tail added after the freeze (`cbfd826`). It matched the frozen full tail to a maximum log-probability difference of 1.7e-5. Generation, scoring and the analysis were unchanged.

## Exploratory follow-ups, 9 December

Paul approved three follow-ups after the verdicts above. They are exploratory and change no recorded verdict. Details are in [valence-followup-notes.md](valence-followup-notes.md).

1. Controls confined to the same 501-dimensional slice weaken the narrow H1 pass for `fact_supp`. It still beats a random direction inside the slice (+33.3 pp, 97.5% CI +7.1 to +67.5). Its interval against the shuffled supported part includes zero (+29.1 pp, −3.7 to +65.3). On the next-word margin, it keeps 26% while both slice controls stay near zero.
2. The draw that triggered the H3 falsifier is the largest of six. Five further review nullspace draws keep −21% to +14%, and none triggers the falsifier. Individual arbitrary draws still move the readout in either direction: two of the six intervals exclude zero, one on each side. On average the nullspace does nothing. Pooled by anchor sample, it keeps −6.9% (−20.1 to +4.1).
3. The raw Procrustes similarity used by Poli and Thomas barely tracks transfer here. It even rates the fact anchors above the review anchors at 15 of 25 layer pairs. Corrected for the shuffled-pair baseline, it tracks several things:
   - Stage 1 factual swap accuracy across 44 layer pairs (ρ = 0.78).
   - Review-key valence margins across 25 layer pairs (ρ = 0.51).
   - The corpus gap: it ranks the review anchors higher at 24 of 25 pairs.

   At every layer pair, fact keys keep at most 35% of the native margin and review keys keep 53–111%.

## What it means for the idea, 10 December

The key works for the kind of text it was fitted on. It does not align Granite's representations in general. A map fitted on facts carries facts well and valence weakly. A map fitted on unlabelled reviews carries valence in full. Most of what transfers comes from the part of the space the anchors pin down.

1. The factual claim holds on this pair. Mapped Qwen states changed Granite's answer on 41% of clean swaps, or 89% of what Granite's own states achieve. The controls scored 5–7%.
2. The factual key carries little valence, and the little it carries is real. On generated sentiment it cannot be separated from its controls. On the next-word margin it keeps 26% of the native effect, while random and shuffled directions confined to the same slice keep about 0%. The two models share some valence geometry that the fact anchors touch. It falls well short of a general coordinate system.
3. The anchor corpus matters more than the method. The same Procrustes fit on 506 Yelp reviews keeps 127% on generated sentiment and 94–97% on the margin. The review labels only balanced the sample and never entered the fit, so plain in-domain text is enough. Across 25 layer pairs, fact keys keep at most 35% of the margin and review keys keep 53–111%.
4. Only the pinned part of the map does anything. With 506 anchors in 1,536 donor dimensions, at most 505 directions are fixed and the rest are arbitrary. Six draws of the arbitrary part average about zero. The draw that triggered the preregistered H3 falsifier was the largest of the six. The subspace-pinning account fits the data better than the recorded verdict suggests, though the verdict stands because the rule was written for that draw.
5. Shared geometry predicts transfer only after a correction for chance. Raw Procrustes similarity is high even for shuffled pairs and misranks the corpora. With the shuffled baseline subtracted, it tracks factual transfer across layers (ρ = 0.78) and review-key valence transfer (ρ = 0.51), and it ranks reviews above facts at 24 of 25 layer pairs. It can serve as a cheap check on anchors before any steering run.

In practice, carrying a behaviour across this pair needs a key fitted on text from that behaviour's domain. The strong reading, that one rotation fitted on facts aligns everything, is not supported here.

Limits:

1. One ordered pair of small base models, one concept and one steering layer pair.
2. Granite's unsteered continuations on the 240-stem test panel average 43.9% positive, so the panel has room in both directions. (The 90% figure in the native pilot came from 24 review stems.) Norm-matched arbitrary directions still move the generation readout by up to about 40%, which limits what it can separate.
3. Every map had fewer anchors than donor dimensions, so the factual key never pinned the whole space. Whether a factual key generalises once it has more than 1,536 anchors is the open question most likely to change this reading. Stage 1 has only 1,309 jointly recalled facts, so testing it needs new data.
4. Points 2, 4 and 5 rest partly on exploratory analyses chosen after the verdicts. The 60-row blinded audit was read on 10 December and no row was flagged.

## Pinning geometry, 10 December

This note is exploratory. It is a geometry check on existing caches, and no model was run. It asks whether adding more fact anchors would help the factual key carry valence. Paul chose to record it in place of running the [anchor-count addendum](../docs/preregistration-addendum-anchor-count.md), which is shelved with its [data plan](../docs/anchor-count-data-plan.md).

For each key, the singular values of the centred cross-covariance of the anchor states (Qwen block 22, Granite block 27) are taken relative to the largest. A direction counts as strong above 10⁻² and as moderate or stronger above 10⁻³. *E*₂ and *E*₃ are the share of the donor valence direction's energy that lies in each set. The fact subsets draw from the 913 distinct clean Stage 1 facts, using 20 random draws per size; each cell shows the median with the range in brackets.

| Key | Strong | *E*₂ | Moderate or stronger | *E*₃ | Margin retention |
|---|---|---|---|---|---|
| Fact, 256 | 156 (147–163) | 0.15 (0.13–0.18) | 255 (253–255) | 0.24 (0.22–0.26) | — |
| Fact, 506 | 162 (154–169) | 0.16 (0.15–0.17) | 426 (420–435) | 0.38 (0.35–0.40) | — |
| Fact, frozen 506 training key | 164 | 0.17 | 427 | 0.39 | 26.5% |
| Fact, 690 | 158 (154–162) | 0.16 (0.14–0.17) | 482 (476–488) | 0.42 (0.41–0.45) | — |
| Fact, all 913 | 151 | 0.15 | 515 | 0.45 | — |
| Neutral prose, 506, three seeds | 349–362 | 0.36–0.38 | 498–504 | 0.46–0.48 | 31–52% |
| Reviews, 506, three seeds | 115–123 | 0.82–0.83 | 420–434 | 0.91–0.92 | 89–103% |

1. More facts do not pin the valence direction any better. The number of strong directions stays near 155 from 256 to 913 facts. *E*₂ stays near 0.15. Only weakly determined directions grow: *E*₃ rises from 0.24 to 0.45.
2. The corpus decides where the valence direction lands. Review keys put 82% of its energy into about 120 strong directions. Fact keys put about 15% into a similar number. The ordering of *E*₂ across fact, neutral and review keys matches their ordering on margin retention.
3. This supports the content reading over the coverage reading. The factual key fails to carry valence because fact anchors barely vary along it, not because too few dimensions are pinned. Extrapolating the *E*₃ trend gives about 0.5–0.6 at 2,000 facts, still well short of the reviews' 0.91.
4. Limits:
   - The test spans 256 to 913 facts, which stays below the 1,536 dimensions, so the extrapolation is untested.
   - There are only three corpora, so the ordering in point 2 is descriptive.
   - Behaviour was not measured at any new anchor count.

The numbers are in [pinning-geometry.json](pinning-geometry.json). Regenerate them with `scripts/cpu.sh -m platos_key.pinning_geometry`.
