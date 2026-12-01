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
