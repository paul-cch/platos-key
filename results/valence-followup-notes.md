# Exploratory follow-ups to the valence run

Paul approved these three follow-ups on 9 December 2026, after the confirmatory verdicts were recorded. None of them is preregistered, and none changes a recorded verdict. Where they apply, they reuse the frozen manifest, the 240-prompt test panel, the doses, the DistilBERT classifier and the 24-family bootstrap (10,000 resamples, seed 20261201). Follow-up 1 also reuses the best-of-10 control rule on the 40-prompt validation panel. Follow-up 3 generates no text: it uses next-word margins and the Stage 1 swap grid. The code is in `src/platos_key/valence_followup.py`, the numbers are in [valence-followup.json](valence-followup.json), and `scripts/run-followup.sh` reruns everything. Rebuilding the frozen `fact_supp`, the review nullspace vector and all ten shuffled fact controls reproduced them exactly. The six frozen conditions the analysis reloads matched `valence-transfer.json`.

## 1. Matched controls for the supported fact key

The supported fact key `fact_supp` lands in a 501-dimensional slice of Granite's space. The confirmatory run compared it only with full-space controls. Two controls now stay inside the same slice. Each is the best of ten draws on validation.

- **Random inside the slice:** a Gaussian direction projected onto the slice, matched in norm. This has the same distribution as a random Qwen direction sent through the supported fact map. Draw 06 won.
- **Shuffled supported part:** the supported part of each of the ten frozen shuffled-pair fact maps. Draw 06 won.

| Condition | Retention, generated text (95% CI) | Retention, next-word margin (95% CI) |
| --- | --- | --- |
| Supported fact key | 66.7% (38.2 to 107.0) | 26.4% (23.5 to 29.3) |
| Random inside the slice | 34.1% (4.8 to 67.8) | 2.8% (−0.1 to 5.7) |
| Shuffled supported part | 38.0% (3.5 to 80.7) | −1.4% (−3.5 to 0.7) |

| Paired contrast (97.5% CI) | Retention difference |
| --- | --- |
| Supported fact key − random inside the slice | +33.3 pp (+7.1 to +67.5) |
| Supported fact key − shuffled supported part | +29.1 pp (−3.7 to +65.3) |
| Full fact key − random inside the slice | +11.4 pp (−22.8 to +53.8) |

On generated text, the supported fact key beats the random control in its slice, but its interval against the shuffled supported part includes zero. If the confirmatory H1 rule had used these slice-matched controls, `fact_supp` would not pass. On the next-word margin, both slice controls are near zero, and the supported fact key stays at 26%, clearly separate from them. Both controls also reach about a third of native on generated text. The random slice control gets there almost entirely through the positive dose, which matches the confirmatory caveat that norm-matched pushes raise this readout whatever their direction. The shuffled one moves about equally in both directions.

## 2. More review nullspace draws

The H3 falsifier fired on the single nullspace draw for the first Yelp sample (44.4%). There are now five more draws: the SVD nullspace parts of the other two samples, and three completions of the first sample's map. Each completion is drawn at random from the full set of rotations that fit the anchors equally well. That set is any orthonormal frame orthogonal to the pinned recipient slice.

| Draw | Retention, generated text (95% CI) | Falsifier as written | Next-word margin |
| --- | --- | --- | --- |
| Sample 1, SVD (confirmatory) | 44.4% (16.1 to 77.8) | triggers | 1.8% |
| Sample 2, SVD | −10.9% (−36.2 to 6.4) | no | −6.0% |
| Sample 3, SVD | −21.3% (−49.3 to 4.3) | no | 2.2% |
| Sample 1, random completion 1 | 14.4% (−2.2 to 34.1) | no | −3.5% |
| Sample 1, random completion 2 | −19.9% (−47.2 to −1.3) | no | −9.5% |
| Sample 1, random completion 3 | 6.7% (−24.3 to 34.0) | no | −4.6% |

The confirmatory draw is the largest of the six, and it is the only one that triggers the falsifier as written. Individual arbitrary completions still move the readout by real amounts in either direction. Two of the six intervals exclude zero: the confirmatory draw above it, and completion 2 below it. The falsifier fires only on a positive result. Averaged, the arbitrary part does nothing. Pooled by sample (sample 1 averages its four draws), it keeps −6.9% (−20.1 to +4.1). The three SVD draws alone keep +4.1% (−7.5 to +15.4), an interval that just reaches 15%. So the recorded falsification reflects one arbitrary draw that happened to point the useful way, not a nullspace that systematically carries valence. That also fits confirmatory caveat 1: a single arbitrary direction does not satisfy a null of exactly zero. The preregistered verdict stands as recorded, because it was fixed on the single draw. Pooling draws tests the average completion, which is a different question from the per-component rule in H3a.

## 3. Geometric similarity against transfer

Poli and Thomas measure cross-model similarity with the nuclear-norm orthogonal Procrustes score, ‖XᵀY‖\* / (‖X‖_F‖Y‖_F) on centred states. It equals 1 when one model's states are an exact scaled rotation of the other's. Here it is computed on the 506 anchor pairs, along with two corrections:

- **Excess similarity:** the score minus the mean of three shuffled-pair scores. With 506 rows in 1,536 and 2,048 dimensions, a fully shuffled pairing still scores 0.53–0.79 on the Stage 1 grid and 0.46–0.68 on the valence grid.
- **Held-out R²:** a five-fold cross-validated fit of the centred, scaled rotation.

The p-values come from 5,000 permutations that shuffle the similarity only among layer pairs sharing a recipient layer. Pairs that share a recipient layer share its states and, for valence, its native denominator. In the pooled valence column the blocks are recipient layer × corpus. Those p-values therefore test ranking within each corpus only, not the gap between facts and reviews.

**Facts, Stage 1 swap accuracy across 44 validation layer pairs:**

| Similarity measure | Spearman ρ | Within-block permutation p |
| --- | --- | --- |
| Raw Procrustes similarity | 0.37 | 0.054 |
| Excess over shuffled pairs | 0.78 | 0.0002 |
| Held-out R² | 0.77 | 0.0002 |

The raw score barely tracks factual transfer. Its highest values fall at shallow pairs where swaps mostly fail. The top score is 0.91 at Qwen 4 → Granite 6, with 9% accuracy, and the score is 0.89–0.90 at Qwen 1 or 4 → Granite 2, with 1–2%. The null-corrected and held-out scores track factual transfer well.

**Valence, next-word margin retention across 25 candidate layer pairs (Qwen 7, 11, 15, 19, 22 × Granite 10, 16, 22, 27, 32):**

| Similarity measure | Fact key ρ (p) | Review key ρ (p) | Both (p) |
| --- | --- | --- | --- |
| Raw Procrustes similarity | 0.10 (0.59) | 0.26 (0.30) | 0.06 (0.63) |
| Excess over shuffled pairs | 0.41 (0.21) | 0.51 (0.005) | 0.66 (0.006) |
| Held-out R² | 0.44 (0.15) | 0.56 (0.003) | 0.50 (0.003) |
| Cosine of carried to native direction | 0.54 (0.012) | 0.80 (0.001) | 0.92 (0.0004) |

The corpus matters far more than the layer pair. Fact keys keep −2.5% to 34.8% of the native margin, with a mean of 13.5%. Review keys keep 52.7% to 111.2%, with a mean of 86.8%. The raw Procrustes score cannot see this: the fact anchors score higher than the review anchors at 15 of 25 layer pairs, yet the review key carries more at every one. The corrected scores can. Excess similarity and held-out R² both rank the review anchors above the fact anchors at 24 of 25 layer pairs. Within a corpus, they rank the review layer pairs moderately well. For facts, none of the anchor-similarity scores ranks them reliably. The carried direction's cosine with Granite's own direction predicts best, but that measures the transported vector itself, not the geometry of the anchors.

Read together, the results agree. At this sample size, the raw nuclear-norm score mostly measures how easily 506 points line up in a high-dimensional space. Corrected for that overfit, anchor similarity tracks both factual transfer across layers and the gap between fact and review keys. Within the fact keys, though, it does not predict how much of the mood direction survives.

## Limits

- **Exploratory status:** all three analyses were chosen after the confirmatory verdicts. They are not tests of the preregistered hypotheses.
- **Margin grid design:** it uses doses ±1 and one review sample. Off the native pair, the transfer readout is the next-word margin only, with no generation.
- **Interval coverage:** the intervals resample prompt families only. They treat each control draw, nullspace draw and anchor sample as fixed.
- **Correlation independence:** layer pairs that share a donor layer also share states. The within-block permutation does not account for that, so the p-values describe ranks within recipient layers and should be read loosely.
