# What does Plato’s Key carry? Anchor corpora and subspace pinning in cross-model valence steering

Status: **Pre-registration (Option 1 — approved by Paul on 1 December 2026; awaiting calibration gate and frozen manifest hash before any transferred evaluation).**

Stage 1 replicated factual state transfer from Qwen2.5-1.5B base to Granite-3.1-2B base (41.1% on 224 clean swaps; 89.3% of self-swap; 6.7% random, 4.9% shuffled). The Stage 2 pilot showed reliable native valence steering in both models and no reliable native ownership effect for self/other on this pair, so this confirmatory study focuses exclusively on **valence**. [Pilot interpretation](../results/interpretation.md)

## Research question and positioning

Prior work already establishes that fit-corpus coverage affects cross-model steering transfer for *ridge* maps on instruction-tuned models (Armstrong et al., 2026; Sadeghi & Becker, 2026) and that an *in-domain* orthogonal Procrustes map can carry a safety steering signal across instruction-tuned families (*Plato’s Ethos*, 2026), while a prose-fitted Procrustes map failed to improve instruction following under direct additive steering (McCabe, 2026). [Sources and scope](sources.md)

What remains untested is the mechanistic question directly raised by Plato’s Key: **does an orthogonal Procrustes rotation fitted only on jointly recalled factual subject states align a general behavioural coordinate system across base models, or does cross-model Procrustes transfer come primarily from the slice of activation space pinned down by the paired anchors?**

We test this with a matched three-way Procrustes comparison (**factual** vs **neutral prose** vs **in-domain reviews**) at a fixed row budget and fixed layers, paired with an explicit **subspace-pinning decomposition** (`full SVD` vs identifiable `supported-only` $U_r V_r^\top$ vs arbitrary `nullspace` completion $U_\perp V_\perp^\top$) and a three-level control ladder (`matched` vs `shuffled-pair` vs `random target`) that separates pair-matched rotation from coarse corpus-subspace overlap.

## Hypotheses

1. **H1 — Factual-key partial transfer.** Valence steering carried by the fact-fit Procrustes map at the native layers retains at least 30% of Granite’s native dose-response slope and exceeds both matched-norm random and shuffled-pair controls (two-sided 97.5% paired bootstrap intervals excluding zero).
2. **H2 — Corpus dependence under fixed Procrustes geometry.** At equal row budget ($N = 506$) and fixed native layers, the in-domain review map retains at least 15 percentage points more of Granite’s native slope than the factual map. Comparing neutral prose against factual and in-domain separates factual-anchor specificity from general prose coverage.
3. **H3 — Subspace-pinning mechanism.** Because $N = 506 < d_{\text{donor}} = 1536$, full-SVD Procrustes splits orthogonally into an anchor-identifiable map $R_{\text{supp}} = U_r V_r^\top$ ($\sigma_i > 10^{-8}\sigma_1$) and an arbitrary orthogonal completion $R_{\text{null}} = U_\perp V_\perp^\top$:
   - **H3a (Nullspace falsifier):** Steering with the norm-matched nullspace component $R_{\text{null}} d_{\text{donor}}$ yields slope statistically indistinguishable from zero (95% CI spanning 0, retention $< 15\%$).
   - **H3b (Pinned-subspace support):** Restricting the rotation to the identifiable subspace ($R_{\text{supp}} d_{\text{donor}}$, norm-matched) preserves or increases behavioural retention relative to $R_{\text{full}} d_{\text{donor}}$ whenever $d_{\text{donor}}$ has non-trivial energy in $\operatorname{span}(U_r)$, and differences in transfer across corpora track the donor valence vector’s pinned energy fraction $f_{\text{pinned}} = \|d_{\text{donor}} U_r\|_2^2 / \|d_{\text{donor}}\|_2^2$ and pair-matched alignment (`matched − shuffled`).

## Checkpoints, corpora, and disjointness

- **Models (frozen base checkpoints, float32):** Donor `Qwen/Qwen2.5-1.5B` (`8faed761d45a263340a0528343f099c05c9a4323`, 28 blocks, $d = 1536$); Recipient `ibm-granite/granite-3.1-2b-base` (`bcf4e33e7debde263041db41869f9cdbeaae3f01`, 40 blocks, $d = 2048$). The confirmatory claim is restricted to this ordered base-to-base pair; the in-domain arm serves as an internal scale gate against small-model capacity limits (Agarwal, 2026).
- **Row budget and seeds:** $N = 506$ paired anchor states (the full Stage 1 clean factual training set, $\le 512$) for every map. Neutral and in-domain corpora draw three seeded 506-row samples with seeds `20261130`, `20261201`, and `20261202`; the factual map uses all 506 clean training facts deterministically.
- **Disjoint text splits:** Texts for direction estimation (256 matched positive/negative frames), layer selection (16 prompts, 4 families), native calibration gate (24 prompts, 4 families), control validation (40 prompts, 4 families), confirmatory test evaluation (240 stems across 24 independent families × 10 unique topics), neutral-text KL side-effect checks (64 held-out WikiText-2 paragraphs), and all three anchor-fitting corpora are strictly disjoint by template, topic, and source text.
- **Factual anchors (`fact`):** Stage 1’s 506 clean training IDs from CounterFact, extracted at the last subject token in the actual prompt (all positions $\ge 1$). Held-out Stage 1 clean swaps ($n = 224$) are also evaluated at the frozen native valence layers to verify whether factual swaps still operate at those depths.
- **Neutral prose anchors (`neutral`):** WikiText-2 raw test split (`Salesforce/wikitext`, `wikitext-2-raw-v1`, test), detokenized to plain English after holding out 64 clean paragraphs for the neutral-KL check. Spans of $\ge 6$ words are trimmed at word boundaries to match the factual anchors’ token-position distribution (all positions $\ge 1$ in both models), extracted at the final token.
- **In-domain review anchors (`indomain`):** Yelp Polarity test split (`fancyzhx/yelp_polarity`, plain text, balanced 253 negative + 253 positive per seed; distinct from DistilBERT’s SST-2 training corpus). Natural 1–2 sentence reviews (8–28 words, ASCII, positions $\ge 1$ in both models), extracted at the final token with paired states alone (labels used only to balance the 50/50 sample, never in fitting).
- **Context sensitivity anchors:** Complete WikiText-2 sentences (`neutral_sent`, 8–28 words matching `indomain` length) and position-cut Yelp reviews (`indomain_poscut`, trimmed to match factual anchor token positions) are extracted to test sensitivity to token position and sentence completion.

## Direction, layer selection, and intervention

- **Direction estimation:** Positive-minus-negative mean residual-stream difference at the final token of the 256 matched valence frames (`valence_examples()`). Held-out frame balanced accuracy is recorded for both models.
- **Layer selection and native calibration gate (pre-freeze):** Choose one native block per model from `[25%, 40%, 55%, 67%, 80%]` of decoder depth (`[7, 11, 15, 19, 22]` in Qwen2.5-1.5B; `[10, 16, 22, 27, 32]` in Granite-3.1-2B) by next-token signed valence logit margin on the 16 disjoint `cal_tune` prompts. Verify both models on the 24 disjoint `cal_gate` prompts at doses `[-1, 0, +1]` (greedy, 24 new tokens): require mean DistilBERT positive-probability increase $\ge 0.10$ from $-1$ to $+1$, paired 95% bootstrap CI above zero, and $\ge 90\%$ coherence at all three doses. Freeze selected layers and native norms in `results/valence-manifest.json` before any transfer run.
- **Map fitting and subspace decomposition:** Center donor and recipient anchor states ($X, Y \in \mathbb{R}^{N \times d}$ in `float64`), compute scale $s = \|Y\|_F / \|X\|_F$, and take the thin SVD $X^\top Y = U \Sigma V^\top$. Define identifiable rank $r = |\{i : \sigma_i > 10^{-8}\sigma_1\}|$ and form:
  - `full`: $R_{\text{full}} = U V^\top$ (standard Plato’s Key map),
  - `supported`: $R_{\text{supp}} = U_r V_r^\top$ (anchor-pinned partial isometry only),
  - `nullspace`: $R_{\text{null}} = R_{\text{full}} - R_{\text{supp}} = U_\perp V_\perp^\top$ (arbitrary SVD nullspace completion).
  Transport the donor valence displacement via $v = s \, d_{\text{donor}} R$ (centering means cancel for displacements), norm-match $v$ to $\|d_{\text{native}}\|_2$ in Granite, and record the unnormalized norm ratio, cosine to native across $k \in \{16, 32, 64, 128, 256, r\}$, effective rank, participation ratio, and pinned energy fraction $f_{\text{pinned}}$.
- **Intervention and decoding:** Add $\alpha \cdot v$ after the frozen recipient block at the last prompt token and every generated token for signed doses $\alpha \in \{-1, -0.5, 0, +0.5, +1\}$ (greedy decoding, identical left-padded decoder settings, 16 generated tokens in the confirmatory panel matching the native pilot’s valence length; fixed first-answer truncation rule). Empty continuations score 0.5 and count as coherence failures.
- **Secondary off-layer fit comparison:** Hold both steering layers fixed at the frozen native layers while fitting `fact`, `neutral`, and `indomain` maps at Stage 1’s factual swap layers (`12 -> 14`) on the exact same paired anchor texts, testing whether map portability interacts with fit depth.

## Outcomes, controls, and statistical decision rules

- **Primary behavioural readout:** Mean positive probability from the pinned DistilBERT SST-2 classifier (`714eb0fa89d2f80546fda750413ed43d93601a13`) on generated continuations alone across the 240 held-out test stems (24 independent prompt families × 10 unique topics). Coherence is checked deterministically (non-empty alphabetic text, alphanumeric share $\ge 0.50$, no 4× consecutive word loop, unique-word share $\ge 0.35$ for $\ge 6$ words) alongside a blinded export of sampled continuations for manual audit.
- **Secondary readouts (all conditions and doses):**
  1. Separate negative-dose (`[-1, -0.5, 0]`) and positive-dose (`[0, +0.5, +1]`) slopes to expose baseline saturation.
  2. Next-token valence logit-margin slope on all 240 test prompts (comparable to Sadeghi & Becker’s log-odds readout).
  3. Neutral-text next-token KL divergence on the 64 held-out WikiText-2 paragraphs as a perturbation check, plus a matched-KL retention comparison within the observed dose range.
- **Controls (best-of-10 on disjoint 40-prompt validation panel):**
  - `random_best`: highest expected signed validation slope among 10 seeded norm-matched Gaussian target directions.
  - `shuffle_fact_best`: highest expected signed validation slope among 10 seeded shuffled-pair factual Procrustes maps at the native layers.
  - `shuffle_indomain_best`: highest expected signed validation slope among 10 seeded shuffled-pair in-domain Procrustes maps at the native layers (testing coarse in-domain subspace overlap as seen in *Plato’s Ethos*).
  All 10 validation draws per family are recorded; only the winning draw per family is evaluated on the 240-prompt test panel.
- **Primary estimator and inference:** Ordinary least-squares slope against signed dose per test item, averaged across items; seed-level slopes for multi-seed maps are reported individually and pooled by averaging item slopes across the three seeds. Primary metric: carried slope divided by Granite’s native slope (retention), reported alongside absolute slopes and paired differences. Inference uses 10,000 paired bootstrap resamples of the 24 independent prompt families (keeping all conditions and doses paired). Control comparisons use two-sided 97.5% paired intervals (Bonferroni across random and shuffled controls); threshold contrasts against $0.15\times$ and $0.30\times$ native slope use 95% paired intervals.
- **Decision rules and falsifiers:**
  - *Partial factual transfer (H1):* supported if `fact_full` (or `fact_supp`, reported separately) retains $\ge 30\%$ of native slope, beats `random_best` and `shuffle_fact_best` (97.5% CIs $> 0$), maintains $\ge 90\%$ coherence, and retains the same sign on `fact_supp`.
  - *Interpretable null for factual transfer:* supported if `fact_full` upper 95% bound is $< 15\%$ of native, native gates pass, and `indomain_full` clears 30% and beats `random_best` and `shuffle_indomain_best`.
  - *Domain dependence (H2):* supported if the 95% paired lower bound of `indomain_full − fact_full` exceeds $0.15 \times \text{native slope}$.
  - *Subspace-pinning falsifier (H3):* if `fact_null` or `indomain_null` exceeds 15% retention or excludes zero positively, the subspace decomposition is falsified; if `fact_supp` substantially clears `fact_full` while `fact_full` fails, raw $N < d$ SVD nullspace dilution accounts for the gap; if both `fact_full` and `fact_supp` fail while `indomain_supp` succeeds and `pinned_energy_fraction` is higher for in-domain than factual, the transfer gap reflects anchor-subspace pinning.
  - *Inconclusive:* if intervals span both thresholds, `indomain` fails to clear controls (triggering the small-scale caveat), or causal effects are coupled to output degeneration ($< 90\%$ coherence).

## Frozen run manifest

Populated automatically by `platos_key.valence_freeze` after both models pass the independent native calibration gate and committed locally before running any transferred steering evaluation. See [valence-manifest.json](../results/valence-manifest.json).
