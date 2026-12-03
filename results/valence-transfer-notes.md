# Confirmatory valence transfer results

Qwen2.5-1.5B (block 22/28) → Granite-3.1-2B (block 27/40), 240 held-out stems across 24 independent prompt families, 10,000 family-cluster paired bootstrap resamples. Baseline unsteered DistilBERT P(+) = 43.9% (coherence 100.0%).

## Main comparison (primary + controls)

| Condition | Slope | Retention (95% CI) | Neg / Pos slope | Logit-margin ret. | Min coh. | Pinned E | Cos(native) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Native recipient | +0.1752 | 100.0% [100.0%, 100.0%] | +0.252 / +0.129 | 100.0% | 100.0% | — | — |
| In-domain (full, 3-seed) | +0.2234 | 127.5% [101.3%, 164.5%] | +0.224 / +0.242 | 93.6% | 100.0% | 92.7% | +0.738 |
| In-domain (supported, 3-seed) | +0.2215 | 126.4% [101.9%, 158.4%] | +0.234 / +0.227 | 97.0% | 99.6% | 92.7% | +0.764 |
| In-domain (nullspace, s0) | +0.0778 | 44.4% [16.1%, 77.8%] | +0.061 / +0.083 | 1.8% | 100.0% | 92.7% | +0.008 |
| Neutral prose (full, 3-seed) | +0.0858 | 48.9% [23.4%, 81.0%] | +0.043 / +0.126 | 38.3% | 100.0% | 48.2% | +0.197 |
| Neutral prose (supported, 3-seed) | +0.1359 | 77.6% [49.3%, 113.7%] | +0.086 / +0.180 | 54.3% | 100.0% | 48.2% | +0.263 |
| Factual / Plato's Key (full) | +0.0796 | 45.4% [19.2%, 80.2%] | +0.025 / +0.136 | 26.5% | 100.0% | 44.5% | +0.084 |
| Factual / Plato's Key (supported) | +0.1169 | 66.7% [38.2%, 107.0%] | +0.074 / +0.160 | 26.4% | 100.0% | 44.5% | +0.112 |
| Factual (nullspace) | -0.0174 | -9.9% [-28.9%, 6.2%] | -0.058 / +0.022 | 11.7% | 100.0% | 44.5% | +0.013 |
| Shuffled in-domain (best of 10) | +0.1323 | 75.5% [42.0%, 120.2%] | +0.093 / +0.164 | 21.4% | 100.0% | — | — |
| Shuffled factual (best of 10) | +0.0502 | 28.7% [3.3%, 57.6%] | +0.043 / +0.059 | -5.5% | 100.0% | — | — |
| Random target (best of 10) | +0.0694 | 39.6% [9.5%, 78.1%] | +0.006 / +0.126 | 19.9% | 100.0% | — | — |

## Secondary arms (off-layer swap depth 12→14 & context sensitivity)

| Condition | Slope | Retention (95% CI) | Logit-margin ret. | Min coh. | Pinned E | Cos(native) |
| --- | --- | --- | --- | --- | --- | --- |
| Factual fit at swap layers 12→14 (full) | -0.0174 | -10.0% [-43.8%, 19.9%] | 0.4% | 100.0% | 41.7% | +0.039 |
| Factual fit at swap layers 12→14 (supp) | -0.0586 | -33.4% [-70.8%, -4.4%] | 3.6% | 100.0% | 41.7% | +0.051 |
| Neutral fit at swap layers 12→14 (full, s0) | +0.1588 | 90.7% [54.1%, 144.7%] | 28.3% | 99.6% | 43.8% | +0.147 |
| In-domain fit at swap layers 12→14 (full, s0) | +0.0298 | 17.0% [-14.9%, 52.6%] | 45.7% | 100.0% | 53.3% | +0.214 |
| Neutral full sentences (full, s0) | +0.0519 | 29.6% [-2.6%, 63.7%] | 39.8% | 100.0% | 67.0% | +0.370 |
| In-domain position-cut (full, s0) | +0.2614 | 149.2% [116.1%, 196.7%] | 93.4% | 100.0% | 80.7% | +0.603 |

## Key paired contrasts

| Contrast | Retention diff | CI (level) |
| --- | --- | --- |
| `fact_full_minus_random_975` | +5.6 pp | [-23.6, +35.3] (97.5%) |
| `fact_full_minus_shuffle_fact_best_975` | +16.9 pp | [-22.3, +59.8] (97.5%) |
| `fact_supp_minus_random_975` | +27.5 pp | [+0.5, +58.4] (97.5%) |
| `fact_supp_minus_shuffle_fact_best_975` | +38.8 pp | [+7.2, +76.7] (97.5%) |
| `neutral_full_minus_random_975` | +8.8 pp | [-24.4, +41.1] (97.5%) |
| `neutral_full_minus_shuffle_fact_best_975` | +20.1 pp | [-15.2, +54.6] (97.5%) |
| `neutral_supp_minus_random_975` | +38.0 pp | [+8.7, +73.5] (97.5%) |
| `neutral_supp_minus_shuffle_fact_best_975` | +49.3 pp | [+8.9, +92.8] (97.5%) |
| `indomain_full_minus_random_975` | +88.4 pp | [+50.9, +136.3] (97.5%) |
| `indomain_full_minus_shuffle_indomain_best_975` | +52.3 pp | [+15.1, +89.9] (97.5%) |
| `indomain_supp_minus_random_975` | +87.0 pp | [+49.4, +131.5] (97.5%) |
| `indomain_supp_minus_shuffle_indomain_best_975` | +50.9 pp | [+10.9, +88.7] (97.5%) |
| `indomain_full_minus_fact_full` | +82.8 pp | [+52.9, +119.8] (95.0%) |
| `indomain_supp_minus_fact_supp` | +59.6 pp | [+28.4, +87.5] (95.0%) |
| `indomain_full_minus_neutral_full` | +79.5 pp | [+52.3, +113.9] (95.0%) |
| `neutral_full_minus_fact_full` | +3.3 pp | [-22.9, +24.6] (95.0%) |
| `fact_supp_minus_fact_full` | +21.9 pp | [-1.5, +48.1] (95.0%) |
| `neutral_supp_minus_neutral_full` | +29.2 pp | [+11.7, +52.4] (95.0%) |
| `indomain_supp_minus_indomain_full` | -1.3 pp | [-10.3, +6.3] (95.0%) |
| `shuffle_indomain_minus_random` | +36.1 pp | [+7.7, +66.2] (95.0%) |
| `shuffle_fact_minus_random` | -11.3 pp | [-47.3, +22.4] (95.0%) |

## Factual swap check at frozen native valence layers

On the 224 clean Stage 1 test swaps at layers [22, 27]: factual rotation = **22.3%** (self-swap 29.0%, random 0.9%, shuffled 0.9%).
