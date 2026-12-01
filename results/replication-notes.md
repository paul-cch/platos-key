# Factual state transfer

Qwen2.5-1.5B base → Granite-3.1-2B base on the hp-workstation CPU.
The table gives the hit rate and a 95% bootstrap interval over relation/answer clusters.

| Test panel | Layer pair | Factual rotation | Self-swap | Random | Shuffled |
| --- | --- | --- | --- | --- | --- |
| Filtered | 12 → 14 | 41.1% (92/224, 27.0%–50.4%) | 46.0% (103/224, 35.8%–53.3%) | 6.7% (15/224, 0.6%–13.3%) | 4.9% (11/224, 0.5%–9.8%) |
| Unfiltered | 15 → 10 | 32.4% (105/324, 19.9%–43.9%) | 43.5% (141/324, 34.9%–50.4%) | 3.4% (11/324, 0.3%–6.9%) | 5.2% (17/324, 0.3%–12.3%) |
| Unfiltered on the common clean panel | 15 → 10 | 39.7% (89/224, 25.4%–52.6%) | 51.3% (115/224, 42.1%–58.0%) | 4.9% (11/224, 0.5%–9.1%) | 8.0% (18/224, 0.6%–16.5%) |

Both models recalled 1309 of 8,800 candidate facts. The filters flagged 8 first-token positions and 384 answers inside their subject, with 0 in both sets. 917 facts remained.

The filtered run kept 89.3% of its self-swap accuracy and the unfiltered run kept 74.5%. The filtered procedure scores +1.3 percentage points higher on identical clean swaps (paired 95% CI -7.7 to +12.3). This comparison includes any effect of reselecting layers.

| Filter branch | Train facts | Validation accuracy | Donor-answer clusters in test |
| --- | --- | --- | --- |
| Filtered | 506 | 43.8% | 91 |
| Unfiltered | 718 | 33.3% | 119 |

The three language relations defined in P0rt’s comparison account for 106/224 clean swaps and 50/92 mapped hits here.

Stanford reported 34–46% factual transfer, 41% median, and 55% median self-swap. Its strongest control per pair ranged from 0.6% to 2.2% across 11 controls. P0rt reported 31.1–38.4% transfer, 34.5–45.6% self-swap and 5.8–8.6% for its best control. Its controls include a mean key. The blog did not test this pairing, and the studies differ in checkpoints, prompts, relation mix and layer search. Raw accuracy also depends on how easy it is for the recipient to use its own donor state. [Source details](../docs/sources.md)

The test intervals condition on this model pair, subject split, and chosen maps. The bootstrap groups repeated donor answers within relations and does not model every reused recipient context.
