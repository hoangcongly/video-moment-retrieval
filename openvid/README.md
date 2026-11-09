# Vietnamese and English video retrieval on OpenVid-1M

A query encoder trained on [OpenVid-1M](https://huggingface.co/datasets/lance-format/openvid-lance)
(CC-BY-4.0, research and non-commercial use). No published text encoder shares the dataset's
1024-d vector space, so a frozen multilingual BGE-M3 feeds a small head trained with InfoNCE.
Training runs on molab; only 3.6 GB of text and vector columns are copied from the 7.5 TB source.

Numbers below search all 937,954 clips that have a vector. Three source rows have none and are
dropped. Train, validation and test are split by source video.

## English queries

20,000 first-sentence queries from test rows not used in earlier rounds.

| Model | Recall@1 | Recall@10 | 95% CI (R@10) | Median rank |
|---|---:|---:|---|---:|
| Ridge regression | 0.4% | 2.9% | 2.7 to 3.2 | 2,604 |
| Linear head, InfoNCE | 5.1% | 17.3% | 16.8 to 17.8 | 170 |
| **MLP head, InfoNCE** | **6.5%** | **23.7%** | **23.1 to 24.3** | **80** |

Most of the gain comes from the loss, not the architecture. Removing the 15.9% of queries with a
near-duplicate train clip (cosine above 0.98) raises the MLP to 25.0%, so duplicates do not inflate
this result.

## Vietnamese queries

5,000 queries translated by VinAI's model, which was not used to create training data.

| Training | English R@10 | Vietnamese R@10 | Ratio | Median rank (vi) |
|---|---:|---:|---:|---:|
| English only | 23.8% | 8.2% | 0.35 | 1,095 |
| English and Vietnamese | 23.3% | 16.8% | 0.72 | 163 |
| Half Vietnamese with consistency loss | 22.9% | 17.6% | **0.77** | 134 |

The 0.9 ratio set as the goal before training was **not reached**. The last row was chosen from
four configurations on validation data and tested on 5,000 unused rows; against a uniform-view
model on the same rows its gain is within the confidence interval (17.6% against 17.1%).

Queries from the training translator score 21.1%, higher than the 17.6% from the held-out one, so
measuring with a single translator would overstate the result.

## Queries written from video frames

Caption-derived queries favor caption search, so `stage3_vlm_queries.py` has a vision model
(Qwen2.5-VL-7B) watch four frames of each held-out clip and write one English and one Vietnamese
query. 3,000 unused test clips gave 2,622 usable queries; 378 replies were invalid. The gallery is
all 937,954 clips and the target is the exact clip. The fusion constant was fixed before this run.

| Method | English R@1 | English R@10 | Vietnamese R@1 | Vietnamese R@10 | Median rank (en / vi) |
|---|---:|---:|---:|---:|---:|
| Video search, bilingual head | 8.9% | 27.8% | 5.3% | 19.0% | 56 / 177 |
| Caption text search | 12.7% | 29.4% | 6.3% | 15.1% | 87 / 589 |
| **Reciprocal rank fusion of both** | **14.9%** | **37.1%** | **8.1%** | **23.3%** | **31 / 124** |

Fusion beats each branch alone, with 95% intervals that do not overlap the better branch in either
language. Vietnamese reaches only 0.63 of English at R@10, below the 0.9 goal. The Vietnamese text
also has quality problems: 2 of 30 reviewed samples contain Chinese words, so `stage3b_agent.py`
drops such queries and reports how many.

## Translation, reranking and frame verification

`stage3b_agent.py` adds query translation, a cross-encoder over captions, and a yes/no frame check
by the vision model for uncertain queries. Settings are chosen on the rows above, then frozen and
applied once to 2,000 new test clips.

## Limitations

Stage 3a and 3b queries are written by a vision model, not by people.
