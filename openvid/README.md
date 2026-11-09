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

## Limitations

These queries derive from captions, and the Vietnamese ones are machine translations.
`stage3_vlm_queries.py` builds queries that a vision model writes from video frames.
