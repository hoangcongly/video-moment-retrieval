# Post-mortem: why the first-round KIS submission was almost entirely wrong

Written on 2026-08-27 for the team. This is the English summary of
[`postmortem-dot1.md`](postmortem-dot1.md), which keeps the full measurements and
reproduction commands. Scores use the 17 first-round KIS queries whose answers were
verified by eye.

## Summary

The first-round submission did not fail because of a weak model. It failed because
one translation step broke silently.

The LLM provider ran out of credit, so the Vietnamese-to-English step inside
`search()` failed. A `try/except` fell back to the untranslated Vietnamese text, and
CLIP, which is trained on English captions, produced degenerate vectors. The vector
branch then returned the same cluster of exam-preparation lectures for every query.
Nothing crashed, nothing was logged as an error, and every query still produced 100
valid-looking rows.

| State | Final score | Queries scoring | In top 50 |
|---|---:|---:|---:|
| Submitted in round 1 | **0.0392** | 2/17 | 2/17 |
| After fixing translation | 0.4894 | 11/17 | 10/17 |
| After also fixing query routing | **0.5388** | 15/17 | 14/17 |

The last two rows are re-scores of the same queries after the contest, not official
results.

## Failure chain

Each link handled its own error correctly. Together they destroyed the submission.

1. The API returned HTTP 400, `credit balance is too low`.
2. Translation failed inside `search()`.
3. The fallback set `query_en = query_vi`. It was written on purpose, so that one dead
   service could not take the whole query down.
4. CLIP received Vietnamese text and produced a degenerate embedding.
5. The vector branch collapsed onto a single visually uniform cluster.

The evidence was in the submitted file: 18 of 20 KIS queries had their rank-1 answer
in the same `L25` cluster, and unrelated queries such as "group exercise" and "grilling
shrimp" shared an identical rank-1 row.

## Ruling out the data

Three original keyframes were re-encoded and compared with the vectors stored in
Milvus: cosine **1.0000**, norm **1.0**. The index and the vector space were intact,
so the fault had to be at the text input. A direct comparison confirmed it: the
untranslated query returned a geography lecture, while the translated query returned
the correct scene with the `vector` and `asr` branches agreeing.

## What changed

**Translation no longer depends on a live API.** Operators can write `query_en`
directly into the query file. Twenty KIS queries then ran with zero LLM calls in 14
seconds. Token counts are checked in code, because CLIP truncates at 77 tokens without
warning.

**Query routing produced the largest gain without changing the model.** It took 11
measured experiments to establish three rules:

- *Never disturb the head of the ranking.* Under the contest scoring curve, rank 1 is
  worth 1.00, rank 5 is worth 0.64 and rank 62 is worth 0.04. The only design that
  never lost keeps the first N slots untouched and uses the tail for extra hypotheses.
- *Do not fuse anchors that describe different moments.* The right frame matches only
  one anchor strongly, so RRF rewards shots that vaguely match all of them. Recall@1
  fell from 6/17 to 1/17. Each source now keeps its own ranking and slots are interleaved.
- *Choosing the video and locating the frame are different problems.* A hypothesis
  anchor can find the right video while a literal anchor finds the right frame.

**Two techniques recovered queries that nothing else could.** OCR and ASR hits now
nominate their exact frame rather than only voting for a video. Vague phrases expand
into separate hypotheses, each with its own slot budget, so a wrong hypothesis costs a
slot but cannot damage the ranking.

**Other defects found along the way:**

- The holdout release gate had never run once: a manifest lacked `ground_truth_sha256`,
  and its integration test generated its own fixtures, so it never read the real file.
- The VLM reranker sat on the online path. `search()` no longer accepts a `rerank`
  parameter, so production cannot reach it by construction.
- A `\d+` regex truncated the score `"0.85"` to `0`, silently zeroing correct images.
- A scene-graph job hardcoded one model's image token while claiming to support another,
  producing invented captions without an error.

## Moving to SigLIP2

After routing was exhausted, three queries remained unreachable. The correct video sat
at rank 12 of 873 because CLIP B/32 could not separate one steamed dish from 36 similar
cooking shows. An A/B test on the same pool of 44 videos gave:

| Encoder | Final | Top-5 | Lost entirely |
|---|---:|---:|---:|
| CLIP ViT-B/32 | 0.5976 | 10/17 | 1 |
| SigLIP2 ViT-L/16 | 0.7153 | 15/17 | 0 |

This comparison is biased: CLIP had to choose among 12,779 vectors and SigLIP2 among
9,530, so the true gap may be smaller than 0.118. It also covers 44 videos rather than
873, so it is a relative improvement and not a score forecast. A later comparison at
equal granularity showed the two encoders winning different queries, which is why the
final system interleaves both.

The first encoding job hung. Each candidate cause was measured and eliminated until the
real one appeared: loading a whole video's 1,618 frames as tensors took about 1.3 GB of
RAM at once. Chunked loading, garbage collection before model load and fp16 inference
fixed it. fp16 ran 2.81x faster with cosine 0.9995 against fp32 and an unchanged top-10.

Two lessons came from that job: 48 reader threads dropped throughput from 190 to 6
images per second, and a 600-image benchmark that fit in the page cache overstated
sustained speed by about 2.7x.

## Lessons

1. **A silent fallback is more dangerous than a crash.** The fallback was right for
   availability, but nobody was tracking how often it fired. Count fallbacks and alert
   on them; a log line is not enough.
2. **Tests on fabricated data prove nothing about real data.** The release gate was
   "done" for days and had never run.
3. **Measure before believing.** The first three plausible improvements all made the
   score worse. Only measurement could tell them apart.
