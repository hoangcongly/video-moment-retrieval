"""Stage 3a on molab: build queries from video frames and compare search methods fairly.

Earlier queries came from captions, which favors anything that searches captions. Here a vision
model sees only frames and writes an English and a Vietnamese query for held-out clips.
"""

from openvid.molab.stage2_train import *  # repo-only

import collections

VLM_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
VLM_CACHE = "eval/vlm-queries"
SOURCE_URI = "hf://datasets/lance-format/openvid-lance/data/train.lance"
RRF_K = 7
VIETNAMESE_LETTERS = re.compile("[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]")
VLM_PROMPT = (
    "These are frames, in time order, from one short video clip. Write the search query a person "
    "would type to find this exact clip. Mention what is distinctive: objects, colors, actions, "
    "setting, visible text. Use at most 20 words and do not begin with words like 'a video of'. "
    'Reply with JSON only: {"en": "the query in English", "vi": "the query in natural Vietnamese"}'
)


def stage3_query_rows(splits, count: int = 3000, used: tuple[int, int, int] = (20000, 20000, 5000)):
    """Test rows that no earlier round used as queries."""
    import numpy as np

    left = np.flatnonzero(splits == "test")
    for seed, size in zip((11, 12, 14), used):
        left = np.setdiff1d(left, np.random.default_rng(seed).choice(left, size, replace=False))
    return np.sort(np.random.default_rng(15).choice(left, count, replace=False))


def parse_queries(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    english, vietnamese = parsed.get("en"), parsed.get("vi")
    if not isinstance(english, str) or not isinstance(vietnamese, str) or not english.strip() or not vietnamese.strip():
        return None
    if len(VIETNAMESE_LETTERS.findall(vietnamese.lower())) < 2:
        return None
    return {"en": english.strip(), "vi": vietnamese.strip()}


def sample_frames(blob, frame_count: int, samples: int = 4, longest: int = 512):
    import av
    import numpy as np

    wanted = set(np.linspace(0, max(frame_count - 1, 0), samples).round().astype(int).tolist())
    last = max(wanted)
    images = []
    with av.open(blob) as container:
        for position, frame in enumerate(container.decode(video=0)):
            if position in wanted:
                image = frame.to_image().convert("RGB")
                image.thumbnail((longest, longest))
                images.append(image)
            if position >= last:
                break
    if not images:
        raise ValueError("no decodable frame")
    return images


def load_source_index(folder: str):
    import pyarrow.parquet as pq

    index, seen = {}, collections.Counter()
    for file in sorted(Path(folder, "features").glob("*.parquet")):
        table = pq.read_table(file, columns=["video_path", "_rowid", "frame"])
        for path, row_id, frames in zip(table["video_path"].to_pylist(), table["_rowid"].to_pylist(), table["frame"].to_pylist()):
            index[path] = (row_id, frames)
            seen[path] += 1
    return index, {path for path, count in seen.items() if count > 1}


RATE_LIMIT_WAIT = 65
RATE_LIMIT = {"until": 0.0, "seconds": 0.0, "count": 0}


def is_rate_limited(error) -> bool:
    text = str(error)
    return "RateLimited" in text or "status: 429" in text


def wait_for_rate_limit(now=time.time, sleep=time.sleep) -> None:
    """Sleep until the shared deadline; threads that hit the limit together wait once, not once each."""
    import threading

    lock = RATE_LIMIT.setdefault("lock", threading.Lock())
    with lock:
        current = now()
        if RATE_LIMIT["until"] <= current:
            RATE_LIMIT["until"] = current + RATE_LIMIT_WAIT
            RATE_LIMIT["seconds"] += RATE_LIMIT_WAIT
            RATE_LIMIT["count"] += 1
        remaining = RATE_LIMIT["until"] - current
    sleep(max(remaining, 0.0))


def with_rate_limit_retry(action, attempts: int = 10, wait=wait_for_rate_limit):
    """Run `action`, waiting out the hub's rate limit instead of failing or dropping the clip."""
    for attempt in range(attempts):
        try:
            return action()
        except Exception as error:
            if not is_rate_limited(error) or attempt == attempts - 1:
                raise
            wait()


def read_clip_frames(dataset, row_ids, frame_counts, failures: list, workers: int = 1):
    """Decode clips by source row id. Ids are sorted so each blob lines up with its row.

    Each clip is fetched whole in one read: decoding straight from the remote file costs dozens
    of small requests per clip, which exhausts the hub's request quota.
    """
    import concurrent.futures
    import io

    order = sorted(range(len(row_ids)), key=lambda position: row_ids[position])
    blobs = with_rate_limit_retry(lambda: dataset.take_blobs("video_blob", ids=[row_ids[position] for position in order]))
    output = [None] * len(row_ids)

    def decode(item):
        position, blob = item
        ready = [blob]

        def attempt():
            source = ready.pop() if ready else dataset.take_blobs("video_blob", ids=[row_ids[position]])[0]
            return sample_frames(io.BytesIO(source.readall()), frame_counts[position])

        try:
            output[position] = with_rate_limit_retry(attempt)
        except Exception as error:
            failures.append(f"{row_ids[position]}: {type(error).__name__}")

    with concurrent.futures.ThreadPoolExecutor(max(workers, 1)) as pool:
        list(pool.map(decode, zip(order, blobs)))
    return output


class VisionModel:
    def __init__(self, device: str) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(VLM_MODEL)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(VLM_MODEL, dtype=torch.float16).to(device).eval()

    def prepare(self, clips, prompts=None):
        conversations = [
            [{"role": "user", "content": [*({"type": "image", "image": image} for image in frames), {"type": "text", "text": prompt}]}]
            for frames, prompt in zip(clips, prompts or [VLM_PROMPT] * len(clips))
        ]
        return self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", processor_kwargs={"padding": True}
        )

    def __call__(self, clips, max_new_tokens: int = 96):
        import torch

        inputs = self.prepare(clips).to(self.device)
        with torch.no_grad():
            generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def cached_queries(api, rows, read_batch, describe, folder, download, part_size: int = 500, batch: int = 6, cache: str = VLM_CACHE, on_invalid=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    existing = set(api.list_repo_files(REPO, repo_type="dataset"))
    results, invalid, started = {}, 0, time.time()
    for part, begin in enumerate(range(0, len(rows), part_size)):
        chosen = [int(row) for row in rows[begin:begin + part_size]]
        name = f"{cache}/part-{part:05d}.parquet"
        if name in existing:
            table = pq.read_table(download(name))
            if table["row"].to_pylist() != chosen:
                raise RuntimeError(f"{name} does not match the selected rows")
            records = table.to_pylist()
        else:
            records = []
            for start in range(0, len(chosen), batch):
                current = chosen[start:start + batch]
                clips = read_batch(current)
                usable = [position for position, frames in enumerate(clips) if frames]
                replies = describe([clips[position] for position in usable]) if usable else []
                answers = dict(zip(usable, replies))
                for position, row in enumerate(current):
                    parsed = parse_queries(answers.get(position, ""))
                    if on_invalid and not parsed:
                        on_invalid(answers.get(position, ""))
                    records.append({"row": row, "en": parsed["en"] if parsed else None, "vi": parsed["vi"] if parsed else None})
            local = Path(folder) / f"vlm-{part}.parquet"
            pq.write_table(pa.table({key: [record[key] for record in records] for key in ("row", "en", "vi")}), local)
            api.upload_file(path_or_fileobj=str(local), path_in_repo=name, repo_id=REPO, repo_type="dataset")
        for record in records:
            if record["en"] and record["vi"]:
                results[record["row"]] = {"en": record["en"], "vi": record["vi"]}
            else:
                invalid += 1
        print(f"queries {min(begin + part_size, len(rows))}/{len(rows)} usable {len(results)} in {time.time() - started:.0f}s", flush=True)
    return results, invalid


def fused_ranks(systems, targets, k: int = RRF_K, depth: int = 1000, batch: int = 128):
    return fused_candidates(systems, targets, keep=1, k=k, depth=depth, batch=batch)[1]


def fused_candidates(systems, targets, keep: int, k: int = RRF_K, depth: int = 1000, batch: int = 128):
    """Reciprocal rank fusion over (queries, gallery) pairs: top candidates and each target's rank.

    A target outside every list ranks last, and ties count against the target.
    """
    import torch

    count = systems[0][1].shape[0]
    device = targets.device
    weights = 1 / (k + torch.arange(1, depth + 1, device=device, dtype=torch.float32))
    output, candidates = [], []
    for start in range(0, len(targets), batch):
        fused = None
        for queries, gallery in systems:
            top = (queries[start:start + batch] @ gallery.T).topk(min(depth, count), dim=1).indices
            if fused is None:
                fused = torch.zeros(len(top), count, device=device)
            fused.scatter_add_(1, top, weights[: top.shape[1]].expand(len(top), -1))
        own = fused.gather(1, targets[start:start + batch].unsqueeze(1))
        output.append((fused >= own).sum(1))
        candidates.append(fused.topk(min(keep, count), dim=1).indices)
    return torch.cat(candidates), torch.cat(output)


def run_stage3a(token: str) -> None:
    if not token.startswith("hf_"):
        print("Paste a Hugging Face token into the box above.")
        return
    os.environ["HF_TOKEN"] = token
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    for package in ("pylance", "av", "pillow"):
        if package not in PACKAGES:
            PACKAGES.append(package)
    ensure_packages()
    check_text_stack()
    import lance
    import numpy as np
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    if not torch.cuda.is_available():
        raise RuntimeError("Turn on the GPU in the notebook specs first.")
    device, started = "cuda", time.time()
    api = HfApi(token=token)
    work = tempfile.mkdtemp(prefix="openvid-")
    download = lambda name: hf_hub_download(REPO, name, repo_type="dataset", token=token, local_dir=work)
    encoder = TextEncoder(device)
    captions, paths, vectors = load_features(token, work)
    group_ids, splits = split_rows(paths)
    arrays = cached_views(api, token, captions, encoder, work)
    rows = stage3_query_rows(splits)
    source, duplicated = load_source_index(work)
    rows = np.asarray([row for row in rows if paths[row] not in duplicated])
    version = json.loads(Path(download("run.json")).read_text(encoding="utf-8"))["source_version"]
    dataset = lance.dataset(SOURCE_URI, version=version, storage_options={"hf_token": token})
    failures: list[str] = []

    def read_batch(current):
        details = [source[paths[row]] for row in current]
        return read_clip_frames(dataset, [item[0] for item in details], [item[1] for item in details], failures)

    vision = VisionModel(device)
    preview = read_batch([int(row) for row in rows[:4]])
    replies = vision([clip for clip in preview if clip])
    print("preflight VLM", replies[:2], [parse_queries(reply) for reply in replies[:2]], flush=True)
    if not any(parse_queries(reply) for reply in replies):
        raise RuntimeError("The vision model produced no usable query in the preflight.")
    results, invalid = cached_queries(api, rows, read_batch, vision, work, download)
    del vision
    torch.cuda.empty_cache()
    kept = sorted(results)
    if len(kept) < 2000:
        raise RuntimeError(f"only {len(kept)} usable queries")
    video = torch.as_tensor(vectors, device=device)
    caption_gallery = torch.as_tensor(arrays["full"], device=device)
    targets = torch.as_tensor(kept, device=device)
    heads = {}
    for name in ("mlp_en", "query_head_vi"):
        checkpoint = torch.load(download(f"models/{name}.pt"), map_location=device, weights_only=True)
        head = build_head(video.shape[1], checkpoint["hidden"]).to(device)
        head.load_state_dict(checkpoint["state_dict"])
        heads[name] = head.eval()
    report = {"gallery_clips": len(video), "clips_requested": len(rows), "usable_queries": len(kept), "invalid_replies": invalid, "clip_read_failures": len(failures)}
    report["results"] = {}
    with torch.no_grad():
        for language in ("en", "vi"):
            text = torch.as_tensor(encoder([results[row][language] for row in kept]), device=device)
            mapped = heads["query_head_vi"](text)
            report["results"][language] = {
                "video_head_en_training": short(summarize(ranks_of(heads["mlp_en"](text), video, targets))),
                "video_head_bilingual": short(summarize(ranks_of(mapped, video, targets))),
                "caption_text_search": short(summarize(ranks_of(text, caption_gallery, targets))),
                "rrf_video_plus_caption": short(summarize(fused_ranks([(mapped, video), (text, caption_gallery)], targets))),
            }
    report["review_samples"] = [{"row": row, "en": results[row]["en"], "vi": results[row]["vi"], "path": os.path.basename(paths[row])} for row in kept[:: max(len(kept) // 30, 1)][:30]]
    report["minutes"] = round((time.time() - started) / 60, 1)
    path = Path(work) / "stage3a_metrics.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(path), path_in_repo="reports/stage3a_metrics.json", repo_id=REPO, repo_type="dataset")
    print("=== RESULT ===", flush=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print("STAGE 3A DONE", flush=True)
