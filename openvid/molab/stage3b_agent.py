"""Stage 3b on molab: translate, rerank and verify candidates.

Every choice is made on the stage 3a rows, then frozen and applied once to new held-out clips.
"""

from openvid.molab.stage2_train import *  # repo-only
from openvid.molab.stage3_vlm_queries import *  # repo-only

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
HELDOUT_TRANSLATOR = "vinai/vinai-translate-vi2en-v2"
TEST_CACHE = "eval/vlm-queries-test"
FOREIGN_SCRIPT = re.compile("[Ѐ-ӿ֐-ۿ฀-๿぀-ヿ㐀-鿿가-힯]")
DEPTHS = (20, 50, 100)
COMBINES = ("rerank", "rrf")
VI_MODES = ("vi_native", "vi_translated", "vi_both")
VERIFY_TOPS = (3, 5)
VERIFY_ALPHAS = (0.0, 0.5, 1.0, 2.0, 4.0)
GATE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
GATE_TOLERANCE = 0.01
DEV_VERIFY_QUERIES = 300
TEST_VERIFY_QUERIES = 400
SHORT_QUERY_WORDS = 12
READ_WORKERS = 8
TRANSLATE_PROMPT = (
    "Translate this Vietnamese video search query into English. Keep every object, color and action. "
    "Reply with only the English query.\n\n{query}"
)
VERIFY_PROMPT = 'These frames, in time order, are from one video clip. Search query: "{query}". Does the clip match the query? Answer Yes or No.'


def stage3b_test_rows(splits, count: int = 2000, used: tuple[int, ...] = (20000, 20000, 5000, 3000)):
    """Held-out rows that no earlier round used, including the stage 3a rows."""
    import numpy as np

    left = np.flatnonzero(splits == "test")
    for seed, size in zip((11, 12, 14, 15), used):
        left = np.setdiff1d(left, np.random.default_rng(seed).choice(left, size, replace=False))
    return np.sort(np.random.default_rng(16).choice(left, count, replace=False))


def has_foreign_script(text: str) -> bool:
    return bool(FOREIGN_SCRIPT.search(text))


def without_foreign_script(results: dict) -> tuple[dict, int]:
    kept = {row: item for row, item in results.items() if not has_foreign_script(item["vi"])}
    return kept, len(results) - len(kept)


def reply_problem(text: str) -> str:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return "no_json"
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return "broken_json"
    if not isinstance(parsed.get("en"), str) or not isinstance(parsed.get("vi"), str):
        return "missing_field"
    return "not_vietnamese"


def parse_translation(reply: str):
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    if not lines:
        return None
    text = re.sub(r"^(english|translation)\s*:\s*", "", lines[0], flags=re.IGNORECASE).strip().strip("\"'“”")
    return text or None


def rerank_scores(cross, queries, candidates, captions):
    import torch

    rows = candidates.tolist()
    pairs = [(query, captions[row]) for query, row_list in zip(queries, rows) for row in row_list]
    return torch.as_tensor(cross(pairs), device=candidates.device).view(candidates.shape)


def mix_scores(scores, combine: str, k: int = RRF_K):
    """Candidate scores in retrieval order, either as they are or fused again with retrieval order."""
    import torch

    if combine == "rerank":
        return scores
    positions = torch.arange(1, scores.shape[1] + 1, device=scores.device, dtype=torch.float32).expand_as(scores)
    rerank_positions = scores.argsort(dim=1, descending=True).argsort(dim=1) + 1
    return 1 / (k + positions) + 1 / (k + rerank_positions)


def resorted_ranks(candidates, scores, targets, prior):
    """Rank after reordering each query's candidates. A target outside them keeps its rank."""
    found = candidates == targets.unsqueeze(1)
    inside = found.any(1)
    own = scores.gather(1, found.long().argmax(1, keepdim=True))
    moved = (scores >= own).sum(1)
    return moved.where(inside, prior.clamp_min(candidates.shape[1] + 1))


def text_stage(pipeline: dict, targets, depth: int, combine: str):
    """Ranks after the text stages and the candidates sorted best first."""
    candidates = pipeline["candidates"][:, :depth]
    scores = mix_scores(pipeline["scores"][:, :depth], combine)
    ranks = resorted_ranks(candidates, scores, targets, pipeline["prior"])
    order = scores.argsort(dim=1, descending=True)
    return ranks, candidates.gather(1, order), scores.gather(1, order)


def recall(ranks, k: int) -> float:
    return float((ranks <= k).float().mean())


def retrieval_grid(pipelines: dict, targets) -> list[dict]:
    table = []
    for mode in VI_MODES:
        for depth in DEPTHS:
            for combine in COMBINES:
                english = recall(text_stage(pipelines["en"], targets, depth, combine)[0], 10)
                vietnamese = recall(text_stage(pipelines[mode], targets, depth, combine)[0], 10)
                table.append({"vi_mode": mode, "depth": depth, "combine": combine, "en": round(english, 4), "vi": round(vietnamese, 4), "score": round((english + vietnamese) / 2, 4)})
    return table


def choose_retrieval(table: list[dict]) -> dict:
    """Best mean Recall@10; ties go to the shallower and simpler setting."""
    return max(table, key=lambda item: (item["score"], -item["depth"], item["combine"] == "rerank"))


def verified_ranks(stage: dict, top: int, alpha: float):
    """Rerank the top candidates by VLM evidence plus prior score. A query with a missing score stays as it was."""
    import torch

    prior = stage["scores"][:, :top]
    std = prior.std(1, keepdim=True) if prior.shape[1] > 1 else torch.zeros_like(prior)
    normalized = (prior - prior.mean(1, keepdim=True)) / (std + 1e-6)
    verify = stage["verify"][:, :top]
    ranks = resorted_ranks(stage["candidates"][:, :top], torch.nan_to_num(verify) + alpha * normalized, stage["targets"], stage["ranks"])
    return ranks.where(~verify.isnan().any(1), stage["ranks"])


def verification_grid(stages: list[dict]) -> list[dict]:
    table = []
    for top in VERIFY_TOPS:
        for alpha in VERIFY_ALPHAS:
            value = sum(recall(verified_ranks(stage, top, alpha), 1) for stage in stages) / len(stages)
            table.append({"top": top, "alpha": alpha, "recall_at_1": round(value, 4)})
    return table


def choose_verification(table: list[dict]) -> dict:
    return max(table, key=lambda item: (item["recall_at_1"], -item["top"], item["alpha"]))


def margins_of(scores):
    return scores[:, 0] - scores[:, 1]


def choose_gate(stages: list[dict], top: int, alpha: float) -> dict:
    """Verify only uncertain queries: the smallest share within tolerance of verifying them all."""
    import torch

    margins = torch.cat([margins_of(stage["scores"]) for stage in stages]).float()
    options = []
    for fraction in GATE_FRACTIONS:
        limit = float(torch.quantile(margins, fraction)) if fraction < 1 else float("inf")
        value = sum(recall(verified_ranks(stage, top, alpha).where(margins_of(stage["scores"]) < limit, stage["ranks"]), 1) for stage in stages) / len(stages)
        options.append({"fraction": fraction, "limit": limit, "recall_at_1": round(value, 4)})
    best = max(option["recall_at_1"] for option in options)
    return min((option for option in options if option["recall_at_1"] >= best - GATE_TOLERANCE), key=lambda option: option["fraction"]) | {"options": options}


def paired_change(before, after, k: int = 1, seed: int = 7, resamples: int = 2000) -> dict:
    """Change in Recall@k on the same queries, with a paired bootstrap interval."""
    import numpy as np

    old = (before.detach().cpu().numpy() <= k).astype(np.float32)
    new = (after.detach().cpu().numpy() <= k).astype(np.float32)
    difference = new - old
    rng = np.random.default_rng(seed)
    means = [float(difference[rng.integers(0, len(difference), len(difference))].mean()) for _ in range(resamples)]
    return {"before": round(float(old.mean()), 4), "after": round(float(new.mean()), 4), "change": round(float(difference.mean()), 4), "change_ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)], "queries": len(old)}


def verify_top(agent, read_frames, queries, candidates, mask, cost: dict, chunk: int = 32):
    """VLM scores for each query's candidates; NaN where the query was skipped or a clip failed to read."""
    import numpy as np
    import torch

    scores = torch.full(candidates.shape, float("nan"), device=candidates.device)
    rows = candidates.tolist()
    active = np.flatnonzero(mask.detach().cpu().numpy())
    for start in range(0, len(active), chunk):
        group = [int(query) for query in active[start:start + chunk]]
        started, waited = time.time(), RATE_LIMIT["seconds"]
        frames = read_frames(sorted({row for query in group for row in rows[query]}))
        cost["read_seconds"] += max(time.time() - started - (RATE_LIMIT["seconds"] - waited), 0.0)
        items, slots = [], []
        for query in group:
            if all(frames.get(row) for row in rows[query]):
                items += [(queries[query], frames[row]) for row in rows[query]]
                slots += [(query, slot) for slot in range(len(rows[query]))]
            else:
                cost["failed_queries"] += 1
        started = time.time()
        if items:
            for (query, slot), value in zip(slots, agent.verify(items)):
                scores[query, slot] = float(value)
        cost["vlm_seconds"] += time.time() - started
        cost["clips_verified"] += len(items)
        cost["queries_verified"] += len({query for query, _ in slots})
    return scores


def new_cost() -> dict:
    return {"read_seconds": 0.0, "vlm_seconds": 0.0, "clips_read": 0, "clips_verified": 0, "queries_verified": 0, "failed_queries": 0}


def cost_report(cost: dict, queries: int) -> dict:
    read_each = cost["read_seconds"] / max(cost["clips_read"], 1)
    vlm_each = cost["vlm_seconds"] / max(cost["clips_verified"], 1)
    clips_each = cost["clips_verified"] / max(queries, 1)
    return {
        "queries": queries,
        "share_of_queries_verified": round(cost["queries_verified"] / max(queries, 1), 3),
        "clips_verified_per_query": round(clips_each, 2),
        "failed_queries": cost["failed_queries"],
        "seconds_read_per_clip": round(read_each, 3),
        "seconds_vlm_per_clip": round(vlm_each, 3),
        "estimated_seconds_per_query": round(clips_each * (read_each + vlm_each), 2),
    }


class CrossEncoder:
    def __init__(self, device: str) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, dtype=torch.float16).to(device).eval()

    def __call__(self, pairs, batch: int = 512):
        import numpy as np
        import torch

        order = np.argsort([len(query) + len(caption) for query, caption in pairs])
        output = np.zeros(len(pairs), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(pairs), batch):
                chosen = order[start:start + batch]
                tokens = self.tokenizer([pairs[i][0] for i in chosen], [pairs[i][1] for i in chosen], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
                output[chosen] = self.model(**tokens).logits.view(-1).float().cpu().numpy()
        return output


class AgentModel(VisionModel):
    """The vision model's two extra tools: translating a query and checking a clip against it."""

    def __init__(self, device: str) -> None:
        super().__init__(device)
        tokenizer = self.processor.tokenizer
        self.yes = tokenizer.encode("Yes", add_special_tokens=False)[0]
        self.no = tokenizer.encode("No", add_special_tokens=False)[0]
        self.translation_fallbacks = 0

    def translate(self, queries, batch: int = 48):
        import torch

        output = []
        for start in range(0, len(queries), batch):
            current = queries[start:start + batch]
            conversations = [[{"role": "user", "content": [{"type": "text", "text": TRANSLATE_PROMPT.format(query=query)}]}] for query in current]
            inputs = self.processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", processor_kwargs={"padding": True}).to(self.device)
            with torch.no_grad():
                generated = self.model.generate(**inputs, max_new_tokens=72, do_sample=False)
            replies = self.processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for query, reply in zip(current, replies):
                text = parse_translation(reply)
                self.translation_fallbacks += text is None
                output.append(text or query)
        return output

    def verify(self, items, batch: int = 16):
        """Yes-minus-No logit for each (query, frames) pair."""
        import numpy as np
        import torch

        output = []
        for start in range(0, len(items), batch):
            current = items[start:start + batch]
            inputs = self.prepare([frames for _, frames in current], [VERIFY_PROMPT.format(query=query) for query, _ in current]).to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits[:, -1]
            output.append((logits[:, self.yes] - logits[:, self.no]).float().cpu().numpy())
        return np.concatenate(output)


def vinai_to_english(texts, device, batch: int = 64):
    """A translator from another model family, used only to check the Vietnamese result."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(HELDOUT_TRANSLATOR, src_lang="vi_VN")
    model = AutoModelForSeq2SeqLM.from_pretrained(HELDOUT_TRANSLATOR).to(device).eval().half()
    start_token = tokenizer.convert_tokens_to_ids("en_XX")
    output = []
    for start in range(0, len(texts), batch):
        output += vinai_generate(tokenizer, model, start_token, texts[start:start + batch], device)
    return output


def query_bundle(results: dict, encoder, head, agent, device: str) -> dict:
    import torch

    def encoded(texts):
        vectors = torch.as_tensor(encoder(texts), device=device)
        return head(vectors), vectors

    rows = sorted(results)
    english = [results[row]["en"] for row in rows]
    vietnamese = [results[row]["vi"] for row in rows]
    translated = agent.translate(vietnamese)
    return {"rows": rows, "targets": torch.as_tensor(rows, device=device), "en": english, "vi": vietnamese, "translated": translated, "en_vec": encoded(english), "vi_vec": encoded(vietnamese), "tr_vec": encoded(translated), "encoded": encoded}


def build_pipeline(systems, queries, targets, cross, captions) -> dict:
    candidates, prior = fused_candidates(systems, targets, keep=max(DEPTHS))
    return {"candidates": candidates, "prior": prior, "scores": rerank_scores(cross, queries, candidates, captions)}


def build_pipelines(bundle: dict, video, caption_gallery, cross, captions) -> dict:
    lists = lambda pair: [(pair[0], video), (pair[1], caption_gallery)]
    targets = bundle["targets"]
    return {
        "en": build_pipeline(lists(bundle["en_vec"]), bundle["en"], targets, cross, captions),
        "vi_native": build_pipeline(lists(bundle["vi_vec"]), bundle["vi"], targets, cross, captions),
        "vi_translated": build_pipeline(lists(bundle["tr_vec"]), bundle["translated"], targets, cross, captions),
        "vi_both": build_pipeline(lists(bundle["vi_vec"]) + lists(bundle["tr_vec"]), bundle["translated"], targets, cross, captions),
    }


def agent_stage(pipeline, targets, depth, combine, subset, queries, agent, read_frames, top, cost, limit=float("inf")) -> dict:
    """Run the text stages, then verify the top candidates of uncertain queries in the subset."""
    ranks, candidates, scores = text_stage(pipeline, targets, depth, combine)
    stage = {"targets": targets[subset], "ranks": ranks[subset], "candidates": candidates[subset], "scores": scores[subset]}
    mask = margins_of(stage["scores"]) < limit
    stage["verify"] = verify_top(agent, read_frames, [queries[i] for i in subset.tolist()], stage["candidates"][:, :top], mask, cost)
    return stage


def run_stage3b(token: str) -> None:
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
    _, splits = split_rows(paths)
    arrays = cached_views(api, token, captions, encoder, work)
    source, duplicated = load_source_index(work)
    version = json.loads(Path(download("run.json")).read_text(encoding="utf-8"))["source_version"]
    dataset = lance.dataset(SOURCE_URI, version=version, storage_options={"hf_token": token})
    video = torch.as_tensor(vectors, device=device)
    caption_gallery = torch.as_tensor(arrays["full"], device=device)
    checkpoint = torch.load(download("models/query_head_vi.pt"), map_location=device, weights_only=True)
    trained = build_head(video.shape[1], checkpoint["hidden"]).to(device)
    trained.load_state_dict(checkpoint["state_dict"])
    head = lambda vectors: trained.eval()(vectors).detach()
    failures: list[str] = []
    cost, frame_store = new_cost(), {}

    def read_batch(current):
        details = [source[paths[row]] for row in current]
        return read_clip_frames(dataset, [item[0] for item in details], [item[1] for item in details], failures, workers=READ_WORKERS)

    def read_frames(rows):
        missing = [row for row in rows if row not in frame_store]
        cost["clips_read"] += len(missing)
        for begin in range(0, len(missing), 32):
            frame_store.update(zip(missing[begin:begin + 32], read_batch(missing[begin:begin + 32])))
        return {row: frame_store[row] for row in rows}

    agent = AgentModel(device)
    cross = CrossEncoder(device)
    good, bad = cross([("a dog running on the beach", "A brown dog runs along a sandy beach."), ("a dog running on the beach", "A plane takes off at night.")]).tolist()
    print("preflight rerank", round(good, 2), round(bad, 2), flush=True)
    if good <= bad:
        raise RuntimeError("The reranker prefers the wrong caption.")
    print("preflight translate", agent.translate(["con chó chạy trên bãi biển lúc hoàng hôn"]), flush=True)
    dev_rows = np.asarray([row for row in stage3_query_rows(splits) if paths[row] not in duplicated])
    dev_results, dev_invalid = cached_queries(api, dev_rows, read_batch, agent, work, download)
    dev_results, dev_foreign = without_foreign_script(dev_results)
    sample = int(sorted(dev_results)[0])
    clip = read_batch([sample])[0]
    print("preflight verify", agent.verify([(dev_results[sample]["en"], clip), ("a rocket launching from a desert at night", clip)]).tolist(), flush=True)

    dev = query_bundle(dev_results, encoder, head, agent, device)
    dev_pipelines = build_pipelines(dev, video, caption_gallery, cross, captions)
    grid = retrieval_grid(dev_pipelines, dev["targets"])
    chosen = choose_retrieval(grid)
    print("dev retrieval", json.dumps(chosen), flush=True)
    subset = torch.as_tensor(np.random.default_rng(15).permutation(len(dev["rows"]))[:DEV_VERIFY_QUERIES], device=device)
    stages = [
        agent_stage(dev_pipelines["en"], dev["targets"], chosen["depth"], chosen["combine"], subset, dev["en"], agent, read_frames, max(VERIFY_TOPS), cost),
        agent_stage(dev_pipelines[chosen["vi_mode"]], dev["targets"], chosen["depth"], chosen["combine"], subset, dev["translated"], agent, read_frames, max(VERIFY_TOPS), cost),
    ]
    verify_table = verification_grid(stages)
    best = choose_verification(verify_table)
    gate = choose_gate(stages, best["top"], best["alpha"])
    dev_report = {"usable_queries": len(dev["rows"]), "invalid_replies": dev_invalid, "dropped_foreign_script": dev_foreign, "chosen_retrieval": chosen, "retrieval_grid": grid, "chosen_verification": best, "verification_grid": verify_table, "gate": gate, "text_only_recall_at_1": round(sum(recall(stage["ranks"], 1) for stage in stages) / 2, 4), "cost": cost_report(cost, 2 * DEV_VERIFY_QUERIES)}
    print("dev verification", json.dumps(best), "gate", gate["fraction"], "text only R@1", dev_report["text_only_recall_at_1"], flush=True)
    frame_store.clear()
    del dev_pipelines, stages

    # Frozen from here: the test rows below have never been used.
    problems: collections.Counter = collections.Counter()
    test_rows = np.asarray([row for row in stage3b_test_rows(splits) if paths[row] not in duplicated])
    test_results, test_invalid = cached_queries(api, test_rows, read_batch, lambda clips: agent(clips, max_new_tokens=160), work, download, batch=12, cache=TEST_CACHE, on_invalid=lambda reply: problems.update([reply_problem(reply)]))
    test_results, test_foreign = without_foreign_script(test_results)
    if len(test_results) < 1000:
        raise RuntimeError(f"only {len(test_results)} usable queries")
    test = query_bundle(test_results, encoder, head, agent, device)
    pipelines = build_pipelines(test, video, caption_gallery, cross, captions)
    targets = test["targets"]
    final = lambda name: text_stage(pipelines[name], targets, chosen["depth"], chosen["combine"])[0]
    final_en, final_vi = final("en"), final(chosen["vi_mode"])
    heldout_text = vinai_to_english(test["vi"], device)
    heldout_mapped, heldout_vectors = test["encoded"](heldout_text)
    heldout = build_pipeline([(heldout_mapped, video), (heldout_vectors, caption_gallery)], heldout_text, targets, cross, captions)
    heldout_ranks = text_stage(heldout, targets, chosen["depth"], chosen["combine"])[0]
    short_mask = torch.as_tensor([len(text.split()) <= SHORT_QUERY_WORDS for text in test["en"]], device=device)
    results = {
        "en_no_rerank": short(summarize(pipelines["en"]["prior"])),
        "en_final": short(summarize(final_en)),
        "vi_no_translation_no_rerank": short(summarize(pipelines["vi_native"]["prior"])),
        "vi_final": short(summarize(final_vi)),
        "vi_final_heldout_translator": short(summarize(heldout_ranks)),
        "short_queries_en": short(summarize(final_en[short_mask])) if short_mask.any() else None,
        "short_queries_vi": short(summarize(final_vi[short_mask])) if short_mask.any() else None,
    }
    ratio = lambda vietnamese: round(results[vietnamese]["recall_at_10"] / max(results["en_final"]["recall_at_10"], 1e-6), 3)
    test_subset = torch.as_tensor(np.random.default_rng(16).permutation(len(test["rows"]))[:TEST_VERIFY_QUERIES], device=device)
    test_cost = new_cost()
    cost = test_cost
    agent_results = {}
    for language, name, queries in (("en", "en", test["en"]), ("vi", chosen["vi_mode"], test["translated"])):
        stage = agent_stage(pipelines[name], targets, chosen["depth"], chosen["combine"], test_subset, queries, agent, read_frames, best["top"], test_cost, gate["limit"])
        after = verified_ranks(stage, best["top"], best["alpha"])
        agent_results[language] = {"recall_at_1": paired_change(stage["ranks"], after), "recall_at_10": paired_change(stage["ranks"], after, k=10)}
    report = {
        "gallery_clips": len(video),
        "dev": dev_report,
        "test": {
            "clips_requested": len(test_rows),
            "usable_queries": len(test["rows"]),
            "invalid_replies": test_invalid,
            "invalid_reasons": dict(problems),
            "dropped_foreign_script": test_foreign,
            "clip_read_failures": len(failures),
            "translation_fallbacks": agent.translation_fallbacks,
            "rate_limit_waits": RATE_LIMIT["count"],
            "results": results,
            "vi_over_en_recall_at_10": {"no_translation_no_rerank": round(results["vi_no_translation_no_rerank"]["recall_at_10"] / max(results["en_no_rerank"]["recall_at_10"], 1e-6), 3), "final": ratio("vi_final"), "final_heldout_translator": ratio("vi_final_heldout_translator")},
            "agent": agent_results,
            "agent_cost": cost_report(test_cost, 2 * TEST_VERIFY_QUERIES),
        },
        "review_samples": [{"row": row, "vi": test_results[row]["vi"], "translated": test["translated"][i], "heldout": heldout_text[i], "en": test_results[row]["en"], "path": os.path.basename(paths[row])} for i, row in enumerate(test["rows"]) if i % max(len(test["rows"]) // 20, 1) == 0][:20],
        "minutes": round((time.time() - started) / 60, 1),
    }
    path = Path(work) / "stage3b_metrics.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(path), path_in_repo="reports/stage3b_metrics.json", repo_id=REPO, repo_type="dataset")
    print("=== RESULT ===", flush=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print("STAGE 3B DONE", flush=True)
