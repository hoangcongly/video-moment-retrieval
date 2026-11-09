"""Stage 2 on molab: train a Vietnamese and English query encoder for the OpenVid-1M vector space.

No published text encoder shares this space, so a frozen multilingual encoder (BGE-M3) feeds a small
trained head. Splits follow the source video, the test split is read once at the end, and the gallery
for reported numbers is every clip that has a usable vector.
"""

import hashlib
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = "hoangcongly/openvid-features"
EXPECTED_ROWS = 937_957
MAX_DROPPED_ROWS = 100
TEXT_MODEL = "BAAI/bge-m3"
TEXT_CACHE = "text/bge-m3-256"
VIEWS = ("full", "first", "span")
TRANSLATOR = "facebook/nllb-200-distilled-600M"
EVAL_TRANSLATOR = "vinai/vinai-translate-en2vi-v2"
VI_CACHE = "vi/nllb-first"
VI_VECTORS = "text/bge-m3-256/vi_first_trainval.npy"
PACKAGES = ["huggingface_hub>=1.5,<2", "transformers>=4.51", "torch", "torchvision", "pyarrow", "numpy", "sentencepiece", "protobuf", "accelerate"]
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
CLIP_SUFFIX = re.compile(r"(_\d+)?\.mp4$")


def ensure_packages() -> None:
    commands = (["uv", "pip", "install", "-q", "--python", sys.executable], [sys.executable, "-m", "pip", "install", "-q"])
    for command in commands:
        try:
            if subprocess.run(command + PACKAGES, capture_output=True, text=True).returncode == 0:
                return
        except FileNotFoundError:
            continue
    raise RuntimeError("could not install the training dependencies")


def prefer_site_of(anchor: str, shadowed: tuple[str, ...]) -> str:
    """Put the folder holding `anchor` first on the path and forget stale copies of `shadowed`.

    molab also ships its own packages in /usr/local, and those can win over the versions just
    installed, which breaks transformers at import time.
    """
    for name in list(sys.modules):
        if name.split(".")[0] in shadowed:
            del sys.modules[name]
    importlib.invalidate_caches()
    spec = importlib.util.find_spec(anchor)
    if spec is None or not spec.origin:
        raise RuntimeError(f"{anchor} is not installed")
    site_folder = str(Path(spec.origin).parents[1])
    if site_folder in sys.path:
        sys.path.remove(site_folder)
    sys.path.insert(0, site_folder)
    importlib.invalidate_caches()
    return site_folder


def check_text_stack() -> None:
    site_folder = prefer_site_of("transformers", ("huggingface_hub", "transformers", "torchvision"))
    import huggingface_hub
    import torchvision
    import transformers
    from transformers import M2M100ForConditionalGeneration, MBartForConditionalGeneration, XLMRobertaModel  # noqa: F401

    print("huggingface_hub", huggingface_hub.__version__, huggingface_hub.__file__, flush=True)
    print("transformers", transformers.__version__, "torchvision", torchvision.__version__, flush=True)
    if not huggingface_hub.__file__.startswith(site_folder):
        raise RuntimeError(f"huggingface_hub loaded from {huggingface_hub.__file__}, expected {site_folder}")


def source_group(path: str) -> str:
    return CLIP_SUFFIX.sub("", os.path.basename(path))


def split_of(group: str) -> str:
    bucket = int(hashlib.sha1(group.encode("utf-8")).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def split_rows(paths):
    import numpy as np

    groups = [source_group(path) for path in paths]
    names, group_ids = np.unique(np.asarray(groups), return_inverse=True)
    by_name = np.asarray([split_of(str(name)) for name in names])
    return group_ids, by_name[group_ids]


def sentences(caption: str) -> list[str]:
    return [part for part in SENTENCE_BREAK.split(caption.strip()) if part]


def first_sentence(caption: str) -> str:
    parts = sentences(caption)
    return parts[0] if parts else caption


def random_span(caption: str, rng) -> str:
    parts = sentences(caption)
    if len(parts) <= 2:
        return caption
    start = int(rng.integers(0, len(parts) - 1))
    return " ".join(parts[start:start + 2])


def build_head(dimension: int, hidden: int = 4096, dropout: float = 0.1):
    import torch
    from torch import nn

    class QueryHead(nn.Module):
        """A linear map plus a learned correction, so training starts near the ridge baseline."""

        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(dimension, dimension)
            self.correction = None if hidden == 0 else nn.Sequential(
                nn.Linear(dimension, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, dimension),
            )

        def forward(self, text):
            output = self.linear(text)
            if self.correction is not None:
                output = output + self.correction(text)
            return torch.nn.functional.normalize(output, dim=-1)

    return QueryHead()


def contrastive_loss(text, video, scale, groups):
    """Symmetric InfoNCE; other clips cut from the same video are not treated as negatives."""
    import torch
    from torch.nn.functional import cross_entropy

    logits = scale * (text @ video.T)
    same_source = groups[:, None] == groups[None, :]
    same_source.fill_diagonal_(False)
    logits = logits.masked_fill(same_source, -1e4)
    targets = torch.arange(len(text), device=text.device)
    return (cross_entropy(logits, targets) + cross_entropy(logits.T, targets)) / 2


def ranks_of(queries, gallery, targets, batch: int = 2048):
    """1-based rank of each target. Ties count against the target, so a constant model cannot win."""
    import torch

    output = []
    for start in range(0, len(queries), batch):
        scores = queries[start:start + batch] @ gallery.T
        own = scores.gather(1, targets[start:start + batch].unsqueeze(1))
        output.append((scores >= own).sum(1))
    return torch.cat(output)


def summarize(ranks, seed: int = 7, resamples: int = 1000) -> dict:
    import numpy as np

    values = ranks.detach().cpu().numpy()
    result = {f"recall_at_{k}": round(float((values <= k).mean()), 4) for k in (1, 5, 10, 100)}
    result["mrr"] = round(float((1 / values).mean()), 4)
    result["median_rank"] = int(np.median(values))
    rng = np.random.default_rng(seed)
    hits = (values <= 10).astype(np.float32)
    means = [float(hits[rng.integers(0, len(hits), len(hits))].mean()) for _ in range(resamples)]
    result["recall_at_10_ci95"] = [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]
    result["queries"] = len(values)
    return result


def fit_ridge(features, targets, penalty: float, batch: int = 65536):
    import torch

    dimension = features.shape[1]
    device = features.device
    covariance = torch.zeros(dimension, dimension, dtype=torch.float64, device=device)
    cross = torch.zeros(dimension, targets.shape[1], dtype=torch.float64, device=device)
    for start in range(0, len(features), batch):
        x, y = features[start:start + batch].double(), targets[start:start + batch].double()
        covariance += x.T @ x
        cross += x.T @ y
    covariance += penalty * torch.eye(dimension, dtype=torch.float64, device=device)
    return torch.linalg.solve(covariance, cross).float()


def apply_linear(features, weights):
    import torch

    return torch.nn.functional.normalize(features @ weights, dim=-1)


def choose_ridge(views, video, train, val, penalties=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3)):
    import torch

    features = torch.cat([views[name][train] for name in VIEWS])
    targets = video[train].repeat(len(VIEWS), 1)
    targets_val = torch.arange(len(val), device=video.device)
    best = None
    for penalty in penalties:
        weights = fit_ridge(features, targets, penalty)
        score = summarize(ranks_of(apply_linear(views["first"][val], weights), video[val], targets_val), resamples=1)["recall_at_10"]
        print(f"ridge penalty={penalty} val R@10={score}", flush=True)
        if best is None or score > best[0]:
            best = (score, penalty, weights)
    return best[2], best[1]


def train_head(views, video, groups, train, val, epochs=60, batch=16384, lr=1e-3, hidden=4096, patience=8, seed=7, log=print, val_views=("first",), log_every=1, view_weights=None, consistency=0.0, val_lookup=None):
    import copy
    import math

    import torch

    torch.manual_seed(seed)
    device = video.device
    head = build_head(video.shape[1], hidden).to(device)
    log_scale = torch.nn.Parameter(torch.tensor(math.log(1 / 0.07), device=device))
    optimizer = torch.optim.AdamW([*head.parameters(), log_scale], lr=lr, weight_decay=1e-4)
    steps = max(1, epochs * (len(train) // batch or 1))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    names = list(views)
    probabilities = None if view_weights is None else torch.tensor([view_weights[name] for name in names], device=device, dtype=torch.float32)
    val_source = val_lookup if val_lookup is not None else views
    targets_val = torch.arange(len(val), device=device)
    best_score, best_state, best_epoch, history = -1.0, None, -1, []
    for epoch in range(epochs):
        head.train()
        order = train[torch.randperm(len(train), device=device)]
        total = 0.0
        batches = 0
        for start in range(0, max(len(order) - batch + 1, 1), batch):
            index = order[start:start + batch]
            if probabilities is None:
                pick = torch.randint(len(names), (len(index),), device=device)
            else:
                pick = torch.multinomial(probabilities, len(index), replacement=True)
            query = torch.zeros(len(index), video.shape[1], device=device)
            for position, name in enumerate(names):
                chosen = pick == position
                query[chosen] = views[name][index[chosen]]
            loss = contrastive_loss(head(query), video[index], log_scale.exp().clamp(max=100.0), groups[index])
            if consistency > 0:
                agreement = (head(views["first"][index]) * head(views["vi"][index])).sum(1)
                loss = loss + consistency * (1 - agreement).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
            batches += 1
        head.eval()
        with torch.no_grad():
            scores = [summarize(ranks_of(head(val_source[name][val]), video[val], targets_val), resamples=1)["recall_at_10"] for name in val_views]
            score = round(sum(scores) / len(scores), 4)
        history.append({"epoch": epoch, "loss": round(total / max(batches, 1), 4), "val_recall_at_10": score})
        if epoch % log_every == 0:
            log(f"epoch {epoch} loss {total / max(batches, 1):.4f} val R@10 {score}", flush=True)
        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(head.state_dict())
        elif epoch - best_epoch >= patience:
            break
    head.load_state_dict(best_state)
    head.eval()
    return head, log_scale.exp().item(), history


def load_features(token: str, folder: str):
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = snapshot_download(REPO, repo_type="dataset", allow_patterns=["features/*"], local_dir=folder, token=token)
    captions, paths, vectors, usable = [], [], [], []
    files = sorted(Path(root, "features").glob("*.parquet"))
    for file in files:
        table = pq.read_table(file, columns=["caption", "video_path", "embedding"])
        captions += table["caption"].to_pylist()
        paths += table["video_path"].to_pylist()
        chunk_vectors, chunk_usable = dense_vectors(table["embedding"].chunks)
        vectors.append(chunk_vectors)
        usable.append(chunk_usable)
    if len(captions) != EXPECTED_ROWS:
        raise RuntimeError(f"loaded {len(captions)} rows, expected {EXPECTED_ROWS}")
    return select_usable(captions, paths, np.concatenate(vectors), np.concatenate(usable))


def dense_vectors(chunks):
    """Return one vector per row with a usable mask. Arrow's flatten() silently skips null rows."""
    import numpy as np

    vectors, usable = [], []
    for chunk in chunks:
        dimension = chunk.type.list_size
        present = np.asarray(chunk.is_valid().to_pylist(), dtype=bool)
        dense = np.zeros((len(chunk), dimension), dtype=np.float32)
        dense[present] = chunk.flatten().to_numpy().reshape(-1, dimension)
        vectors.append(dense)
        usable.append(present & np.isfinite(dense).all(axis=1) & (np.abs(dense).sum(axis=1) > 0))
    return np.concatenate(vectors), np.concatenate(usable)


def select_usable(captions, paths, vectors, usable):
    import numpy as np

    keep = usable & np.asarray([bool(caption) for caption in captions], dtype=bool)
    dropped = int((~keep).sum())
    print(f"dropped {dropped} rows with a missing vector or caption", flush=True)
    if dropped > MAX_DROPPED_ROWS:
        raise RuntimeError(f"{dropped} unusable rows is more than the {MAX_DROPPED_ROWS} allowed")
    rows = np.flatnonzero(keep)
    return [captions[row] for row in rows], [paths[row] for row in rows], vectors[rows]


class TextEncoder:
    def __init__(self, device: str) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
        self.model = AutoModel.from_pretrained(TEXT_MODEL).to(device).eval().half()
        self.device = device

    def __call__(self, texts, batch: int = 768):
        import numpy as np
        import torch

        order = np.argsort([len(text) for text in texts])
        output = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        started = time.time()
        with torch.no_grad():
            for position in range(0, len(texts), batch):
                chosen = order[position:position + batch]
                tokens = self.tokenizer([texts[i] for i in chosen], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
                cls = self.model(**tokens).last_hidden_state[:, 0]
                output[chosen] = torch.nn.functional.normalize(cls, dim=-1).float().cpu().numpy()
                if position % (batch * 100) == 0:
                    print(f"encoded {position}/{len(texts)} in {time.time() - started:.0f}s", flush=True)
        return output


def cached_views(api, token, captions, encoder, folder):
    import numpy as np
    from huggingface_hub import hf_hub_download

    existing = set(api.list_repo_files(REPO, repo_type="dataset"))
    rng = np.random.default_rng(7)
    build = {
        "full": lambda: captions,
        "first": lambda: [first_sentence(caption) for caption in captions],
        "span": lambda: [random_span(caption, rng) for caption in captions],
    }
    views = {}
    for name in VIEWS:
        target = f"{TEXT_CACHE}/{name}.npy"
        texts = build[name]() if target not in existing else None
        if target in existing:
            views[name] = np.load(hf_hub_download(REPO, target, repo_type="dataset", token=token, local_dir=folder))
        else:
            views[name] = encoder(texts)
            local = Path(folder) / f"{name}.npy"
            np.save(local, views[name])
            api.upload_file(path_or_fileobj=str(local), path_in_repo=target, repo_id=REPO, repo_type="dataset")
        if len(views[name]) != len(captions):
            raise RuntimeError(f"cached view {name} has {len(views[name])} rows")
        print(f"view {name} ready", flush=True)
    return views


def load_nllb(device):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TRANSLATOR, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATOR).to(device).eval().half()
    return tokenizer, model, tokenizer.convert_tokens_to_ids("vie_Latn")


def nllb_generate(tokenizer, model, bos, texts, device):
    import torch

    tokens = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(**tokens, forced_bos_token_id=bos, max_length=128, num_beams=1)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def translate_to_vietnamese(texts, device, batch: int = 96):
    import torch

    tokenizer, model, bos = load_nllb(device)
    output = []
    for start in range(0, len(texts), batch):
        output += nllb_generate(tokenizer, model, bos, texts[start:start + batch], device)
    del model
    torch.cuda.empty_cache()
    return output


def load_vinai(device):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(EVAL_TRANSLATOR, src_lang="en_XX")
    model = AutoModelForSeq2SeqLM.from_pretrained(EVAL_TRANSLATOR).to(device).eval().half()
    return tokenizer, model, tokenizer.convert_tokens_to_ids("vi_VN")


def vinai_generate(tokenizer, model, start_token, texts, device, beams: int = 4):
    import torch

    tokens = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(**tokens, decoder_start_token_id=start_token, num_beams=beams, early_stopping=beams > 1, max_length=128)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def vinai_translate(texts, device, batch: int = 64):
    """A second translator from another model family, kept out of training so evaluation stays independent."""
    import torch

    tokenizer, model, start_token = load_vinai(device)
    output = []
    for start in range(0, len(texts), batch):
        output += vinai_generate(tokenizer, model, start_token, texts[start:start + batch], device)
    del model
    torch.cuda.empty_cache()
    return output


def cached_vietnamese(api, rows, english, translate, folder, download, part_size: int = 100_000, batch: int = 512, cache: str = VI_CACHE):
    """Translate in resumable parts, longest texts last, so a lost session only repeats one part."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    existing = set(api.list_repo_files(REPO, repo_type="dataset"))
    order = np.argsort([len(text) for text in english], kind="stable")
    output = [None] * len(english)
    started = time.time()
    for part, begin in enumerate(range(0, len(order), part_size)):
        chosen = order[begin:begin + part_size]
        name = f"{cache}/part-{part:05d}.parquet"
        if name in existing:
            table = pq.read_table(download(name))
            if table["row"].to_pylist() != rows[chosen].tolist():
                raise RuntimeError(f"{name} does not match the current row order")
            translated = table["vi"].to_pylist()
        else:
            translated = []
            for start in range(0, len(chosen), batch):
                translated += translate([english[index] for index in chosen[start:start + batch]])
            local = Path(folder) / f"vi-{part}.parquet"
            pq.write_table(pa.table({"row": rows[chosen].tolist(), "vi": translated}), local)
            api.upload_file(path_or_fileobj=str(local), path_in_repo=name, repo_id=REPO, repo_type="dataset")
        for index, text in zip(chosen, translated):
            output[index] = text
        print(f"translated part {part} {min(begin + part_size, len(order))}/{len(order)} in {time.time() - started:.0f}s", flush=True)
    if any(text is None for text in output):
        raise RuntimeError("some rows were not translated")
    return output


def fresh_test_rows(splits, count: int = 20000, used_count: int = 20000):
    """Query rows stage 2 never looked at. Most of the test split stays reserved for later stages."""
    import numpy as np

    test = np.flatnonzero(splits == "test")
    used = np.random.default_rng(11).choice(test, used_count, replace=False)
    remaining = np.setdiff1d(test, used)
    return np.sort(np.random.default_rng(12).choice(remaining, count, replace=False))


def nearest_train_similarity(query, video, train_rows, batch: int = 512):
    import torch

    gallery = video[train_rows]
    return torch.cat([(query[start:start + batch] @ gallery.T).max(1).values for start in range(0, len(query), batch)])


def short(summary: dict) -> dict:
    return {key: summary[key] for key in ("recall_at_1", "recall_at_10", "recall_at_10_ci95", "median_rank", "queries")}


def leakage_audit(captions, splits, video, device, sample: int = 2000) -> dict:
    import numpy as np
    import torch

    train_captions = {caption for caption, split in zip(captions, splits) if split == "train"}
    test_rows = np.flatnonzero(splits == "test")
    exact = sum(captions[row] in train_captions for row in test_rows)
    chosen = np.random.default_rng(7).choice(test_rows, min(sample, len(test_rows)), replace=False)
    train_rows = torch.as_tensor(np.flatnonzero(splits == "train"), device=device)
    query = video[torch.as_tensor(chosen, device=device)]
    gallery = video[train_rows]
    nearest = torch.cat([(query[start:start + 512] @ gallery.T).max(1).values for start in range(0, len(query), 512)])
    return {
        "test_captions_also_in_train": round(exact / len(test_rows), 5),
        "test_clips_nearly_identical_to_a_train_clip": round(float((nearest > 0.98).float().mean()), 4),
    }


def caption_identity_check(views, video, sample: int = 2000) -> dict:
    import numpy as np

    mean_cosine = float((views["full"][:200000] * video[:200000]).sum(1).mean())
    first, second = views["full"][:sample], video[:sample]
    upper = np.triu_indices(sample, 1)
    rsa = float(np.corrcoef((first @ first.T)[upper], (second @ second.T)[upper])[0, 1])
    return {"mean_cosine": round(mean_cosine, 4), "rsa": round(rsa, 4)}


def cached_encoding(api, name, texts, encoder, folder, download):
    import numpy as np

    if name in set(api.list_repo_files(REPO, repo_type="dataset")):
        encoded = np.load(download(name))
    else:
        encoded = encoder(texts)
        local = Path(folder) / Path(name).name
        np.save(local, encoded)
        api.upload_file(path_or_fileobj=str(local), path_in_repo=name, repo_id=REPO, repo_type="dataset")
    if len(encoded) != len(texts):
        raise RuntimeError(f"{name} has {len(encoded)} rows, expected {len(texts)}")
    return encoded


def load_bilingual(api, token, encoder, work, device, download) -> dict:
    import numpy as np
    import torch

    captions, paths, vectors = load_features(token, work)
    group_ids, splits = split_rows(paths)
    arrays = cached_views(api, token, captions, encoder, work)
    firsts = [first_sentence(caption) for caption in captions]
    trainval = np.flatnonzero(splits != "test")
    english = [firsts[row] for row in trainval]
    tokenizer, nllb, bos = load_nllb(device)
    vietnamese = cached_vietnamese(api, trainval, english, lambda texts: nllb_generate(tokenizer, nllb, bos, texts, device), work, download)
    del nllb
    torch.cuda.empty_cache()
    encoded_vi = cached_encoding(api, VI_VECTORS, vietnamese, encoder, work, download)
    full_vi = np.zeros_like(arrays["first"])
    full_vi[trainval] = encoded_vi
    return {
        "captions": captions, "firsts": firsts, "group_ids": group_ids, "splits": splits, "vectors": vectors,
        "arrays": arrays, "english": english, "vietnamese": vietnamese, "full_vi": full_vi,
    }


def third_test_rows(splits, count: int = 5000, used_count: int = 20000, second_count: int = 20000):
    """Rows that neither stage 2 nor stage 2b used as queries."""
    import numpy as np

    test = np.flatnonzero(splits == "test")
    used = np.random.default_rng(11).choice(test, used_count, replace=False)
    remaining = np.setdiff1d(test, used)
    second = np.random.default_rng(12).choice(remaining, second_count, replace=False)
    left = np.setdiff1d(remaining, second)
    return np.sort(np.random.default_rng(14).choice(left, count, replace=False))


def run_stage2(token: str) -> None:
    if not token.startswith("hf_"):
        print("Paste a Hugging Face token into the box above.")
        return
    os.environ["HF_TOKEN"] = token
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    ensure_packages()
    check_text_stack()
    import numpy as np
    import torch
    from huggingface_hub import HfApi

    if not torch.cuda.is_available():
        raise RuntimeError("Turn on the GPU in the notebook specs first.")
    device, started = "cuda", time.time()
    api = HfApi(token=token)
    encoder = TextEncoder(device)
    print("preflight encoder", encoder(["một người đàn ông đội nón lá"]).shape, flush=True)
    print("preflight translation", translate_to_vietnamese(["A dog runs on the beach."], device), flush=True)
    work = tempfile.mkdtemp(prefix="openvid-")
    captions, paths, vectors = load_features(token, work)
    group_ids, splits = split_rows(paths)
    print({name: int((splits == name).sum()) for name in ("train", "val", "test")}, "source videos", int(group_ids.max()) + 1, flush=True)
    arrays = cached_views(api, token, captions, encoder, work)
    report = {"caption_identity_check": caption_identity_check(arrays, vectors)}
    print("caption identity", report["caption_identity_check"], flush=True)
    if report["caption_identity_check"]["mean_cosine"] > 0.9:
        raise RuntimeError("The dataset vectors are BGE-M3 caption vectors, so a trained head would be meaningless.")
    video = torch.as_tensor(vectors, device=device)
    views = {name: torch.as_tensor(values, device=device) for name, values in arrays.items()}
    groups = torch.as_tensor(group_ids, device=device)
    index = {name: torch.as_tensor(np.flatnonzero(splits == name), device=device) for name in ("train", "val", "test")}
    report["splits"] = {name: len(rows) for name, rows in index.items()}
    report["leakage_audit"] = leakage_audit(captions, splits, video, device)
    print("leakage", report["leakage_audit"], flush=True)
    ridge, penalty = choose_ridge(views, video, index["train"], index["val"])
    report["ridge_penalty"] = penalty
    head, scale, history = train_head(views, video, groups, index["train"], index["val"])
    report["training_history"] = history[-5:]
    report["temperature"] = round(1 / scale, 5)
    rng = np.random.default_rng(11)
    chosen = np.sort(rng.choice(np.flatnonzero(splits == "test"), 20000, replace=False))
    rows = torch.as_tensor(chosen, device=device)
    systems = {"linear_ridge": lambda q: apply_linear(q, ridge), "trained_head": head}
    report["gallery_clips"] = len(video)
    report["test_full_gallery"] = {}
    with torch.no_grad():
        for name, system in systems.items():
            report["test_full_gallery"][name] = {view: summarize(ranks_of(system(views[view][rows]), video, rows)) for view in ("first", "full")}
    print(json.dumps(report["test_full_gallery"]), flush=True)
    subset = chosen[:5000]
    english = [first_sentence(captions[row]) for row in subset]
    vietnamese = translate_to_vietnamese(english, device)
    report["translation_samples"] = [{"en": en[:140], "vi": vi[:140]} for en, vi in zip(english[:6], vietnamese[:6])]
    encoded = {"en": torch.as_tensor(encoder(english), device=device), "vi": torch.as_tensor(encoder(vietnamese), device=device)}
    targets = torch.as_tensor(subset, device=device)
    with torch.no_grad():
        report["language_test_5000_queries"] = {
            name: {language: summarize(ranks_of(system(query), video, targets)) for language, query in encoded.items()}
            for name, system in systems.items()
        }
    language = report["language_test_5000_queries"]["trained_head"]
    report["goal_vi_over_en_recall_at_10"] = round(language["vi"]["recall_at_10"] / language["en"]["recall_at_10"], 4)
    report["minutes"] = round((time.time() - started) / 60, 1)
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "query_head.pt"
        torch.save({"state_dict": head.state_dict(), "text_model": TEXT_MODEL, "scale": scale, "hidden": 4096}, model)
        api.upload_file(path_or_fileobj=str(model), path_in_repo="models/query_head.pt", repo_id=REPO, repo_type="dataset")
        path = Path(folder) / "stage2_metrics.json"
        path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        api.upload_file(path_or_fileobj=str(path), path_in_repo="reports/stage2_metrics.json", repo_id=REPO, repo_type="dataset")
    print("=== RESULT ===", flush=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print("STAGE 2 DONE", flush=True)


def run_stage2b(token: str) -> None:
    if not token.startswith("hf_"):
        print("Paste a Hugging Face token into the box above.")
        return
    os.environ["HF_TOKEN"] = token
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    ensure_packages()
    check_text_stack()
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
    print("preflight NLLB", translate_to_vietnamese(["A dog runs on the beach."], device), flush=True)
    print("preflight VinAI", vinai_translate(["A dog runs on the beach."], device), flush=True)
    data = load_bilingual(api, token, encoder, work, device, download)
    captions, firsts, group_ids, splits, vectors, arrays = (data[key] for key in ("captions", "firsts", "group_ids", "splits", "vectors", "arrays"))
    english, vietnamese, full_vi = data["english"], data["vietnamese"], data["full_vi"]
    video = torch.as_tensor(vectors, device=device)
    views = {name: torch.as_tensor(values, device=device) for name, values in arrays.items()}
    views["vi"] = torch.as_tensor(full_vi, device=device)
    groups = torch.as_tensor(group_ids, device=device)
    index = {name: torch.as_tensor(np.flatnonzero(splits == name), device=device) for name in ("train", "val")}
    english_views = {name: views[name] for name in VIEWS}
    report = {"gallery_clips": len(video), "translation_samples": [{"en": en[:120], "vi": vi[:120]} for en, vi in list(zip(english, vietnamese))[::140000]]}
    ridge, report["ridge_penalty"] = choose_ridge(views, video, index["train"], index["val"])
    plans = {
        "linear_infonce_en": (english_views, 0, ("first",)),
        "mlp_en": (english_views, 4096, ("first",)),
        "linear_infonce_en_vi": (views, 0, ("first", "vi")),
        "mlp_en_vi": (views, 4096, ("first", "vi")),
    }
    systems = {"ridge_en": lambda query: apply_linear(query, ridge)}
    report["best_validation"] = {}
    for name, (train_views, hidden, val_views) in plans.items():
        print("TRAINING", name, flush=True)
        head, scale, history = train_head(train_views, video, groups, index["train"], index["val"], hidden=hidden, val_views=val_views, log_every=10)
        systems[name] = head
        report["best_validation"][name] = max(item["val_recall_at_10"] for item in history)
        checkpoint = Path(work) / f"{name}.pt"
        torch.save({"state_dict": head.state_dict(), "text_model": TEXT_MODEL, "scale": scale, "hidden": hidden}, checkpoint)
        api.upload_file(path_or_fileobj=str(checkpoint), path_in_repo=f"models/{name}.pt", repo_id=REPO, repo_type="dataset")
    test = fresh_test_rows(splits)
    rows = torch.as_tensor(test, device=device)
    train_rows = index["train"]
    nearest = nearest_train_similarity(video[rows], video, train_rows)
    clean = nearest <= 0.98
    report["fresh_test_near_duplicate_share"] = round(float((~clean).float().mean()), 4)
    report["english_fresh_test"] = {}
    with torch.no_grad():
        for name, system in systems.items():
            ranks = ranks_of(system(views["first"][rows]), video, rows)
            report["english_fresh_test"][name] = {
                "first_sentence": short(summarize(ranks)),
                "first_sentence_without_near_duplicates": short(summarize(ranks[clean])),
                "full_caption": short(summarize(ranks_of(system(views["full"][rows]), video, rows))),
            }
    print(json.dumps(report["english_fresh_test"]), flush=True)
    subset = np.random.default_rng(13).permutation(test)[:5000]
    source = [firsts[row] for row in subset]
    independent, same_translator = vinai_translate(source, device), translate_to_vietnamese(source, device)
    report["independent_translation_samples"] = [{"en": en[:120], "vi": vi[:120]} for en, vi in zip(source[:6], independent[:6])]
    queries = {
        "en": torch.as_tensor(encoder(source), device=device),
        "vi_independent_translator": torch.as_tensor(encoder(independent), device=device),
        "vi_training_translator": torch.as_tensor(encoder(same_translator), device=device),
    }
    report["bge_en_vi_mean_cosine"] = round(float((queries["en"] * queries["vi_independent_translator"]).sum(1).mean()), 4)
    targets = torch.as_tensor(subset, device=device)
    report["language_test_5000_queries"] = {}
    with torch.no_grad():
        for name, system in systems.items():
            report["language_test_5000_queries"][name] = {language: short(summarize(ranks_of(system(query), video, targets))) for language, query in queries.items()}
    language = report["language_test_5000_queries"]["mlp_en_vi"]
    report["goal_vi_over_en_recall_at_10"] = round(language["vi_independent_translator"]["recall_at_10"] / language["en"]["recall_at_10"], 4)
    report["minutes"] = round((time.time() - started) / 60, 1)
    path = Path(work) / "stage2b_metrics.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(path), path_in_repo="reports/stage2b_metrics.json", repo_id=REPO, repo_type="dataset")
    print("=== RESULT ===", flush=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print("STAGE 2B DONE", flush=True)


def run_stage2c(token: str) -> None:
    if not token.startswith("hf_"):
        print("Paste a Hugging Face token into the box above.")
        return
    os.environ["HF_TOKEN"] = token
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    ensure_packages()
    check_text_stack()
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
    data = load_bilingual(api, token, encoder, work, device, download)
    firsts, splits = data["firsts"], data["splits"]
    val_rows = np.flatnonzero(splits == "val")
    val_english = [firsts[row] for row in val_rows]
    vinai_tokenizer, vinai_model, start_token = load_vinai(device)
    val_vi = cached_vietnamese(
        api, val_rows, val_english, lambda texts: vinai_generate(vinai_tokenizer, vinai_model, start_token, texts, device, beams=1),
        work, download, batch=256, cache="vi/vinai-first-val",
    )
    del vinai_model
    torch.cuda.empty_cache()
    full_val_vi = np.zeros_like(data["full_vi"])
    full_val_vi[val_rows] = cached_encoding(api, "text/bge-m3-256/vi_vinai_val.npy", val_vi, encoder, work, download)
    video = torch.as_tensor(data["vectors"], device=device)
    views = {name: torch.as_tensor(values, device=device) for name, values in data["arrays"].items()}
    views["vi"] = torch.as_tensor(data["full_vi"], device=device)
    groups = torch.as_tensor(data["group_ids"], device=device)
    train = torch.as_tensor(np.flatnonzero(splits == "train"), device=device)
    val = torch.as_tensor(val_rows, device=device)
    val_lookup = {"first": views["first"], "vi_independent": torch.as_tensor(full_val_vi, device=device)}
    heavy = {"full": 1 / 6, "first": 1 / 6, "span": 1 / 6, "vi": 1 / 2}
    candidates = {
        "uniform_views": {"view_weights": None, "consistency": 0.0},
        "half_vietnamese": {"view_weights": heavy, "consistency": 0.0},
        "half_vietnamese_consistency_1": {"view_weights": heavy, "consistency": 1.0},
        "half_vietnamese_consistency_5": {"view_weights": heavy, "consistency": 5.0},
    }
    trained, report = {}, {"candidates_tried": len(candidates), "validation": {}}
    for name, options in candidates.items():
        print("TRAINING", name, flush=True)
        head, scale, history = train_head(views, video, groups, train, val, val_views=("first", "vi_independent"), val_lookup=val_lookup, log_every=10, **options)
        trained[name] = (head, scale)
        with torch.no_grad():
            targets = torch.arange(len(val), device=device)
            scores = {key: summarize(ranks_of(head(values[val]), video[val], targets), resamples=1)["recall_at_10"] for key, values in val_lookup.items()}
        report["validation"][name] = {**scores, "mean": round(sum(scores.values()) / 2, 4), "epochs": len(history)}
        print(name, report["validation"][name], flush=True)
    selected = max(report["validation"], key=lambda name: report["validation"][name]["mean"])
    report["selected_on_validation"] = selected
    head, scale = trained[selected]
    checkpoint = Path(work) / "query_head_vi.pt"
    torch.save({"state_dict": head.state_dict(), "text_model": TEXT_MODEL, "scale": scale, "hidden": 4096, "options": candidates[selected]}, checkpoint)
    api.upload_file(path_or_fileobj=str(checkpoint), path_in_repo="models/query_head_vi.pt", repo_id=REPO, repo_type="dataset")
    test = third_test_rows(splits)
    source = [firsts[row] for row in test]
    independent = vinai_translate(source, device)
    same_translator = translate_to_vietnamese(source, device)
    queries = {
        "en": torch.as_tensor(encoder(source), device=device),
        "vi_independent_translator": torch.as_tensor(encoder(independent), device=device),
        "vi_training_translator": torch.as_tensor(encoder(same_translator), device=device),
    }
    targets = torch.as_tensor(test, device=device)
    report["unused_test_5000_queries"] = {}
    with torch.no_grad():
        for name in dict.fromkeys(("uniform_views", selected)):
            system = trained[name][0]
            report["unused_test_5000_queries"][name] = {language: short(summarize(ranks_of(system(query), video, targets))) for language, query in queries.items()}
    chosen = report["unused_test_5000_queries"][selected]
    report["goal_vi_over_en_recall_at_10"] = round(chosen["vi_independent_translator"]["recall_at_10"] / chosen["en"]["recall_at_10"], 4)
    report["minutes"] = round((time.time() - started) / 60, 1)
    path = Path(work) / "stage2c_metrics.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(path), path_in_repo="reports/stage2c_metrics.json", repo_id=REPO, repo_type="dataset")
    print("=== RESULT ===", flush=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print("STAGE 2C DONE", flush=True)
