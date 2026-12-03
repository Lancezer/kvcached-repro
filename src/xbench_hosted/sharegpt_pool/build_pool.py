import gzip
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from transformers import AutoTokenizer, __version__ as transformers_version

SOURCE_REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
SOURCE_SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
SEED = 20261212
OUTPUT_TOKENS = 1024
CONTEXT_LIMIT = 8192
SERVICE_TOTAL_LIMIT = 8190
MAX_INPUT = min(CONTEXT_LIMIT, SERVICE_TOTAL_LIMIT) - OUTPUT_TOKENS
MODELS = {
    "Qwen/Qwen3-30B-A3B": {"enable_thinking": False},
    "zai-org/GLM-4.7-Flash": {"enable_thinking": False},
    "deepseek-ai/DeepSeek-V2-Lite-Chat": {},
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_row(stream, row):
    stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def restore(fragments):
    messages = []
    overlap_count = 0
    for offset, fragment in sorted(fragments, key=lambda part: part[0]):
        if offset > len(messages):
            return None, "missing_start" if not messages else "gap", 0
        overlap = min(len(messages) - offset, len(fragment))
        if messages[offset:offset + overlap] != fragment[:overlap]:
            return None, "conflict", 0
        overlap_count += overlap
        messages.extend(fragment[overlap:])
    return messages, None, overlap_count


def turns(messages, counts):
    history = []
    for offset in range(0, len(messages) - 1, 2):
        user, assistant = messages[offset:offset + 2]
        if (user[0], assistant[0]) != ("human", "gpt"):
            counts["prefix_truncated_role"] += 1
            break
        if any(not isinstance(value, str) or not value.strip() for value in (user[1], assistant[1])):
            counts["prefix_truncated_blank"] += 1
            break
        question = {"role": "user", "content": user[1]}
        yield history[-4:] + [question], assistant[1]
        history.extend([question, {"role": "assistant", "content": assistant[1]}])
    else:
        counts["prefix_unpaired_tail"] += len(messages) % 2


def percentile(ordered, fraction):
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def build(source, model_root, output):
    if sha256(source) != SOURCE_SHA256:
        raise ValueError("ShareGPT SHA-256 mismatch")
    counts = Counter()
    groups = defaultdict(list)
    with source.open(encoding="utf-8") as stream:
        for row in json.load(stream):
            conversation, offset = row["id"].rsplit("_", 1)
            groups[conversation].append((
                int(offset), [(m.get("from"), m.get("value")) for m in row["conversations"]],
            ))
            counts["source_fragments"] += 1
    counts["source_conversations"] = len(groups)

    tokenizers = {}
    assets = {}
    for model, options in MODELS.items():
        directory = model_root / model
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        tokenizers[model] = tokenizer
        files = {
            path.name: sha256(path) for path in sorted(directory.iterdir())
            if path.is_file() and (
                path.name.startswith(("tokeniz", "configuration"))
                or path.name in {"config.json", "chat_template.jinja", "merges.txt", "vocab.json",
                                 "special_tokens_map.json", "added_tokens.json", "spiece.model"}
            )
        }
        assets[model] = {
            "path": str(directory), "files": files, "template_kwargs": options,
            "template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        }

    output.mkdir()
    names = {model: model.rsplit("/", 1)[1] for model in MODELS}
    lengths = {model: [] for model in MODELS}
    history_counts = Counter()
    rng = random.Random(SEED)
    ids = sorted(groups)
    print(f"Loaded {counts['source_fragments']} fragments across {len(ids)} conversations", flush=True)
    with ExitStack() as stack:
        pools = {m: stack.enter_context((output / f"{name}.jsonl").open("xb")) for m, name in names.items()}
        raw = stack.enter_context((output / "provenance.jsonl.gz").open("xb"))
        provenance = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=3))
        for start in range(0, len(ids), 64):
            candidates = []
            for conversation in ids[start:start + 64]:
                messages, error, overlaps = restore(groups.pop(conversation))
                if error:
                    counts[f"rejected_{error}"] += 1
                    continue
                counts["overlap_messages_deduplicated"] += overlaps
                candidates_before = len(candidates)
                for index, (messages, reference) in enumerate(turns(messages, counts)):
                    candidates.append((conversation, index, messages, reference))
                counts["rejected_no_complete_turn"] += len(candidates) == candidates_before
            if not candidates:
                continue
            counts["candidate_turns"] += len(candidates)
            messages = [row[2] for row in candidates]
            common = set(range(len(candidates)))
            prepared = {}
            for model, tokenizer in tokenizers.items():
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **MODELS[model]
                )
                token_ids = tokenizer(
                    rendered, add_special_tokens=False, truncation=True, max_length=MAX_INPUT + 1
                ).input_ids
                legal = {i for i, tokens in enumerate(token_ids) if 0 < len(tokens) <= MAX_INPUT}
                counts[f"length_rejected:{model}"] += len(candidates) - len(legal)
                common.intersection_update(legal)
                prepared[model] = rendered, token_ids

            counts["eligible_turns"] += len(common)
            by_conversation = defaultdict(list)
            for index in sorted(common):
                by_conversation[candidates[index][0]].append(index)
            counts["rejected_no_common_length"] += len({row[0] for row in candidates}) - len(by_conversation)
            for choices in by_conversation.values():
                index = rng.choice(choices)
                conversation, turn, messages, reference = candidates[index]
                prompt_id = f"{conversation}:{turn}"
                history_counts[(len(messages) - 1) // 2] += 1
                rendered_prompts = {}
                for model, (rendered, token_ids) in prepared.items():
                    tokens = token_ids[index]
                    lengths[model].append((len(tokens), prompt_id))
                    write_row(pools[model], {"prompt_id": prompt_id, "input_ids": tokens})
                    rendered_prompts[model] = {"text": rendered[index], "input_tokens": len(tokens)}
                write_row(provenance, {
                    "prompt_id": prompt_id, "conversation_id": conversation, "turn_index": turn,
                    "messages": messages, "reference_answer": reference, "models": rendered_prompts,
                })
                counts["frozen_prompts"] += 1
            if start % 4096 == 0 or start + 64 >= len(ids):
                print(f"Processed {min(start + 64, len(ids))}/{len(ids)} conversations", flush=True)

    rejected = sum(n for key, n in counts.items() if key.startswith("rejected_"))
    if not counts["frozen_prompts"] or rejected + counts["frozen_prompts"] != len(ids):
        raise ValueError("inconsistent conversation counts")
    warmup = []
    summary = {}
    for model, entries in lengths.items():
        entries.sort()
        ordered = [length for length, _ in entries]
        summary[model] = {
            "min": ordered[0], "max": ordered[-1],
            **{f"p{p}": percentile(ordered, p / 100) for p in (25, 50, 90, 95, 99)},
        }
        for p in (25, 50):
            length, prompt_id = percentile(entries, p / 100)
            warmup.append({
                "model_id": f"local/{names[model]}", "percentile": p, "prompt_id": prompt_id,
                "input_tokens": length, "max_new_tokens": 32,
            })
    (output / "warmup.json").write_text(json.dumps(warmup, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "source": str(source), "source_revision": SOURCE_REVISION, "source_sha256": SOURCE_SHA256,
        "data_seed": SEED, "transformers_version": transformers_version,
        "context_length": CONTEXT_LIMIT, "service_static_request_total_limit": SERVICE_TOTAL_LIMIT,
        "max_input_tokens": MAX_INPUT, "max_new_tokens": OUTPUT_TOKENS,
        "counts": dict(sorted(counts.items())), "history_round_counts": dict(sorted(history_counts.items())),
        "input_token_statistics": summary, "tokenizer_assets": assets,
        "model_pools": {f"local/{name}": f"{name}.jsonl" for name in names.values()},
        "file_sha256": {path.name: sha256(path) for path in sorted(output.iterdir())},
        "build_script_sha256": sha256(Path(__file__)),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen {counts['frozen_prompts']} prompts per model", flush=True)


if __name__ == "__main__":
    build(*(Path(arg) for arg in sys.argv[1:]))
