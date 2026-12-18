"""Replay the fixed GSM8K training-split oracle experiment."""

import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
STUDY = json.loads((DATA / "study.json").read_text())
MODELS = tuple(STUDY["models"])
ARMS = {
    "unedited": (True, None, "Keep, resample"),
    "keep_reconsider": (True, "b", "Keep + phrase (b)"),
    "keep_check": (True, "c", "Keep + phrase (c)"),
    "delete": (False, None, "Delete only"),
    "reconsider": (False, "b", "Delete + phrase (b)"),
    "check": (False, "c", "Delete + phrase (c)"),
}
FLEXIBLE_NUMBER = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def token_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()


def sample_seed(case, draw):
    key = f"{STUDY['seed']}:{case['prompt_sha256']}:train-oracle:{draw}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % (2**63 - 1)


def load_cases(model):
    spec = STUDY["models"][model]
    path = DATA / f"{model}.jsonl.gz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["cohort_sha256"]:
        raise ValueError(f"Cohort checksum mismatch: {path}")
    cases = read_jsonl(path)
    if len(cases) != spec["count"] or len({c["doc_id"] for c in cases}) != len(cases):
        raise ValueError(f"Unexpected case count or duplicate IDs: {path}")
    if any(not 0 <= c["start"] < c["end"] <= len(c["original_ids"]) for c in cases):
        raise ValueError(f"Invalid annotated token range: {path}")
    return spec, cases


def prefix_for(spec, case, arm):
    keep, cue, _ = ARMS[arm]
    prefix = case["original_ids"][:case["end"] if keep else case["start"]]
    return prefix + spec["cue_ids"][cue] if cue else prefix


def budget_for(spec, case):
    longest = max(len(prefix_for(spec, case, arm)) for arm in ARMS)
    budget = min(STUDY["cap"], spec["context"] - len(case["prompt_ids"])) - longest
    if budget < 1:
        raise ValueError(f"No continuation budget for GSM8K ID {case['doc_id']}")
    return budget


def score(tokenizer, thinking, ids, target):
    """GSM8K flexible-extract scoring, checked against the pinned harness runs."""
    end_think = "</think>"
    if thinking and end_think not in tokenizer.decode(ids, skip_special_tokens=False):
        return False, "[invalid]"
    text = tokenizer.decode(ids, skip_special_tokens=True)
    if thinking:
        text = text.rsplit(end_think, 1)[-1].lstrip()
    if tokenizer.eos_token:
        text = text.split(tokenizer.eos_token, 1)[0]
    matches = FLEXIBLE_NUMBER.findall(text)
    prediction = next((part for part in matches[-1] if part), "[invalid]").strip() if matches else "[invalid]"

    def normalize(answer):
        answer = answer.replace(",", "").replace("$", "")
        answer = re.sub(r"(?s).*#### ", "", answer)
        return re.sub(r"\.$", "", answer).lower()

    return normalize(prediction) == normalize(target), prediction


def snapshot(spec, *, tokenizer_only=False):
    from huggingface_hub import snapshot_download

    files = ["*.json", "*.jinja", "vocab.*", "merges.txt", "*.safetensors"]
    if tokenizer_only:
        files.remove("*.safetensors")
    return snapshot_download(spec["repo"], revision=spec["revision"], allow_patterns=files)


def check_input_tokens(case):
    for key, checksum in (("prompt_ids", "prompt_sha256"), ("original_ids", "source_sha256")):
        if token_hash(case[key]) != case[checksum]:
            raise ValueError(f"{key} checksum mismatch for GSM8K ID {case['doc_id']}")
    if case["doc"]["answer"].rsplit("####", 1)[-1].strip() != case["target"]:
        raise ValueError(f"Reference answer mismatch for GSM8K ID {case['doc_id']}")


def check_case(spec, case, tokenizer):
    ids = case["original_ids"]
    span = tokenizer.decode(ids[case["start"]:case["end"]], skip_special_tokens=False)
    if span != case["removed_text"] or tokenizer.decode(ids, skip_special_tokens=False) != case["original_text"]:
        raise ValueError(f"Annotation decode mismatch for GSM8K ID {case['doc_id']}")
    if score(tokenizer, spec["thinking"], ids, case["target"]) != (False, case["original_extracted"]):
        raise ValueError(f"Original score mismatch for GSM8K ID {case['doc_id']}")


def validate_outcomes(spec, cases, outcomes, arms, tokenizer=None):
    by_id = {case["doc_id"]: case for case in cases}
    expected = {(doc_id, arm, draw) for doc_id in by_id for arm in arms for draw in spec["draws"]}
    seen = set()
    for row in outcomes:
        key = row["doc_id"], row["arm"], row["draw"]
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate outcome: {key}")
        seen.add(key)
        case = by_id[row["doc_id"]]
        budget = budget_for(spec, case)
        if (row["seed"] != sample_seed(case, row["draw"]) or row["budget"] != budget
                or len(row["continuation_ids"]) > budget or not isinstance(row["correct"], bool)):
            raise ValueError(f"Invalid decoding metadata: {key}")
        if tokenizer is not None:
            ids = prefix_for(spec, case, row["arm"]) + row["continuation_ids"]
            if score(tokenizer, spec["thinking"], ids, case["target"]) != (row["correct"], row["extracted"]):
                raise ValueError(f"Score mismatch: {key}")
    if seen != expected:
        raise ValueError(f"Missing {len(expected - seen)} expected outcomes")


def write_json_gz(path, value):
    # Rename in the same directory so a stopped job leaves no partial result.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as raw:
        temporary = Path(raw.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def locked_output(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def shard_path(root, model, stage, index, limit=None):
    label = f"smoke-{limit}" if limit else "full"
    return root / label / model / stage / f"shard-{index:02d}.json.gz"


def read_shard(path, provenance):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        saved = json.load(stream)
    if saved["provenance"] != provenance:
        raise ValueError(f"Shard settings mismatch: {path}")
    return saved["outcomes"]


def provenance_for(model, spec, stage_name, index, limit):
    return {
        "model": model,
        "revision": spec["revision"],
        "cohort_sha256": spec["cohort_sha256"],
        "stage": stage_name,
        "shard": index,
        "limit": limit,
        "sampling": spec["sampling"],
        "draws": spec["draws"],
    }


def generate(spec, cases, arms, memory_fraction):
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt

    path = snapshot(spec)
    tokenizer = AutoTokenizer.from_pretrained(path)
    for cue, text in STUDY["phrases"].items():
        if tokenizer.encode(f"\n\n{text}\n\n", add_special_tokens=False) != spec["cue_ids"][cue]:
            raise ValueError(f"Cue tokens differ from the shipped tokens for phrase ({cue})")
    prompts, params, outcomes = [], [], []
    for case in cases:
        check_input_tokens(case)
        check_case(spec, case, tokenizer)
        budget = budget_for(spec, case)
        for draw in spec["draws"]:
            seed = sample_seed(case, draw)
            for arm in arms:
                prefix = prefix_for(spec, case, arm)
                prompts.append(TokensPrompt(prompt_token_ids=case["prompt_ids"] + prefix))
                params.append(SamplingParams(**spec["sampling"], max_tokens=budget, seed=seed, detokenize=False))
                outcomes.append({"doc_id": case["doc_id"], "arm": arm, "draw": draw, "seed": seed, "budget": budget})

    engine = LLM(model=path, tokenizer=path, dtype="bfloat16", max_model_len=spec["context"],
                 gpu_memory_utilization=memory_fraction, max_num_seqs=48, max_num_batched_tokens=4096,
                 enforce_eager=True, generation_config="vllm", disable_log_stats=True,
                 kernel_config={"enable_jit_warmup": False})
    by_id = {case["doc_id"]: case for case in cases}
    for row, request in zip(outcomes, engine.generate(prompts, params), strict=True):
        output = request.outputs[0]
        case = by_id[row["doc_id"]]
        suffix = list(output.token_ids)
        response = prefix_for(spec, case, row["arm"]) + suffix
        correct, extracted = score(tokenizer, spec["thinking"], response, case["target"])
        row.update(continuation_ids=suffix, correct=correct, extracted=extracted,
                   at_cap=output.finish_reason == "length")
    return outcomes


def run(args):
    spec, cases = load_cases(args.model)
    stage = spec["stages"].get(args.stage)
    if stage is None or not 0 <= args.shard < stage["shards"]:
        raise SystemExit(f"Invalid stage or shard for {args.model}: {spec['stages']}")
    selected = cases[args.shard::stage["shards"]][:args.limit]
    path = shard_path(args.output, args.model, args.stage, args.shard, args.limit)
    provenance = provenance_for(args.model, spec, args.stage, args.shard, args.limit)
    with locked_output(path):
        saved = path.exists()
        if saved:
            rows = read_shard(path, provenance)
        else:
            print(f"Generating {len(selected)} cases for {args.model}/{args.stage}/{args.shard}", flush=True)
            rows = generate(spec, selected, stage["arms"], args.gpu_memory_utilization)
        validate_outcomes(spec, selected, rows, stage["arms"])
        if not saved:
            write_json_gz(path, {"provenance": provenance, "outcomes": rows})
    print(f"{len(rows)} continuations in {path}")


def published_outcomes(model, spec):
    path = DATA / f"{model}.reference.jsonl.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["reference_sha256"]:
        raise ValueError(f"Reference checksum mismatch: {path}")
    return read_jsonl(path)


def rerun_outcomes(root, model, spec, cases):
    outcomes = []
    for stage_name, stage in spec["stages"].items():
        for index in range(stage["shards"]):
            path = shard_path(root, model, stage_name, index)
            if not path.is_file():
                raise SystemExit(f"Missing full-run shard: {path}")
            part = read_shard(path, provenance_for(model, spec, stage_name, index, None))
            validate_outcomes(spec, cases[index::stage["shards"]], part, stage["arms"])
            outcomes.extend(part)
    return outcomes


def table(args):
    denominators, error_counts, case_counts = [], [], []
    for model in MODELS:
        spec, cases = load_cases(model)
        rows = (published_outcomes(model, spec) if args.results is None
                else rerun_outcomes(args.results, model, spec, cases))
        validate_outcomes(spec, cases, rows, ARMS)
        denominators.append(len(cases) * len(spec["draws"]))
        error_counts.append(Counter(r["arm"] for r in rows if not r["correct"]))
        case_counts.append(len(cases))
    rates = {
        label: [f"{count[arm] / n:.1%}" for count, n in zip(error_counts, denominators)]
        for arm, (_, _, label) in ARMS.items()
    }
    if args.latex:
        print(latex_table(case_counts, rates))
    else:
        print("| Condition | Qwen2.5-Math-1.5B-Instruct | Qwen3-0.6B |")
        print("| --- | ---: | ---: |")
        for label, values in rates.items():
            print(f"| {label} | {' | '.join(values)} |")


def latex_table(case_counts, rates):
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
        r" & Qwen2.5-Math & Qwen3 \\", r"Condition & 1.5B-Instruct & 0.6B \\", r"\midrule",
        " & ".join([r"Wrong answers ($n$)", *map(str, case_counts)]) + r" \\",
        r"\midrule",
    ]
    for label, values in rates.items():
        escaped = [value.replace("%", r"\%") for value in values]
        lines.append(" & ".join([label, *escaped]) + r" \\")
        if label == "Keep + phrase (c)":
            lines.append(r"\midrule")
    b, c = STUDY["phrases"]["b"], STUDY["phrases"]["c"]
    lines.extend([
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{Incorrect continuations (\%) on GSM8K train. Qwen2.5 uses one greedy continuation "
        rf"per answer. Qwen3 uses two sampled continuations per answer. Phrase (b) is "
        rf"\textquotedblleft {b}\textquotedblright{{}} and phrase (c) is \textquotedblleft {c}\textquotedblright.}}",
        r"\label{tab:gsm8k-train-oracle}", r"\end{table}",
    ])
    return "\n".join(lines)


def verify(args):
    for model in MODELS:
        spec, cases = load_cases(model)
        rows = published_outcomes(model, spec)
        for case in cases:
            check_input_tokens(case)
        tokenizer = None
        if args.rescore:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(snapshot(spec, tokenizer_only=True))
            for case in cases:
                check_case(spec, case, tokenizer)
        validate_outcomes(spec, cases, rows, ARMS, tokenizer)
        detail = " and rescored" if tokenizer is not None else ""
        print(f"{model}: verified{detail} {len(rows)} recorded continuations for {len(cases)} annotations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("run", help="generate and score one original shard")
    replay.add_argument("--model", choices=MODELS, required=True)
    replay.add_argument("--stage", choices=("main", "keep-check"), default="main")
    replay.add_argument("--shard", type=int, required=True)
    replay.add_argument("--limit", type=int, help="limit cases for a smoke run, stored separately")
    replay.add_argument("--output", type=Path, default=Path("runs"))
    replay.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    report = commands.add_parser("table", help="show error percentages from recorded or new outputs")
    report.add_argument("--results", type=Path, help="root of a complete rerun")
    report.add_argument("--latex", action="store_true", help="render a booktabs table for the report")
    check = commands.add_parser("verify", help="check archived cohort and outcome integrity")
    check.add_argument("--rescore", action="store_true", help="decode and rescore archive on CPU")
    args = parser.parse_args()
    if args.command == "run" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    {"run": run, "table": table, "verify": verify}[args.command](args)


if __name__ == "__main__":
    main()
