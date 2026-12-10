"""Reproducible offline MLX comparison, after an explicit model fetch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from jsonschema import Draft202012Validator
from tickets import messages, prepare

REPO = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
WORK = Path(".work")
CONFIG = {
    "seed": 42, "iters": 60, "batch_size": 1, "learning_rate": 2e-4,
    "num_layers": 8, "max_seq_length": 512, "val_batches": 5,
    "steps_per_report": 10, "steps_per_eval": 30, "save_every": 60,
    "lora_parameters": {"rank": 8, "dropout": 0.0, "scale": 16.0,
                        "keys": ["self_attn.q_proj", "self_attn.v_proj"]},
}
ARM = {
    "base": ("base", None), "lora": ("base", "lora"),
    "int4": ("int4", None), "int4-lora": ("int4", "int4-lora"),
}
VALIDATOR = Draft202012Validator(json.loads(Path(__file__).with_name("schema.json").read_text()))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def json_object(raw):
    def pairs(rows):
        value = dict(rows)
        if len(rows) != len(value):
            raise ValueError("duplicate JSON key")
        return value
    try:
        answer = json.loads(raw, object_pairs_hook=pairs)
    except ValueError:
        return None
    return answer if VALIDATOR.is_valid(answer) else None


def fetch():
    from huggingface_hub import snapshot_download

    WORK.mkdir(exist_ok=True)
    snapshot_download(REPO, revision=REVISION, local_dir=WORK / "base", token=False,
                      allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"])
    (WORK / "model-revision").write_text(REVISION + "\n")


def prompt_ids(tokenizer, conversation):
    return tokenizer.apply_chat_template(conversation, tokenize=True, return_dict=False,
                                         add_generation_prompt=True, enable_thinking=False)


def answer_loss_without_padding(model, batch, lengths):
    import mlx.core as mx
    import mlx.nn as nn

    inputs, targets = batch[:, :-1], batch[:, 1:]
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = (steps >= lengths[:, 0:1]) & (steps < lengths[:, 1:])
    losses = nn.losses.cross_entropy(model(inputs), targets)
    tokens = mask.sum()
    return mx.where(mask, losses, 0).astype(mx.float32).sum() / tokens, tokens


def train(model_path, adapter, dataset_path, strict=False):
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.tuner.datasets import ChatDataset

    class AnswerOnly(ChatDataset):
        def process(self, record):
            turns = record["messages"]
            prefix = prompt_ids(self.tokenizer, turns[:-1])
            full = self.tokenizer.apply_chat_template(turns, tokenize=True, return_dict=False,
                                                      enable_thinking=False)
            if full[:len(prefix)] != prefix or not len(prefix) < len(full) <= CONFIG["max_seq_length"]:
                raise ValueError("answer-only boundary or sequence length mismatch")
            return full, len(prefix)

    np.random.seed(CONFIG["seed"])
    model, tokenizer = load(str(model_path), tokenizer_config={"trust_remote_code": False})
    datasets = [AnswerOnly(read_jsonl(dataset_path / f"{name}.jsonl"), tokenizer)
                for name in ("train", "valid")]
    # Validate all rows before the optimizer starts.
    for d in datasets:
        for i in range(len(d)):
            d.process(d[i])
    args = SimpleNamespace(**(CONFIG_DEFAULTS | CONFIG | {
        "model": str(model_path), "adapter_path": str(adapter), "mask_prompt": True,
        "data": str(dataset_path),
    }))
    started = time.perf_counter()
    if strict:
        from mlx.optimizers import Adam
        from mlx_lm.tuner.datasets import CacheDataset
        from mlx_lm.tuner.trainer import TrainingArgs, train as fit
        from mlx_lm.tuner.utils import linear_to_lora_layers
        from mlx_lm.utils import save_config

        mx.random.seed(CONFIG["seed"])
        model.freeze()
        linear_to_lora_layers(model, CONFIG["num_layers"], CONFIG["lora_parameters"])
        adapter.mkdir(parents=True, exist_ok=False)
        save_config(vars(args), adapter / "adapter_config.json")
        fit(model=model, optimizer=Adam(learning_rate=CONFIG["learning_rate"]),
            train_dataset=CacheDataset(datasets[0]), val_dataset=CacheDataset(datasets[1]),
            args=TrainingArgs(batch_size=CONFIG["batch_size"], iters=CONFIG["iters"],
                              val_batches=CONFIG["val_batches"],
                              steps_per_report=CONFIG["steps_per_report"],
                              steps_per_eval=CONFIG["steps_per_eval"],
                              steps_per_save=CONFIG["save_every"],
                              max_seq_length=CONFIG["max_seq_length"],
                              adapter_file=adapter / "adapters.safetensors"),
            loss=answer_loss_without_padding)
    else:
        train_model(args, model, *datasets)
    return {"seconds": round(time.perf_counter() - started, 2),
            "mlx_peak_bytes": mx.get_peak_memory(),
            "adapter_bytes": (adapter / "adapters.safetensors").stat().st_size}


def evaluate(model_path, adapter, held_out):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(str(model_path), adapter_path=str(adapter) if adapter else None,
                            tokenizer_config={"trust_remote_code": False})
    rows = read_jsonl(held_out)
    counts = dict.fromkeys(("schema", "category", "priority", "evidence",
                            "exact", "hold_recall", "false_hold"), 0)
    samples = []
    generated_tokens = 0
    started = time.perf_counter()
    for row in rows:
        chunks = list(stream_generate(model, tokenizer, prompt_ids(tokenizer, messages(row)),
                                      max_tokens=96, sampler=make_sampler(temp=0.0)))
        raw = "".join(chunk.text for chunk in chunks)
        generated_tokens += chunks[-1].generation_tokens if chunks else 0
        answer = json_object(raw)
        expected = row["expected"]
        if answer is not None:
            counts["schema"] += 1
            for field in expected:
                counts[field] += int(answer[field] == expected[field])
            counts["exact"] += int(answer == expected)
            counts["hold_recall"] += int(expected["priority"] == "hold" and answer["priority"] == "hold")
            counts["false_hold"] += int(expected["priority"] != "hold" and answer["priority"] == "hold")
        samples.append({"id": row["id"], "expected": expected, "answer": answer, "raw": raw})
    seconds = time.perf_counter() - started
    return {"cases": len(rows), "hold_cases": sum(r["expected"]["priority"] == "hold" for r in rows),
            "counts": counts, "inference_seconds": round(seconds, 2),
            "tokens_per_second_end_to_end": round(generated_tokens / seconds, 2),
            "mlx_peak_bytes": mx.get_peak_memory(), "samples": samples}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(path, practice=False):
    from importlib.metadata import version
    import platform

    if not (WORK / "base/model.safetensors.index.json").is_file() or (
        WORK / "model-revision").read_text().strip() != REVISION:
        raise ValueError("Pinned model not present; run make fetch.")
    path.mkdir(parents=True, exist_ok=False)
    prepare(path)
    summary = {"model": REPO, "revision": REVISION, "python": platform.python_version(),
               "platform": platform.platform(), "mlx": version("mlx"), "mlx-lm": version("mlx-lm"),
               "train": CONFIG, "arms": {},
               "data_sha256": {item.name: hashlib.sha256(item.read_bytes()).hexdigest()
                               for item in [*(path / "train-data").glob("*.jsonl"),
                                            path / "held-out.jsonl"]}}
    if practice:
        summary["answer_mask"] = "answer positions only; first padding token excluded"
    stages = ["base", "lora"] if practice else ["base", "lora", "convert", "int4", "int4-lora"]
    for stage in stages:
        subprocess.run([sys.executable, __file__, "stage", stage, str(path)]
                       + (["strict"] if practice else []), check=True)
        if stage != "convert":
            result = json.loads((path / f"{stage}.json").read_text())
            result.pop("samples")
            summary["arms"][stage] = result
        save(path / "summary.json", summary)


def stage(name, path, strict=False):
    if name == "convert":
        from mlx_lm import convert
        convert(str(WORK / "base"), str(path / "int4-model"),
                quantize=True, q_bits=4, q_group_size=64, q_mode="affine")
        return
    model, tag = ARM[name]
    model = WORK / "base" if model == "base" else path / "int4-model"
    adapter = path / f"adapter-{tag}" if tag else None
    # Separate processes keep the inference and training memory measurements independent.
    if tag:
        print("TRAIN", name, flush=True)
        started = time.perf_counter()
        subprocess.run([sys.executable, __file__, "train", str(model), str(adapter),
                        str(path / "train-data")] + (["strict"] if strict else []), check=True)
        training = json.loads((adapter / "measurement.json").read_text())
        training["wall_seconds_with_load"] = round(time.perf_counter() - started, 2)
    else:
        training = None
    print("EVAL", name, flush=True)
    metrics = evaluate(model, adapter, path / "held-out.jsonl")
    save(path / f"{name}.json", {"training": training, **metrics})
    print(name, metrics["counts"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "run", "practice", "stage", "train"))
    parser.add_argument("args", nargs="*")
    ns = parser.parse_args()
    if ns.command == "fetch":
        fetch()
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if ns.command in {"run", "practice"}:
        run(Path(ns.args[0]), practice=ns.command == "practice")
    elif ns.command == "stage":
        stage(ns.args[0], Path(ns.args[1]), strict=ns.args[2:] == ["strict"])
    else:
        model, adapter, dataset = map(Path, ns.args[:3])
        measurements = train(model, adapter, dataset, strict=ns.args[3:] == ["strict"])
        save(adapter / "measurement.json", measurements)


if __name__ == "__main__":
    main()
