"""Measure fixed-length greedy generation on one supported GPU."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

POLICIES = ("BaseCache", "Fiddler", "HybriMoE", "MoeCache")
WARMUP = "Give two examples of renewable energy."
PROMPTS = (
    "How does a refrigerator move heat from the inside to the outside?",
    "Explain the difference between a compiler and an interpreter.",
    "What causes the seasons on Earth?",
)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", choices=(*POLICIES, "all"), nargs="+", default=["all"])
    cli.add_argument("--timings", type=Path, help="Local measurements from timing.py")
    cli.add_argument("--prompts", type=Path, help="UTF-8 file, one evaluation prompt per line")
    cli.add_argument("--new-tokens", type=int, default=16)
    cli.add_argument("--slots-per-layer", type=int, default=4)
    cli.add_argument("--threads", type=int, default=16)
    cli.add_argument("--repeats", type=int, default=1,
                     help="Repeat with freshly primed policies and rotate the order each round")
    cli.add_argument("--output", type=Path, help="Write results to a new JSON file")
    args = cli.parse_args()
    if min(args.new_tokens, args.threads, args.repeats) < 1 or not 1 <= args.slots_per_layer <= 64:
        cli.error("Use positive lengths and thread counts, and 1 to 64 slots per layer")
    if "all" in args.baseline:
        if len(args.baseline) != 1:
            cli.error("Pass all on its own")
        args.baseline = list(POLICIES)
    if len(set(args.baseline)) != len(args.baseline):
        cli.error("Select each method once")
    if args.baseline != ["BaseCache"] and not args.timings:
        cli.error("--timings is required for Fiddler, HybriMoE and MoeCache")
    if "MoeCache" in args.baseline:
        schema = json.loads(args.timings.read_text()).get("schema")
        if schema == 2:
            cli.error("MoeCache needs packed-expert timings. Extend the table with scripts/timing.py --extend or generate a new table.")
        if schema == 3:
            cli.error("Regenerate this older timing table with scripts/timing.py before running MoeCache.")
    if args.output and args.output.exists():
        cli.error("--output must name a new file")
    return args


def encode(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        tokenize=True, return_tensors="pt",
    ).to("cuda")


def generate(model, tokens, length):
    import torch

    return model.generate(
        input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=True,
        min_new_tokens=length, max_new_tokens=length, do_sample=False,
        num_beams=1, temperature=1.0, top_p=1.0, pad_token_id=model.generation_config.eos_token_id,
    )


def measure_policy(name, model, blocks, timing, args, warmup, inputs):
    import torch
    from moecache.policies import make_policy

    policy = make_policy(name, [b.host_experts for b in blocks], args.slots_per_layer, timing)
    for block in blocks:
        block.policy = policy
        block.profiling = True
    generate(model, warmup, 2)
    policy.prime()
    policy.prefetch_uploads = policy.prefetch_hits = 0
    for block in blocks:
        block.profiling = False
        block.routes = [0] * len(block.route_names)
    samples = []
    for tokens in inputs:
        torch.cuda.synchronize()
        start = time.perf_counter()
        full = generate(model, tokens, args.new_tokens)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        out = full[0, tokens.size(1):].tolist()
        samples.append(dict(input_tokens=tokens.size(1), output_ids=out, seconds=elapsed))
    result = dict(
        baseline=name,
        new_tokens_per_second=sum(len(s["output_ids"]) for s in samples) /
                              sum(s["seconds"] for s in samples),
        routed_experts=dict(zip(blocks[0].route_names,
                                map(sum, zip(*(b.routes for b in blocks))))),
        prefetch_uploads=policy.prefetch_uploads, prefetch_hits=policy.prefetch_hits,
        samples=samples,
    )
    for block in blocks:
        block.policy = None
    return result


def single_run(args):
    import torch
    import transformers
    from transformers import AutoTokenizer
    from moecache.models.model import MODEL, REVISION, load_model
    from moecache.cli.timing import load_timing, check_moecache_backend

    from moecache.cli.run_gpu import SUPPORTED_GPUS
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() not in SUPPORTED_GPUS:
        raise SystemExit(f"Select one supported GPU {SUPPORTED_GPUS} with CUDA_VISIBLE_DEVICES.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.baseline == "MoeCache":
        from moecache.kernels import moecache_cpu, moecache_cuda
        # Compile/load and compare before tokenizer/model work or timed compute.
        moecache_cpu.prepare()
        moecache_cuda.prepare()
        check_moecache_backend(json.loads(args.timings.read_text()))
    prompts = PROMPTS
    if args.prompts:
        prompts = [s.strip() for s in args.prompts.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not prompts:
        raise SystemExit("The prompt file is empty.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    warmup = encode(tokenizer, WARMUP)
    inputs = [encode(tokenizer, prompt) for prompt in prompts]
    largest = max(x.size(1) for x in [warmup, *inputs])
    timing = load_timing(args.timings, args.threads, largest,
                         require_moecache_backend=args.baseline == "MoeCache") if args.timings else None
    if args.baseline == "MoeCache":
        timing.moecache_lookup(1)
    model, blocks = load_model(args.baseline)
    if largest + max(2, args.new_tokens) > model.config.max_position_embeddings:
        raise SystemExit("Input and output exceed the checkpoint's context window.")
    with torch.inference_mode():
        result = measure_policy(args.baseline, model, blocks, timing, args, warmup, inputs)
    if args.baseline == "MoeCache":
        result["cpu_backend"] = moecache_cpu.backend_identity()
        result["cuda_backend"] = moecache_cuda.backend_identity()
    report = dict(model=MODEL, revision=REVISION, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, transformers=transformers.__version__,
                  threads=args.threads, slots_per_layer=args.slots_per_layer,
                  prompt_sha256=hashlib.sha256(json.dumps(list(prompts)).encode()).hexdigest(),
                  timings_sha256=hashlib.sha256(args.timings.read_bytes()).hexdigest() if args.timings else None,
                  cpu_affinity=sorted(os.sched_getaffinity(0)),
                  omp_places=os.environ.get("OMP_PLACES"), omp_proc_bind=os.environ.get("OMP_PROC_BIND"),
                  results=[result])
    return report


def isolated_runs(args):
    # This coordinator imports no native numerical libraries. Every child
    # inherits the launcher's full CPU mask before OpenMP binds its workers.
    names = args.baseline
    results = []
    with tempfile.TemporaryDirectory() as temp:
        for i in range(args.repeats):
            start = i % len(names)
            for name in names[start:] + names[:start]:
                path = Path(temp) / f"{i}-{name}.json"
                script = Path(__file__).resolve().parents[2] / "scripts" / "benchmark.py"
                cmd = [sys.executable, str(script), "--baseline", name, "--threads", str(args.threads),
                       "--new-tokens", str(args.new_tokens), "--slots-per-layer", str(args.slots_per_layer),
                       "--output", str(path)]
                if args.timings:
                    cmd.extend(["--timings", str(args.timings)])
                if args.prompts:
                    cmd.extend(["--prompts", str(args.prompts)])
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
                child = json.loads(path.read_text())
                row, = child.pop("results")
                child.pop("median_new_tokens_per_second")
                child.pop("overall_new_tokens_per_second")
                if results and child != report:
                    raise RuntimeError("Benchmark inputs or runtime changed between trials")
                report = child
                row["round"] = i + 1
                results.append(row)
                print(f"Round {i + 1} {name}: {row['new_tokens_per_second']:.2f} tok/s",
                      file=sys.stderr, flush=True)
    report["results"] = results
    return report


def overall_throughput(rows):
    """Weight every method's tokens by its total synchronized sample time."""
    result = {}
    for name in dict.fromkeys(row["baseline"] for row in rows):
        method_rows = [row for row in rows if row["baseline"] == name]
        tokens = sum(len(sample["output_ids"]) for row in method_rows for sample in row["samples"])
        seconds = sum(sample["seconds"] for row in method_rows for sample in row["samples"])
        result[name] = tokens / seconds
    return result


def main():
    args = arguments()
    if len(args.baseline) > 1 or args.repeats > 1:
        report = isolated_runs(args)
    else:
        args.baseline, = args.baseline
        report = single_run(args)
        report["results"][0]["round"] = 1
    rows = report["results"]
    report["overall_new_tokens_per_second"] = overall_throughput(rows)
    report["median_new_tokens_per_second"] = {
        name: statistics.median(r["new_tokens_per_second"] for r in rows if r["baseline"] == name)
        for name in dict.fromkeys(r["baseline"] for r in rows)
    }
    if len(rows) > 1:
        reference = rows[0]
        for row in rows:
            row["matches_reference_by_prompt"] = [
                s["output_ids"] == ref["output_ids"]
                for s, ref in zip(row["samples"], reference["samples"], strict=True)
            ]
        report["output_reference"] = {"round": reference["round"], "baseline": reference["baseline"]}
    document = json.dumps(report, indent=2)
    print(document)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(document + "\n")


if __name__ == "__main__":
    main()
