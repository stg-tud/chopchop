import sys, os, json, csv, time, torch
from llm.run_llm import Config, ModelConfig
from harness.trace_runner import TraceRunner
TraceRunner.stop_at_fence = os.environ.get('STOP', '1') == '1'
TraceRunner.abort_tries = int(os.environ.get('ABORT', '25')) or None
from tests.utils import reset
from experiments.typescript.compile_typescript import compile_typescript
from experiments.typescript.typescript_typechecker import typescript_typechecker
from experiments.typescript.typescript_abstract_syntax import typescript_grammar_checker
from experiments.typescript.scripts.run import (
    ts_clean, format_prompt_to_typescript_question,
    CONTEXT_FILE_PATH, BENCHMARKS_FILE_PATH)

OUT = os.environ.get("OUT", "harness/out_stop")
MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
N_TASKS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
N_SAMPLES = int(sys.argv[2]) if len(sys.argv) > 2 else 3
MODES = (sys.argv[3] if len(sys.argv) > 3 else "TypedCD").split(",")
CHECKERS = {"Unconstrained": None, "GCD": typescript_grammar_checker,
            "TypedCD": typescript_typechecker}

context = open(CONTEXT_FILE_PATH).read().rstrip()
tasks = sorted(d for d in os.listdir(BENCHMARKS_FILE_PATH)
               if os.path.isdir(os.path.join(BENCHMARKS_FILE_PATH, d)))[:N_TASKS]
runner = TraceRunner(ModelConfig(model_id=MODEL, device="cpu", dtype=torch.float32))
tok = runner.tokenizer
config = Config(temperature=0.5, repetition_penalty=1.2, timeout=60)
store = {}

@reset
def go(prompt, prefix, checker):
    store["info"] = runner.run(config, prompt, context=context, fixed_prefix=prefix,
                               realizability_checker=checker)

rows = []
for mode in MODES:
    for task in tasks:
        raw = open(os.path.join(BENCHMARKS_FILE_PATH, task, "prompt.txt")).read().rstrip("\n")
        prompt, prefix = format_prompt_to_typescript_question(raw)
        prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        for s in range(N_SAMPLES):
            torch.manual_seed(1000 + s)
            t0 = time.time()
            go(prompt, prefix, CHECKERS[mode])
            info, secs = store["info"], time.time() - t0
            acc = list(prefix_ids)
            by_pos, label = {}, {}
            for r in info.trace:
                p = r["pos"]
                if p not in label:
                    label[p] = "post" if tok.decode(acc, skip_special_tokens=True).count("```") >= 2 else "code"
                by_pos[p] = by_pos.get(p, 0) + 1
                if r["ok"] and not r["final"]:
                    acc.append(r["tok"])
            text = ts_clean(tok.decode(acc, skip_special_tokens=True))
            rej_code = sum(1 for r in info.trace if not r["ok"] and label[r["pos"]] == "code")
            rej_post = sum(1 for r in info.trace if not r["ok"] and label[r["pos"]] == "post")
            row = dict(mode=mode, task=task, sample=s, finished=info.llm_finished,
                       timed_out=info.timed_out, aborted=info.aborted, compiles=compile_typescript(text),
                       guesses=len(info.trace), accepted=len(acc) - len(prefix_ids),
                       rej_in_code=rej_code, rej_after_code=rej_post,
                       max_tries=max(by_pos.values()) if by_pos else 0, secs=round(secs, 1))
            rows.append(row)
            print(row, flush=True)
            json.dump(info.trace, open(f"{OUT}/trace_{mode}_{task}_{s}.json", "w"))
    with open(f"{OUT}/batch_{mode}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows([r for r in rows if r["mode"] == mode])
print("DONE", flush=True)
