import json, glob, os
import pandas as pd
from transformers import AutoTokenizer
from experiments.typescript.scripts.run import (
    format_prompt_to_typescript_question, BENCHMARKS_FILE_PATH)

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct")
MODES = ("Unconstrained", "GCD", "TypedCD")
csv = pd.concat([pd.read_csv(f"harness/out/batch_{m}.csv") for m in MODES]).set_index(
    ["mode", "task", "sample"])
rows = []
for path in sorted(glob.glob("harness/out/trace_*.json")):
    name = os.path.basename(path)[6:-5]
    mode, rest = name.split("_", 1)
    if mode not in MODES:
        continue
    task, sample = rest.rsplit("_", 1)
    sample = int(sample)
    trace = json.load(open(path))
    raw = open(os.path.join(BENCHMARKS_FILE_PATH, task, "prompt.txt")).read().rstrip("\n")
    _, prefix = format_prompt_to_typescript_question(raw)
    acc = tok(prefix, add_special_tokens=False)["input_ids"]
    tries, closed_at = {}, None
    for i, r in enumerate(trace):
        tries[r["pos"]] = tries.get(r["pos"], 0) + 1
        if r["ok"] and not r["final"]:
            acc.append(r["tok"])
            if "`" in r["text"] and tok.decode(acc, skip_special_tokens=True).count("```") >= 2:
                closed_at = i
                break
    rows.append(dict(mode=mode, task=task, sample=sample, closed=closed_at is not None,
                     guesses=(closed_at + 1) if closed_at is not None else len(trace),
                     max_tries=max(tries.values()) if tries else 0,
                     compiles=bool(csv.loc[(mode, task, sample), "compiles"])))
df = pd.DataFrame(rows)
df["strict"] = df.closed & df.compiles
print(len(df), "traces")
print(df.groupby("mode").agg(closed=("closed", "mean"), strict=("strict", "mean"),
                             compiles=("compiles", "mean"), guesses=("guesses", "mean")).round(2))
sub = df[df["mode"] != "Unconstrained"]
for T in (10, 25, 50, 100):
    s = sub[sub.max_tries > T]
    print(f"abort if tries>{T}: {len(s)}/{len(sub)} runs cut | would have succeeded: {int(s.strict.sum())}")
