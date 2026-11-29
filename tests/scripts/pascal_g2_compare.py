#!/usr/bin/env python3
# The greedy comparison of gate G2: two llama-completion outputs of the same prompt file,
# the first generated on the GPU through vf, the second by the CPU reference build.
# Identical completions are the pass; a fork is reported with both texts and its place.
# usage: pascal_g2_compare.py GPU_TEXT CPU_TEXT PROMPT_FILE
import sys

def completion(path, prompt):
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    i = text.find(prompt)
    if i < 0:
        print(f"{path}: the prompt is not in the output", file=sys.stderr)
        sys.exit(2)
    return text[i + len(prompt):].strip()

gpu_file, cpu_file, prompt_file = sys.argv[1:4]
prompt = open(prompt_file, encoding="utf-8").read()
g = completion(gpu_file, prompt)
c = completion(cpu_file, prompt)
print(f"GPU(vf): {g!r}")
print(f"CPU:     {c!r}")
if g == c:
    print(f"GREEDY SEQUENCES: IDENTICAL ({len(g)} characters)")
    sys.exit(0)
n = min(len(g), len(c))
d = next((k for k in range(n) if g[k] != c[k]), n)
print(f"GREEDY SEQUENCES: DIFFER at character {d} of common {n}")
print(f"  GPU: ...{g[max(0, d-40):d]}[HERE]{g[d:d+40]}...")
print(f"  CPU: ...{c[max(0, d-40):d]}[HERE]{c[d:d+40]}...")
sys.exit(1)
