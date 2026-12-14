"""Generate a public request using the existing Metal model and the checkpoint template."""

import json
import struct
import sys
from pathlib import Path

import mlx.core as mx
from qwen_nonlinear_search import SearchModel, Setting, qwen
from transformers import AutoTokenizer

ck, file = map(Path, sys.argv[1:3])
tok = AutoTokenizer.from_pretrained(str(ck), local_files_only=True)
eos = json.loads((ck / "config.json").read_text())["eos_token_id"]
assert tok.eos_token_id == eos == 151645 and mx.metal.is_available()
model = SearchModel(ck, 32)
model.configure(Setting(norm=14, exp=7, exp_stride=4, rope=4, gate=4, peak127=True))
s = tok.apply_chat_template(
    [{"role": "user", "content": sys.argv[3]}],
    add_generation_prompt=True,
    enable_thinking=False,
    tokenize=False,
)
ids = list(tok.encode(s, add_special_tokens=False))
p = len(ids)
kv = [qwen.KVCache() for _ in range(28)]
for j in range(min(31 - p, 12)):
    score = model(ids if j == 0 else ids[-1:], kv, 1)
    label = int(mx.argmax(score[0]).item())
    ids.append(label)
    if label == eos:
        break
else:
    raise ValueError("no completed response in this experimental capacity")
file.write_bytes(struct.pack("<II" + "I" * len(ids), p, len(ids) - p, *ids))
print("prompt", ids[:p], "answer", ids[p:])
