"""Extend only the Q4 rotation table of an existing 32-position Qwen3 model.

Use the existing MLX integer model for requests or pass a known binary request.
The trace program independently checks every label against the exported Q10 data.
"""

import json
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

ck, seed, work = [Path(x).resolve() for x in sys.argv[1:4]]
bound = int(sys.argv[4])
limit = 1 << (bound - 1).bit_length()
cap = {54: 24, 216: 96, 1024: 128}[bound]
config = json.loads((ck / "config.json").read_text())
assert config["head_dim"] == 128 and config["eos_token_id"] == 151645
work.mkdir(exist_ok=True)
model = (seed / "model").read_bytes()
at = 28 * 9216 + 4096
theta = config["rope_theta"]
angle = np.arange(limit)[:, None] * theta ** (-np.arange(0, 128, 2) / 128)
co, si = [np.floor(16 * f(angle) + 0.5).astype("i1") for f in [np.cos, np.sin]]
assert len(model) == 271362 and co[:32].tobytes() + si[:32].tobytes() == model[at : at + 4096]
(work / "model").write_bytes(model[:at] + co.tobytes() + si.tobytes() + model[at + 4096 :])
for k in ["registered", "matrix.akita"]:
    shutil.copyfile(seed / k, work / k)
for i in range(38):
    file = f"w{i:02}.i16"
    if not (work / file).exists():
        os.link(seed / file, work / file)
if sys.argv[5:]:
    shutil.copyfile(sys.argv[5], work / "request")
    sys.exit(0)

import mlx.core as mx
from qwen_nonlinear_search import SearchModel, Setting, qwen
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(str(ck), local_files_only=True)
assert tok.eos_token_id == 151645 and mx.metal.is_available()
llm = SearchModel(ck, limit + cap)
llm.configure(Setting(norm=14, exp=7, exp_stride=4, rope=4, gate=4, peak127=True))


# Match the number of processed positions, including the prefixes of the reply.
def prompt(length):
    question = "Write the equation for 2+3." if bound == 54 else "What is 2+3? Answer with just one digit."
    t = [
        {"role": "system", "content": "Background notes follow. Do not repeat them.\n"},
        {"role": "user", "content": question},
    ]
    s = tok.apply_chat_template(t, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    i = s.index("<|im_end|>")
    prefix, suffix = [tok.encode(x, add_special_tokens=False) for x in [s[:i], s[i:]]]
    prose = tok.encode(
        "Rain fell on the hillside before dawn. In the orchard two birds were singing. "
        "After breakfast the children walked to school beside the river. ",
        add_special_tokens=False,
    )
    count = length - len(prefix) - len(suffix)
    assert count >= 0
    return prefix + (prose * length)[:count] + suffix


length = bound - 1
for _ in range(5):
    ids = prompt(length)
    kv = [qwen.KVCache() for _ in range(28)]
    for j in range(cap):
        scores = llm(ids if not j else ids[-1:], kv, 1)
        label = int(mx.argmax(scores[0]).item())
        ids.append(label)
        if label == 151645:
            break
    else:
        raise ValueError("no complete greedy reply")
    print(
        "positions",
        len(ids) - 1,
        "prompt",
        length,
        "reply",
        ids[length:],
        repr(tok.decode(ids[length:])),
        flush=True,
    )
    if len(ids) - 1 == bound and len(ids) > length + 1:
        break
    length += bound - (len(ids) - 1)
else:
    raise ValueError("target length did not stabilize")
(work / "request").write_bytes(struct.pack("<II" + "I" * len(ids), length, len(ids) - length, *ids))
