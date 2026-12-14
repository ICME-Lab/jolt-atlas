"""Use fixed greedy prefixes with a public, independently reproducible 24-token prompt."""

import hashlib
import struct
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from qwen_nonlinear_search import SearchModel, Setting, qwen
from transformers import AutoTokenizer

ck, path = map(Path, sys.argv[1:3])
tok = AutoTokenizer.from_pretrained(str(ck), local_files_only=True)
assert tok.eos_token_id == 151645 and mx.metal.is_available()
llm = SearchModel(ck, 1024)
llm.configure(Setting(norm=14, exp=7, exp_stride=4, rope=4, gate=4, peak127=True))


def prompt(text):
    # Keep the same chat template. Left pad the user message with
    # whitespace only if necessary, never alter a generated label.
    turns = [{"role": "user", "content": text}]
    raw = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, sep, post = raw.partition(text)
    assert sep

    def ids(s):
        return tok.encode(s, add_special_tokens=False)

    left, right = ids(pre), ids(sep + post)
    if len(left) + len(right) > 24:
        return None
    return left + ids(" ") * (24 - len(left) - len(right)) + right


# The first candidate with a full prefix is used. Keep the prompt in request.
questions = [
    "Write a long original mystery novel set in a coastal village.",
    "Write a long fantasy novel about two sisters on the moon.",
    "Write a very long mystery novel in English with many chapters.",
    "Write a long mystery novel in English.",
    "Write an epic fantasy novel. Chapter one.",
    "Write a very detailed history of mathematics.",
    "List integers from one to ten thousand.",
    "Count from one to ten thousand.",
    "List every prime number in ascending order.",
    "Write a long novel.",
    "Count from 1 to 9999.",
    "Count forever.",
]
for question in questions:
    ids = prompt(question)
    if ids is None:
        continue
    assert len(ids) == 24
    print("question", repr(tok.decode(ids)), flush=True)
    kv = [qwen.KVCache() for _ in range(28)]
    digest = [hashlib.sha256() for _ in range(149)]
    for j in range(1001):
        scores = llm(ids if j == 0 else ids[-1:], kv, 1)
        label = int(mx.argmax(scores[0]).item())
        row = np.asarray(scores[0]) * llm.scale
        assert row.size == 151936 and np.array_equal(row, row.astype("<i4"))
        row = row.astype("<i4")
        for i, h in enumerate(digest):
            h.update(row[i * 1024 : (i + 1) * 1024])
        ids.append(label)
        if j % 100 == 0:
            print("generated", j + 1, "last", label, flush=True)
        if label == 151645:
            break
    if len(ids) == 1025:
        print(
            "prefix",
            len(ids) - 24,
            "unique",
            len(set(ids[24:])),
            "last",
            ids[-1],
            "end",
            repr(tok.decode(ids[-18:])),
            flush=True,
        )
        (path / "request").write_bytes(struct.pack("<II1025I", 24, 1001, *ids))
        (path / "mlx-tiles.sha256").write_text("".join(h.hexdigest() + "\n" for h in digest))
        break
    print("earlier stop at", len(ids) - 24, flush=True)
else:
    raise ValueError("no 1001-token prefix")
