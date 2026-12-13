"""Greedy public Maverick reply using FlashProve's unchanged CUDA integer model."""
import hashlib
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import integer_model
import spool

logging.basicConfig(level=logging.INFO)
prompt = spool.read_words(sys.argv[1])
if not 1 <= len(prompt) < 1024 or max(prompt) >= 202048:
    raise SystemExit("Expected 1 to 1023 Maverick prompt token IDs")
out = Path(sys.argv[2])
folder = out / "decoder"
folder.mkdir()
for name in ("policy.txt", "KL.bin"):
    shutil.copyfile(Path("model/config") / name, folder / name)
weights = Path("gguf").resolve()
settings = dict(blocks="gguf", setup_folder=str(weights), verify_sums=True,
                shards=sorted(str(path) for path in weights.glob("*.gguf")))
spec = json.dumps(dict(weights="blocks", weight_settings=settings)).encode()
(folder / "integer_model.json").write_bytes(spec)
digests = {
    "integer_model.json": hashlib.sha256(spec).hexdigest(),
    "policy.txt": "91803480b032dc993722b50d552703024f2e78a991c7a239852855177772ee0d",
    "KL.bin": "df29bd823d62431945c3124138ed52e1f677db9224c4196505a91663ac48ab1a",
    "wsums.txt": "689cd1d0e84e6c6059cd1c4056c8532a436d88f7fa3803d835d2964be33eb519",
    "fold.txt": "7b280dbaca152b40ef6ecb12ccf4c83d4b0bb58b5a64b1ad4d1ed590d8f911e0",
}
started = time.monotonic()
model = integer_model.load_from_folder(folder, "cuda", {"sha256": digests})
loaded = time.monotonic()
sequence = model.new_sequence()
reply = []
end = None
for _ in range(min(96, 1024 - len(prompt))):
    token = int(model.extend(sequence, reply[-1:] if reply else prompt)[-1])
    reply.append(token)
    if token in (200001, 200007, 200008):
        end = token
        break
model.free(sequence)
elapsed = time.monotonic() - loaded
(out / "reply.bin").write_bytes(spool.pack(reply))
(out / "in/query.req").write_bytes(spool.whole_reply(prompt, reply, 1024, end))
print(json.dumps(dict(prompt_tokens=len(prompt), reply_tokens=len(reply), end=end,
                      load_s=loaded-started, generate_s=elapsed, verify_sums=True)))
