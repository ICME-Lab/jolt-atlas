"""Check the displayed Japanese prompt against the 1024 public input IDs."""
import hashlib
import struct
import sys
from pathlib import Path

from tokenizers import Tokenizer

data = Path(__file__).resolve().parents[1] / "results/omega/ja"
tok = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(tok).hexdigest() != "172c9eb4beafc72601690da3ccfcede5c2e6806a8d5ec1fca33e22acea8023a4":
    raise SystemExit("Unexpected Llama 4 tokenizer")
t = Tokenizer.from_str(tok.decode())
text = (data / "prompt.txt").read_text().removesuffix("\n")
chat = (
    "<|begin_of_text|><|header_start|>user<|header_end|>\n\n"
    + text
    + "<|eot|><|header_start|>assistant<|header_end|>\n\n"
)
ids = t.encode(chat, add_special_tokens=False).ids
if struct.pack("<1024I", *ids) != (data / "tokens.bin").read_bytes():
    raise SystemExit("Input token mismatch")
print("Input matches all 1024 token IDs.")
print(text.splitlines()[-1])
if len(sys.argv) == 3:
    print(t.decode([int(sys.argv[2])], skip_special_tokens=False))
