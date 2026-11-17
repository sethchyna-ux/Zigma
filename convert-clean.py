import pathlib
import sys
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

# Point to the bpe8k folder created by 160mb-tokenize.py
BPE_DIR = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("/Users/yocan/Zigma/data/bpe8k")
if not (BPE_DIR / "train_clean.txt").is_file():
    # Check /Volumes/remove fallback
    alt = pathlib.Path("/Volumes/remove/Zigma/data/bpe8k")
    if (alt / "train_clean.txt").is_file():
        BPE_DIR = alt

train_txt = BPE_DIR / "train_clean.txt"
val_txt   = BPE_DIR / "val_clean.txt"
tok_json  = BPE_DIR / "tokenizer.json"
train_bin = BPE_DIR / "train.bin"
val_bin   = BPE_DIR / "val.bin"
VOCAB_SIZE = 8192

print(f"[1/3] Training {VOCAB_SIZE}-vocab Byte-Level BPE on {train_txt}...")
tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=VOCAB_SIZE,
    min_frequency=2,
    show_progress=True,
    initial_alphabet=ByteLevel.alphabet(),
)
tokenizer.train([str(train_txt)], trainer)
tokenizer.save(str(tok_json))
actual_vocab = tokenizer.get_vocab_size()
print(f"      Saved {tok_json} (vocab_size = {actual_vocab})")

def encode_file_to_u16_bin(txt_path: pathlib.Path, bin_path: pathlib.Path):
    text = txt_path.read_text(encoding="utf-8")
    enc = tokenizer.encode(text)
    ids = np.array(enc.ids, dtype=np.uint16)
    ids.tofile(bin_path)
    mb = bin_path.stat().st_size / (1024 * 1024)
    bpt = len(text.encode("utf-8")) / max(1, len(ids))
    print(f"      Wrote {bin_path.name}: {len(ids):,} tokens ({mb:.2f} MiB, {bpt:.2f} bytes/tok)")

print("[2/3] Writing train.bin...")
encode_file_to_u16_bin(train_txt, train_bin)

if val_txt.is_file():
    print("[3/3] Writing val.bin...")
    encode_file_to_u16_bin(val_txt, val_bin)

print(f"\nReady! Use --vocab-size {actual_vocab} in Zigma.")