#!/usr/bin/env python3
"""
Token id lists for --spec-draft-vocab (reduced draft LM head).

Pure python, no numpy / gguf-py needed: it reads only the metadata of a GGUF (tokenizer + tensor table) and calls a
CPU llama-tokenize (vocab only, never opens a GPU) for the frequency counts.

  mkvocab.py info  FILE.gguf [...]          tokenizer fingerprint + LM head tensors (decides which list fits which model)
  mkvocab.py build -m FILE.gguf --tokenize llama-tokenize --text PATH [--text PATH ...] --prefix qwen --outdir DIR

build writes DIR/<prefix>-16k.txt, -32k.txt, -64k.txt (one id per line; the server also accepts JSON arrays).
A list always contains
  * every token whose type is not NORMAL (control, user defined, byte, unknown), unused tokens excluded,
  * every token that decodes to a single byte (the byte alphabet, so any UTF-8 text stays representable),
  * every whitespace-only token (spaces, newlines, tabs, indentation runs),
then the ids ranked by frequency over the --text corpora (files or directories; every 20th document/chunk is held out
and used only for the coverage report), then, if the corpus has fewer distinct ids than the list size, the lowest unused
ids (BPE and sentencepiece vocabularies are roughly ordered from frequent to rare, so low ids are the best blind guess).
The end-of-generation ids are added by the runtime itself.
"""
import argparse
import hashlib
import os
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter

# ---------------------------------------------------------------- minimal GGUF metadata reader

GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
              12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
              20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
              29: "IQ1_M", 30: "BF16"}
# (block elements, bytes per block) for the types that are used for LM heads
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
         "Q8_0": (32, 34), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
         "IQ4_NL": (32, 18), "IQ4_XS": (256, 136), "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ2_XXS": (256, 66)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

TT_NORMAL, TT_UNKNOWN, TT_CONTROL, TT_USER_DEFINED, TT_UNUSED, TT_BYTE = 1, 2, 3, 4, 5, 6


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("truncated GGUF")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64()).decode("utf-8", "replace")

    def value(self, t):
        if t in SCALAR:
            fmt = SCALAR[t]
            return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u32()
            n = self.u64()
            if et in SCALAR and et != 7:
                fmt = SCALAR[et]
                sz = struct.calcsize(fmt)
                raw = self.read(sz * n)
                return list(struct.unpack("<%d%s" % (n, fmt[1]), raw))
            return [self.value(et) for _ in range(n)]
        raise ValueError("bad GGUF value type %d" % t)


def read_gguf(path, keys=None):
    """Returns (kv, tensors): kv holds the keys in `keys` (None = all small ones), tensors = [(name, type, shape)]"""
    kv = {}
    with open(path, "rb") as f:
        r = Reader(f)
        if r.read(4) != b"GGUF":
            raise ValueError("%s: not a GGUF" % path)
        r.u32()  # version
        n_tensors = r.u64()
        n_kv = r.u64()
        for _ in range(n_kv):
            k = r.string()
            t = r.u32()
            v = r.value(t)
            if keys is None or k in keys:
                kv[k] = v
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            shape = [r.u64() for _ in range(nd)]
            tt = r.u32()
            r.u64()  # offset
            tensors.append((name, GGML_TYPES.get(tt, "T%d" % tt), shape))
    return kv, tensors


TOK_KEYS = {"general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens",
            "tokenizer.ggml.token_type", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"}


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def decode_token(tok, model, ttype):
    """token string -> bytes it stands for (best effort, only used to find byte and whitespace tokens)"""
    if ttype == TT_BYTE:
        m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", tok)
        return bytes([int(m.group(1), 16)]) if m else tok.encode()
    if model == "gpt2":
        inv = {v: k for k, v in bytes_to_unicode().items()}
        try:
            return bytes(inv[c] for c in tok)
        except KeyError:
            return tok.encode()
    return tok.replace("▁", " ").encode()


def fixed_ids(kv):
    toks = kv["tokenizer.ggml.tokens"]
    types = kv.get("tokenizer.ggml.token_type") or [TT_NORMAL] * len(toks)
    model = kv.get("tokenizer.ggml.model", "")
    inv = {v: k for k, v in bytes_to_unicode().items()}
    keep, why = set(), Counter()
    for i, (tok, tt) in enumerate(zip(toks, types)):
        if tt == TT_UNUSED:
            continue
        if tt != TT_NORMAL:
            keep.add(i)
            why["non-normal type"] += 1
            continue
        if model == "gpt2":
            try:
                raw = bytes(inv[c] for c in tok)
            except KeyError:
                raw = tok.encode()
        else:
            raw = tok.replace("▁", " ").encode()
        if len(raw) == 1:
            keep.add(i)
            why["single byte"] += 1
        elif raw and not raw.strip():
            keep.add(i)
            why["whitespace only"] += 1
    return keep, why, types


def fingerprint(kv):
    toks = kv.get("tokenizer.ggml.tokens") or []
    return len(toks), hashlib.sha1("\n".join(toks).encode("utf-8", "replace")).hexdigest()[:12]


def head_info(tensors):
    out = []
    for name, tt, shape in tensors:
        if name in ("output.weight", "token_embd.weight") or "shared_head" in name or name.endswith("lm_head.weight"):
            ne, nb = BLOCK.get(tt, (1, 0))
            size = shape[0] // ne * nb * shape[1] if len(shape) == 2 else 0
            out.append("%s %s %s %.0f MB" % (name, tt, "x".join(map(str, shape)), size / 1e6))
    return out


def cmd_info(args):
    for p in args.files:
        kv, tensors = read_gguf(p, TOK_KEYS)
        n, h = fingerprint(kv)
        print("%s\n  arch=%s tokenizer=%s/%s n_tokens=%d token-hash=%s" % (
            p, kv.get("general.architecture"), kv.get("tokenizer.ggml.model"), kv.get("tokenizer.ggml.pre"), n, h))
        for line in head_info(tensors):
            print("  head:", line)


# ---------------------------------------------------------------- corpus + tokenization

def read_corpus(paths, exts=(".txt", ".md", ".py", ".cpp", ".h", ".cu", ".cuh", ".c", ".sh", ".json", ".jsonl", ".cmake", ".ini")):
    """documents: one per file; files over 64 KB are cut into chunks so that the hold-out is spread evenly"""
    docs = []
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                files += [os.path.join(root, n) for n in sorted(names) if n.lower().endswith(exts)]
        else:
            files.append(p)
    for fn in sorted(files):
        try:
            text = open(fn, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for i in range(0, len(text), 65536):
            docs.append(text[i:i + 65536])
    return docs


def tokenize(exe, model, docs):
    if not docs:
        return []
    ids = []
    # one call per batch of documents keeps the command line and the memory small
    batch, size = [], 0
    for d in docs + [None]:
        if d is not None:
            batch.append(d)
            size += len(d)
        if batch and (d is None or size > 1_000_000):
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", suffix=".txt", delete=False) as f:
                f.write("\n".join(batch))
            try:
                res = subprocess.run([exe, "-m", model, "-f", f.name, "--ids", "--no-bos", "--no-escape", "--log-disable"],
                                     capture_output=True, text=True, check=True)
            finally:
                os.unlink(f.name)
            m = re.search(r"\[([0-9,\s]*)\]", res.stdout)
            if m is None:
                raise RuntimeError("no token ids in the output of %s" % exe)
            ids += [int(x) for x in m.group(1).split(",") if x.strip()]
            batch, size = [], 0
    return ids


def cmd_build(args):
    kv, _ = read_gguf(args.model, TOK_KEYS)
    toks = kv["tokenizer.ggml.tokens"]
    n_vocab = len(toks)
    keep0, why, types = fixed_ids(kv)
    unused = {i for i, t in enumerate(types) if t == TT_UNUSED}

    docs = read_corpus(args.text)
    k = args.holdout_every
    train = [d for i, d in enumerate(docs) if i % k != k - 1]
    held = [d for i, d in enumerate(docs) if i % k == k - 1]
    ids_train = tokenize(args.tokenize, args.model, train)
    ids_held = tokenize(args.tokenize, args.model, held)
    counts = Counter(ids_train)
    print("corpus: %d docs (%d held out), %d training tokens, %d distinct ids, %d held-out tokens" % (
        len(docs), len(held), len(ids_train), len(counts), len(ids_held)))
    print("always kept: %d ids (%s)" % (len(keep0), ", ".join("%s %d" % kv_ for kv_ in why.items())))

    os.makedirs(args.outdir, exist_ok=True)
    ranked = [i for i, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0])) if i not in unused and i < n_vocab]
    for size in args.sizes:
        keep = set(keep0)
        if len(keep) > size:
            sys.exit("%d ids are always kept, more than %d" % (len(keep), size))
        for i in ranked:
            if len(keep) >= size:
                break
            keep.add(i)
        n_counted = len(keep) - len(keep0)
        for i in range(n_vocab):
            if len(keep) >= size:
                break
            if i not in unused:
                keep.add(i)
        name = "%s-%dk.txt" % (args.prefix, size // 1024) if size % 1024 == 0 else "%s-%d.txt" % (args.prefix, size)
        path = os.path.join(args.outdir, name)
        with open(path, "w") as f:
            f.write("\n".join(str(i) for i in sorted(keep)) + "\n")
        cov = 100.0 * sum(t in keep for t in ids_held) / max(1, len(ids_held))
        cov_tr = 100.0 * sum(t in keep for t in ids_train) / max(1, len(ids_train))
        print("%s: %d of %d ids (%d fixed, %d by frequency, %d lowest-unused); coverage train %.2f%% held-out %.2f%%" % (
            path, len(keep), n_vocab, len(keep0), n_counted, len(keep) - len(keep0) - n_counted, cov_tr, cov))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info", help="tokenizer fingerprint and LM head tensors of GGUF files")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_info)
    p = sub.add_parser("build", help="write the 16k/32k/64k lists")
    p.add_argument("-m", "--model", required=True, help="GGUF of the target model (only its vocabulary is loaded)")
    p.add_argument("--tokenize", required=True, help="CPU llama-tokenize binary")
    p.add_argument("--text", action="append", required=True, help="text file or directory, may be repeated")
    p.add_argument("--prefix", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[16384, 32768, 65536])
    p.add_argument("--holdout-every", type=int, default=20)
    p.set_defaults(fn=cmd_build)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
