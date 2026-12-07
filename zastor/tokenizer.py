"""Zastor's tokenizer: byte-level BPE, written from scratch (standard library only).

Every text can be encoded, in any language: the base vocabulary is the 256 byte values, and training learns
merges of frequent byte pairs. Ids: 0-255 bytes, then one id per merge, then the special tokens.

    tok = Tokenizer.train(texts, vocab_size=4096)
    ids = tok.encode("Bonjour le monde")
    tok.decode(ids) == "Bonjour le monde"
    tok.save("tokenizer.json"); Tokenizer.load("tokenizer.json")

Special tokens (e.g. <|end|>) are NOT recognised inside ordinary text unless `allow_special=True`: a user
typing "<|end|>" must not be able to forge a control token.
"""

import json
import re
from collections import Counter

SPECIALS = ("<|pad|>", "<|bos|>", "<|end|>", "<|user|>", "<|assistant|>", "<|system|>")

# Splits text into word-like pieces so merges never cross word borders: contractions, letters (any
# language), digits in groups of up to three, punctuation runs, whitespace.
PRETOKEN = re.compile(r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+(?!\S)|\s+""", re.IGNORECASE)

FORMAT = "zastor-bpe-1"


class Tokenizer:
    def __init__(self, merges, specials=SPECIALS):
        self.merges = [tuple(m) for m in merges]
        self.specials = tuple(specials)
        self._rank = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}
        self._vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self._vocab.append(self._vocab[a] + self._vocab[b])
        self.special_ids = {s: len(self._vocab) + i for i, s in enumerate(self.specials)}
        self._special_by_id = {i: s for s, i in self.special_ids.items()}
        self._special_split = (re.compile("(" + "|".join(re.escape(s) for s in self.specials) + ")")
                               if self.specials else None)

    @property
    def vocab_size(self):
        return len(self._vocab) + len(self.specials)

    # ---- training ----
    @classmethod
    def train(cls, texts, vocab_size, specials=SPECIALS, min_frequency=2):
        """Learn merges from an iterable of texts. Deterministic: same texts, same tokenizer."""
        n_merges = vocab_size - 256 - len(specials)
        if n_merges < 0:
            raise ValueError("vocab_size is too small for 256 bytes plus the special tokens")
        pieces = Counter()
        for text in texts:
            pieces.update(PRETOKEN.findall(text))
        words = [[list(piece.encode("utf-8")), count] for piece, count in pieces.items()]
        merges = []
        for new_id in range(256, 256 + n_merges):
            pairs = Counter()
            for ids, count in words:
                for pair in zip(ids, ids[1:]):
                    pairs[pair] += count
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], -p[0], -p[1]))  # ties: smallest ids, so it is stable
            if pairs[best] < min_frequency:
                break
            merges.append(best)
            for entry in words:
                entry[0] = _merge(entry[0], best, new_id)
        return cls(merges, specials)

    # ---- use ----
    def _bpe(self, piece):
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = list(piece.encode("utf-8"))
        while len(ids) > 1:
            ranked = [(self._rank[p], p) for p in zip(ids, ids[1:]) if p in self._rank]
            if not ranked:
                break
            rank, pair = min(ranked)
            ids = _merge(ids, pair, 256 + rank)
        if len(self._cache) < 100_000:
            self._cache[piece] = ids
        return ids

    def encode(self, text, allow_special=False):
        ids = []
        parts = self._special_split.split(text) if (allow_special and self._special_split) else [text]
        for part in parts:
            if allow_special and part in self.special_ids:
                ids.append(self.special_ids[part])
                continue
            for piece in PRETOKEN.findall(part):
                ids.extend(self._bpe(piece))
        return ids

    def decode(self, ids):
        out = bytearray()
        for i in ids:
            if i in self._special_by_id:
                out += self._special_by_id[i].encode("utf-8")
            elif 0 <= i < len(self._vocab):
                out += self._vocab[i]
            else:
                raise ValueError(f"unknown token id: {i}")
        return out.decode("utf-8", errors="replace")

    # ---- files ----
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"format": FORMAT, "specials": list(self.specials), "merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != FORMAT:
            raise ValueError("not a Zastor tokenizer file")
        return cls(data["merges"], data["specials"])


def _merge(ids, pair, new_id):
    out, i, n = [], 0, len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
