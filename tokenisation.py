"""
tokenisation.py

A small subword tokenizer I wrote for my own language model. It learns a
vocabulary from a text file with byte-pair merging (start with single
characters, keep joining the most common neighbouring pair), then turns
text into a tensor of token ids and back again.

Quick start:

    from tokenisation import build, get, test

    build(["shakespeare.txt"], 1000)   # train once, writes tokens.json + encoded.pt
    tok = get()                        # later runs: just load from disk

    ids = tok.encode("To be, or not to be")   # LongTensor on the GPU
    text = tok.decode(ids)                    # back to a string
    tok.vocab_size                            # size for the embedding layer
    tok.ids                                   # the whole training text, already encoded

    test("some text")                  # prints True if it survives a round trip

Things to know:
  - Characters that never showed up in the training text are skipped when
    encoding, so they disappear on decode. test() tells you which ones.
  - Running this file directly retrains and overwrites the saved files
    (see the build(...) call at the bottom).
  - Needs a CUDA GPU, since encode puts the tensor on DEV.
"""

import torch
DT = torch.float32
DEV = torch.device("cuda")
from collections import Counter
import re
import json, os
# Saved files live next to this script, wherever you run it from.
BASE = os.path.dirname(os.path.abspath(__file__))
TOKENS_PATH = os.path.join(BASE, "tokens.json")
DATA_PATH = os.path.join(BASE, "encoded.pt")
# DETTA MÅSTE BLI BPE FÖR RIKTIG SCALING MED AI


class Tokens:
    """Holds the vocabulary plus encode/decode. Use get() or build() instead of
    making your own unless you know you want a fresh one."""
    def __init__(self):
        self.tokens = []
        self.s_to_t = {}
        self.t_to_s = {}
        self.sorted_tokens = []
        # decode(ids) works on a list or a tensor and returns the text.
        self.decode = lambda l: "".join(self.t_to_s[i] for i in (l.tolist() if isinstance(l, torch.Tensor) else l))
        self.vocab_size: int = 0

    def train(self, data, vocab_size):
        """Learn a vocab of about vocab_size tokens from the string data, then
        encode all of data into self.ids. Slow on big text, so normally you call
        build() which also saves the result."""
        self.tokens = sorted(list(set(data)))
        self.vocab_size = vocab_size
        words = re.findall(r" ?\w+| ?[^\w\s]+|\s+", data)
        self.data = Counter(tuple(word) for word in words)
        self.pair_counts = Counter()
        for word, count in self.data.items():
            for left, right in zip(word, word[1:]):
                self.pair_counts[(left, right)] += count
        self._merge(self.vocab_size)
        self._build_lookup()
        self.ids = self.encode(data)

    def _build_lookup(self):
        self.s_to_t = {ch: i for i, ch in enumerate(self.tokens)}
        self.t_to_s = {i: ch for i, ch in enumerate(self.tokens)}
        self.sorted_tokens = sorted(self.tokens, key=len, reverse=True)
        self.vocab_size = len(self.tokens)

    def _save(self, path=TOKENS_PATH):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.tokens, f)
        torch.save(self.ids, DATA_PATH)

    def _load(self, path=TOKENS_PATH):
        with open(path, "r", encoding="utf-8") as f:
            self.tokens = json.load(f)
        self._build_lookup()
        self.ids = torch.load(DATA_PATH, map_location=DEV)

    def encode(self, text):
        """Turn a string into a 1-D LongTensor of token ids on the GPU.

        Each word is matched greedily: the longest known token gets placed first,
        then the gaps around it are filled the same way."""
        text = re.findall(r" ?\w+| ?[^\w\s]+|\s+", text)
        ids = []
        for word in text:

            # slot i ends up holding the id of the token that starts at character i
            slots = [None] * len(word)
            while word.strip("\0"):

                prominant = next((key for key in self.sorted_tokens if key in word), None)
                if prominant is None:
                    break
                tok_id = self.s_to_t[prominant]
                pos = word.find(prominant)
                # same number of \0 as the match, so later positions don't shift
                word = word.replace(prominant, "\0" * len(prominant), 1)

                slots[pos] = tok_id

            ids += [s for s in slots if s is not None]

        return torch.tensor(ids, dtype=torch.long, device=DEV)

    def _merge_one(self):
        if not self.pair_counts:
            return self.data, None, len(self.tokens)
        left_symbol, right_symbol = max(self.pair_counts, key=self.pair_counts.get)
        merge = left_symbol + right_symbol

        # merge the winning pair inside every word
        new_data = {}
        for word, count in self.data.items():
            if left_symbol not in word:
                new_data[word] = count
                continue
            merged_tokens = []
            position = 0
            while position < len(word):
                has_next_symbol = position < len(word) - 1
                if (has_next_symbol
                        and left_symbol == word[position]
                        and right_symbol == word[position + 1]):
                    merged_tokens.append(merge)
                    position += 2
                else:
                    merged_tokens.append(word[position])
                    position += 1

            for left, right in zip(word, word[1:]):
                self.pair_counts[(left, right)] -= count
            for left, right in zip(merged_tokens, merged_tokens[1:]):
                self.pair_counts[(left, right)] += count
            new_data[tuple(merged_tokens)] = count
        # the + drops pairs that went down to zero
        self.pair_counts = +self.pair_counts
        # hand back the new words and the new token
        return new_data, merge, len(self.tokens)

    def _merge(self, wanted_vocab_size):
        tokens = []
        count = 0
        while count < wanted_vocab_size-1:
            full, tokens, count = self._merge_one()

            if tokens is None:
                break
            self.data = full
            self.tokens.append(tokens)
            if count % 100 == 0:
                print(count)


# One shared instance, so get(), build() and test() all use the same vocab.
tok = Tokens()

def get():
    """Return the shared tokenizer, loading tokens.json and encoded.pt the
    first time. Raises FileNotFoundError if build() has never been run."""
    if os.path.exists(TOKENS_PATH):
        if len(tok.tokens) < 1:
            tok._load(TOKENS_PATH)

        return tok
    raise FileNotFoundError("No tokens.json or encoded.pt found, run build() first")


def build(data, vocabsize):
    """Train on one or more text files and save everything to disk.

    data is a list of file paths, e.g. ["shakespeare.txt"]. vocabsize is how
    many tokens you want in the end (1000 is a good start)."""
    full = ""
    for path in data:
        with open(path, 'r', encoding="utf-8") as f:
            full += f.read()
    print("read data")
    tok.train(full, vocabsize)
    tok._save()

    return tok


def test(testdata):
    """Encode then decode testdata and check you get the exact same string back.
    Prints True, or where the output first differs and which characters are
    missing from the vocab."""
    print((out := tok.decode(tok.encode(testdata))) == testdata or f"False: first difference at index {next((i for i, (a, b) in enumerate(zip(out, testdata)) if a != b), min(len(out), len(testdata)))}, missing chars {set(testdata) - set(tok.s_to_t)}")


build(["shakespeare.txt"], 1000)
