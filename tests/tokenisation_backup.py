import torch 
DT = torch.float32
DEV = torch.device("cuda")
from collections import Counter
import re
import json, os
BASE = os.path.dirname(os.path.abspath(__file__))
TOKENS_PATH = os.path.join(BASE, "tokens.json")
DATA_PATH = os.path.join(BASE, "encoded.pt")
# DETTA MÅSTE BLI BPE FÖR RIKTIG SCALING MED AI 



class Tokens:
    def __init__(self):
        self.tokens = []
        self.s_to_t = {}
        self.t_to_s = {}
        self.sorted_tokens = []
        self.decode = lambda l: "".join(self.t_to_s[i] for i in (l.tolist() if isinstance(l, torch.Tensor) else l))
        self.vocab_size: int = 0

    def train(self, data, vocab_size):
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
        text = re.findall(r" ?\w+| ?[^\w\s]+|\s+", text)
        ids = []
        for word in text:
  
            slots = [None] * len(word)
            while word.strip("\0"):
             
                prominant = next((key for key in self.sorted_tokens if key in word), None)
                if prominant is None:
                     break
                tok_id = self.s_to_t[prominant]
                pos = word.find(prominant)
                word = word.replace(prominant, "\0" * len(prominant), 1)

                slots[pos] = tok_id
                
            
            ids += [s for s in slots if s is not None]
            
        return torch.tensor(ids, dtype=torch.long, device=DEV)
        


    def _merge_one(self):
        if not self.pair_counts:
            return self.data, None, len(self.tokens)
        left_symbol, right_symbol = max(self.pair_counts, key=self.pair_counts.get)
        merge = left_symbol + right_symbol

    # 3. merge the winning pair inside every word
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
        self.pair_counts = +self.pair_counts
    # 4. hand back the new words and the new token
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
        

tok = Tokens()

def get():
    if os.path.exists(TOKENS_PATH):
        if len(tok.tokens) < 1:
            tok._load(TOKENS_PATH)
        
        return tok
    raise FileNotFoundError("No tokens.json or encoded.pt found, run build() first")


def build(data, vocabsize):
    full = ""
    for path in data:
        with open(path, 'r', encoding="utf-8") as f:
            full += f.read()
    print("read data")
    tok.train(full, vocabsize)
    tok._save()
    
    return tok


def test(testdata):
    print((out := tok.decode(tok.encode(testdata))) == testdata or f"False: first difference at index {next((i for i, (a, b) in enumerate(zip(out, testdata)) if a != b), min(len(out), len(testdata)))}, missing chars {set(testdata) - set(tok.s_to_t)}")
build(["shakespeare.txt"], 1000)