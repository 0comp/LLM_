"""Timing test for tokenisation.py. Does NOT import or modify tokenisation.py,
and never writes tokens.json / encoded.pt (saves go to a temp folder)."""
import ast, os, re, sys, json, time, tempfile, cProfile, pstats, io
from collections import Counter
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # LLM folder
SRC = os.path.join(ROOT, "tokenisation.py")
TXT = os.path.join(ROOT, "shakespeare.txt")
OUT = os.path.join(HERE, "timing_results.json")
TMP = tempfile.mkdtemp(prefix="tok_timing_")
WORD_RE = r" ?\w+| ?[^\w\s]+|\s+"

def load_module():
    """exec tokenisation.py without its top-level build()/update() calls."""
    tree = ast.parse(open(SRC, encoding="utf-8").read())
    def is_build_call(n):
        return (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Name) and n.value.func.id in ("build", "update"))
    tree.body = [n for n in tree.body if not is_build_call(n)]
    ns = {"__file__": SRC, "__name__": "tokenisation_timing"}
    exec(compile(tree, SRC, "exec"), ns)
    ns["TOKENS_PATH"] = os.path.join(TMP, "tokens.json")   # redirect saves
    ns["DATA_PATH"] = os.path.join(TMP, "encoded.pt")
    return ns

def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()

def timed(fn, *a, **k):
    sync(); t = time.perf_counter(); r = fn(*a, **k); sync()
    return r, time.perf_counter() - t

class Quiet:
    def __enter__(self): self.o = sys.stdout; sys.stdout = io.StringIO()
    def __exit__(self, *a): sys.stdout = self.o

def train_phases(ns, data, vocab, do_encode=True):
    """Replicates the lines of Tokens.train one by one so each can be timed."""
    tok = ns["Tokens"](); r = {}
    t = time.perf_counter(); tok.tokens = sorted(list(set(data))); tok.vocab_size = vocab
    r["char_set"] = time.perf_counter() - t
    t = time.perf_counter(); words = re.findall(WORD_RE, data); r["regex_split"] = time.perf_counter() - t
    t = time.perf_counter(); tok.data = Counter(tuple(w) for w in words); r["word_counter"] = time.perf_counter() - t
    t = time.perf_counter(); tok.pair_counts = Counter()
    for word, count in tok.data.items():
        for left, right in zip(word, word[1:]):
            tok.pair_counts[(left, right)] += count
    r["pair_counts"] = time.perf_counter() - t
    # wrap _merge_one on the instance to time every merge
    orig = tok._merge_one; per = []
    def wrapped():
        t0 = time.perf_counter(); res = orig(); per.append(time.perf_counter() - t0); return res
    tok._merge_one = wrapped
    t = time.perf_counter()
    with Quiet(): tok._merge(vocab)
    r["merge_total"] = time.perf_counter() - t
    r["n_merges"] = len(per)
    r["merge_per_100"] = [sum(per[i:i+100]) for i in range(0, len(per), 100)]
    _, r["build_lookup"] = timed(tok._build_lookup)
    r["n_tokens"] = len(tok.tokens)
    r["n_words_total"] = len(words); r["n_words_unique"] = len(set(words))
    if do_encode:
        tok.ids, r["encode_in_train"] = timed(tok.encode, data)
    return tok, words, r

def cached_encode(tok, words):
    """COMPARISON ONLY (not Oscar's code): same per-word algorithm, but each
    unique word is searched once and reused from a dict."""
    cache = {}; ids = []
    for w in words:
        if w not in cache:
            word = w; slots = [None] * len(word)
            while word.strip("\0"):
                p = next((k for k in tok.sorted_tokens if k in word), None)
                if p is None: break
                pos = word.find(p); word = word.replace(p, "\0" * len(p), 1)
                slots[pos] = tok.s_to_t[p]
            cache[w] = [s for s in slots if s is not None]
        ids += cache[w]
    return torch.tensor(ids, dtype=torch.long, device=ns["DEV"])

if __name__ == "__main__":
    T0 = time.perf_counter()
    ns = load_module()
    res = {"tmp_dir": TMP}
    data, res["read_file"] = timed(lambda: open(TXT, encoding="utf-8").read())
    res["chars"] = len(data)

    # warm up CUDA so the first tensor op isn't counted as encode time
    _, res["cuda_warmup"] = timed(lambda: torch.zeros(1, device=ns["DEV"]))

    print("== vocab 1000: train phases + full encode"); sys.stdout.flush()
    tok, words, r = train_phases(ns, data, 1000)
    res["v1000"] = r; print({k: v for k, v in r.items() if k != "merge_per_100"}); sys.stdout.flush()

    # encode time vs number of words (prefixes of the text)
    scaling = []
    for n in (1000, 5000, 20000, 50000):
        sub = "".join(words[:n]); _, t = timed(tok.encode, sub); scaling.append([n, t])
    scaling.append([len(words), r["encode_in_train"]])
    res["encode_vs_words"] = scaling

    ids_c, res["encode_cached_comparison"] = timed(cached_encode, tok, words)
    res["cached_matches_original"] = bool(torch.equal(ids_c, tok.ids))

    # _save split
    p_tok = os.path.join(TMP, "tokens.json")
    def jdump():
        with open(p_tok, "w", encoding="utf-8") as f: json.dump(tok.tokens, f)
    _, res["save_json_dump"] = timed(jdump)
    _, res["save_torch_save"] = timed(torch.save, tok.ids, ns["DATA_PATH"])
    _, res["save_total_method"] = timed(tok._save, p_tok)

    # _load split (fresh instance)
    t2 = ns["Tokens"]()
    def jload():
        with open(p_tok, encoding="utf-8") as f: t2.tokens = json.load(f)
    _, res["load_json_load"] = timed(jload)
    _, res["load_build_lookup"] = timed(t2._build_lookup)
    t2.ids, res["load_torch_load"] = timed(torch.load, ns["DATA_PATH"], map_location=ns["DEV"])
    t3 = ns["Tokens"](); _, res["load_total_method"] = timed(t3._load, p_tok)

    # decode + round trip test()
    out, res["decode_full"] = timed(tok.decode, tok.ids)
    res["decode_roundtrip_ok"] = out == data
    ns["tok"] = tok
    with Quiet(): _, res["test_full_text"] = timed(ns["test"], data)
    res["encoded_len"] = int(tok.ids.numel())
    json.dump(res, open(OUT, "w"), indent=1)

    # cProfile of train + encode (his real train(), vocab 1000)
    print("== cProfile"); sys.stdout.flush()
    tp = ns["Tokens"](); pr = cProfile.Profile()
    with Quiet():
        pr.enable(); tp.train(data, 1000); pr.disable()
    st = pstats.Stats(pr); st.sort_stats("cumulative")
    top = []
    for (fn, ln, name), (cc, nc, tt, ct, _) in sorted(st.stats.items(), key=lambda x: -x[1][3])[:18]:
        top.append({"func": f"{os.path.basename(fn)}:{ln}({name})", "calls": nc, "tottime": tt, "cumtime": ct})
    res["cprofile_top"] = top
    json.dump(res, open(OUT, "w"), indent=1)

    # scaling over vocab size: train fully, encode a 20k-word sample only
    for v in (500, 2000):
        if time.perf_counter() - T0 > 420: break
        print(f"== vocab {v}"); sys.stdout.flush()
        tk, _, rv = train_phases(ns, data, v, do_encode=False)
        _, rv["encode_20k_words_sample"] = timed(tk.encode, "".join(words[:20000]))
        res[f"v{v}"] = rv
        json.dump(res, open(OUT, "w"), indent=1)
    res["total_runtime"] = time.perf_counter() - T0
    json.dump(res, open(OUT, "w"), indent=1)
    print("done", res["total_runtime"])
