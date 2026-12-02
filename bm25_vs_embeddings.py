import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import re
import time
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from sentence_transformers import SentenceTransformer

# ---------- Load data (same files as Article 1) ----------
documents = pd.read_csv("documents.csv")
queries = pd.read_csv("queries.csv")

doc_ids = documents["id"].tolist()
doc_texts = documents["content"].tolist()
titles = dict(zip(documents["id"], documents["title"]))
q_texts = queries["query"].tolist()
answers = queries["relevant_id"].tolist()
K = 3

# ---------- BM25 (written out so there is nothing extra to install) ----------
STOP = set("a an and are as at be by can do does for from how in into is it its of on or "
           "that the their to use used using what which who why with you your".split())

def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in corpus]
        self.len = np.array([len(d) for d in corpus], dtype=float)
        self.avg = self.len.mean()
        n = len(corpus)
        df = Counter(t for d in self.docs for t in d)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens):
        s = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for t in query_tokens:
                if t in d:
                    tf = d[t]
                    s[i] += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
        return s

# ---------- Metrics (same definitions as Article 1) ----------
def ranks_from_scores(scores):
    ranks = []
    for i, ans in enumerate(answers):
        order = np.argsort(-scores[i], kind="stable")
        ranked_ids = [doc_ids[j] for j in order]
        ranks.append(ranked_ids.index(ans) + 1)
    return np.array(ranks)

def summarize(ranks):
    return {
        "Hit@1": np.mean(ranks == 1),
        f"Precision@{K}": np.mean(ranks <= K) / K,
        f"Recall@{K}": np.mean(ranks <= K),
        "MRR": np.mean(1.0 / ranks),
    }

# ---------- 1. BM25 ----------
start = time.time()
bm25 = BM25([tokenize(t) for t in doc_texts])
bm25_scores = np.array([bm25.scores(tokenize(q)) for q in q_texts])
bm25_time = time.time() - start

# ---------- 2. Embeddings (best model from Article 1) ----------
model = SentenceTransformer("intfloat/e5-small-v2")
start = time.time()
d_emb = model.encode(["passage: " + t for t in doc_texts], normalize_embeddings=True, show_progress_bar=False)
q_emb = model.encode(["query: " + q for q in q_texts], normalize_embeddings=True, show_progress_bar=False)
emb_scores = np.asarray(q_emb) @ np.asarray(d_emb).T
emb_time = time.time() - start

# ---------- 3. Hybrid: scale each method's scores to 0-1 per query, then blend ----------
def scale(m):
    lo, hi = m.min(axis=1, keepdims=True), m.max(axis=1, keepdims=True)
    return (m - lo) / (hi - lo + 1e-9)

hybrid_scores = 0.5 * scale(bm25_scores) + 0.5 * scale(emb_scores)

# ---------- Run ----------
methods = {
    "BM25": (bm25_scores, bm25_time),
    "e5-small-v2": (emb_scores, emb_time),
    "Hybrid (50/50)": (hybrid_scores, bm25_time + emb_time),
}

rows, all_ranks = {}, {}
for name, (sc, secs) in methods.items():
    r = ranks_from_scores(sc)
    all_ranks[name] = r
    rows[name] = {**summarize(r), "Time (s)": secs}

table = pd.DataFrame(rows).T.round(4)
print("\n===== RESULTS =====")
print(table.to_string())
table.to_csv("results_article2.csv")

# ---------- Misses ----------
print("\n===== RANK-1 MISSES =====")
for name, r in all_ranks.items():
    bad = np.where(r > 1)[0]
    print(f"\n{name}: {len(bad)} miss(es) out of {len(q_texts)}")
    for i in bad:
        scores = methods[name][0][i]
        got = doc_ids[int(np.argmax(scores))]
        print(f"  Query:    {q_texts[i]}")
        print(f"  Expected: {titles[answers[i]]} (ranked #{r[i]})")
        print(f"  Got:      {titles[got]}")

# ---------- Where methods disagree ----------
print("\n===== WHO WINS WHERE =====")
b, e = all_ranks["BM25"], all_ranks["e5-small-v2"]
print("BM25 right, embeddings wrong:")
for i in np.where((b == 1) & (e > 1))[0]:
    print("  ", q_texts[i])
print("Embeddings right, BM25 wrong:")
for i in np.where((e == 1) & (b > 1))[0]:
    print("  ", q_texts[i])

# ---------- Chart ----------
table[["Hit@1", f"Recall@{K}", "MRR"]].plot(kind="bar", figsize=(7.5, 4))
plt.title("BM25 vs embeddings vs hybrid")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("comparison_article2.png", dpi=150)
print("\nSaved: results_article2.csv and comparison_article2.png")
