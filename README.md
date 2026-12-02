# BM25 vs Embeddings vs Hybrid Search

Compares keyword search (BM25), dense embeddings (intfloat/e5-small-v2) and a 50/50 hybrid on a small
labelled dataset: 60 documents and 40 queries, one correct document per query.

The dataset was written with AI help and is small, so treat results as a demonstration of the method, not a benchmark.

## Run
```
pip install -r requirements.txt
python bm25_vs_embeddings.py
```
Outputs: `results_article2.csv` and `comparison_article2.png`.

## Metrics
Hit@1, Precision@3, Recall@3 and MRR.
