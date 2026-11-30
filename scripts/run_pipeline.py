"""Local (CPU-friendly) run of the same pipeline as the Colab notebook.

Writes results/run_results.json with metrics, loss curve, rank changes, 2-D projections and
example retrievals. Usage:  python scripts/run_pipeline.py [--epochs 3] [--batch 64]
"""
import argparse, json, os, time, pathlib
import numpy as np, pandas as pd, torch
from datasets import load_dataset, Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.training_args import BatchSamplers

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--max-seq", type=int, default=256)
ap.add_argument("--mini-batch", type=int, default=16, help="GradCache chunk size (memory saver)")
ap.add_argument("--limit", type=int, default=0, help="debug: use only N rows")
a = ap.parse_args()

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
BASE = "BAAI/bge-small-en-v1.5"
t0 = time.time(); R = {"base_model": BASE, "dataset": "virattt/financial-qa-10K",
                       "epochs": a.epochs, "batch_size": a.batch, "device": "cuda" if torch.cuda.is_available() else "cpu"}
log = lambda *x: print(f"[{time.time()-t0:7.1f}s]", *x, flush=True)

# 1. data
df = load_dataset("virattt/financial-qa-10K", split="train").to_pandas()
R["raw_rows"] = len(df)
df = df[["question", "answer", "context", "ticker", "filing"]].dropna()
df = df.drop_duplicates(subset=["question"]).reset_index(drop=True)
if a.limit: df = df.head(a.limit)
R["clean_rows"] = len(df); R["unique_contexts"] = int(df.context.nunique())
R["tickers"] = int(df.ticker.nunique())
R["top_tickers"] = df.ticker.value_counts().head(12).to_dict()
R["example_rows"] = df.sample(3, random_state=7)[["question", "answer", "context", "ticker", "filing"]].to_dict("records")
log("data", df.shape)

# 2. split by context
rng = np.random.default_rng(42)
ctxs = df.context.unique(); rng.shuffle(ctxs)
test_ctx = set(ctxs[: int(0.1 * len(ctxs))])
train_df = df[~df.context.isin(test_ctx)].reset_index(drop=True)
test_df = df[df.context.isin(test_ctx)].reset_index(drop=True)
assert not set(train_df.context) & set(test_df.context)
R["train_pairs"], R["test_queries"] = len(train_df), len(test_df)

# 3. evaluator
corpus = {f"c{i}": c for i, c in enumerate(df.context.unique())}
ctx2id = {c: k for k, c in corpus.items()}
queries = {f"q{i}": q for i, q in enumerate(test_df.question)}
relevant = {f"q{i}": {ctx2id[c]} for i, c in enumerate(test_df.context)}
R["corpus_size"] = len(corpus)
ev = InformationRetrievalEvaluator(queries=queries, corpus=corpus, relevant_docs=relevant, name="fin",
                                   accuracy_at_k=[1, 3, 5, 10], precision_recall_at_k=[10], mrr_at_k=[10],
                                   ndcg_at_k=[10], map_at_k=[10], batch_size=64, show_progress_bar=False)
KEYS = ["accuracy@1", "accuracy@3", "accuracy@5", "accuracy@10", "mrr@10", "ndcg@10"]
summ = lambda res: {k: round(float(res[f"fin_cosine_{k}"]), 4) for k in KEYS}

passages = df.drop_duplicates("context")[["context", "ticker", "filing"]].reset_index(drop=True)
P = passages.context.tolist()
gold_idx = np.array([P.index(c) for c in test_df.context]) if len(P) < 200 else \
    np.array(pd.Series(range(len(P)), index=P).loc[test_df.context].values)

def enc(m, texts):
    return m.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

def rank_info(m):
    idx = enc(m, P); qv = enc(m, test_df.question.tolist())
    S = qv @ idx.T
    gold_s = S[np.arange(len(S)), gold_idx]
    ranks = (S > gold_s[:, None]).sum(1) + 1
    S2 = S.copy(); S2[np.arange(len(S)), gold_idx] = -9
    return idx, qv, ranks, gold_s, S2.max(1)

device = R["device"]
model = SentenceTransformer(BASE, device=device)
model.max_seq_length = a.max_seq
R["mini_batch"] = a.mini_batch
R["embedding_dim"] = model.get_sentence_embedding_dimension(); R["max_seq_len"] = model.max_seq_length
log("baseline eval")
R["before"] = summ(ev(model))
idx_b, q_b, rank_b, gold_b, neg_b = rank_info(model)
log("before", R["before"])

# 5. fine-tune
train_ds = Dataset.from_pandas(train_df[["question", "context"]].rename(
    columns={"question": "anchor", "context": "positive"}), preserve_index=False)
args = SentenceTransformerTrainingArguments(
    output_dir=str(ROOT / "bge-small-financial-rag"), num_train_epochs=a.epochs,
    per_device_train_batch_size=a.batch, learning_rate=2e-5, warmup_ratio=0.1,
    fp16=torch.cuda.is_available(), batch_sampler=BatchSamplers.NO_DUPLICATES,
    save_strategy="steps", save_steps=10, save_total_limit=1, logging_steps=5, report_to="none", seed=42, disable_tqdm=False)
tr = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds,
                                loss=losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=a.mini_batch))
ckpts = sorted((ROOT / "bge-small-financial-rag").glob("checkpoint-*"))
if ckpts: log("resuming from", ckpts[-1].name)
ts = time.time(); tr.train(resume_from_checkpoint=bool(ckpts)); R["train_seconds"] = round(time.time() - ts, 1)
R["loss_curve"] = [{"step": h["step"], "loss": round(h["loss"], 4), "epoch": round(h["epoch"], 3)}
                   for h in tr.state.log_history if "loss" in h]
R["total_steps"] = tr.state.global_step
model.save(str(ROOT / "bge-small-financial-rag"))
log("trained in", R["train_seconds"], "s")

R["after"] = summ(ev(model))
idx_f, q_f, rank_f, gold_f, neg_f = rank_info(model)
log("after", R["after"])

# rank movement + margins
bucket = lambda r: np.select([r == 1, r <= 3, r <= 10, r <= 100], ["1", "2-3", "4-10", "11-100"], "100+")
R["rank_buckets"] = {"before": pd.Series(bucket(rank_b)).value_counts().to_dict(),
                     "after": pd.Series(bucket(rank_f)).value_counts().to_dict()}
R["rank_moves"] = {"improved": int((rank_f < rank_b).sum()), "same": int((rank_f == rank_b).sum()),
                   "worse": int((rank_f > rank_b).sum())}
R["median_rank"] = {"before": float(np.median(rank_b)), "after": float(np.median(rank_f))}
R["margin"] = {"before_gold_mean": round(float(gold_b.mean()), 4), "before_neg_mean": round(float(neg_b.mean()), 4),
               "after_gold_mean": round(float(gold_f.mean()), 4), "after_neg_mean": round(float(neg_f.mean()), 4)}
hist = lambda x: np.histogram(x, bins=np.linspace(0, 1, 41))[0].tolist()
R["score_hist"] = {"bins": np.linspace(0, 1, 41).round(3).tolist(),
                   "before_gold": hist(gold_b), "before_neg": hist(neg_b),
                   "after_gold": hist(gold_f), "after_neg": hist(neg_f)}

# example retrievals: fine-tuned wins (gold not in base top-5, in FT top-1/3)
def topk(idx, qv, i, k=3):
    s = idx @ qv[i]; t = np.argsort(-s)[:k]
    return [{"text": P[j], "ticker": passages.ticker[j], "filing": passages.filing[j],
             "score": round(float(s[j]), 3), "gold": bool(j == gold_idx[i])} for j in t]
wins = np.where((rank_b > 5) & (rank_f <= 1))[0][:6]
if len(wins) < 3: wins = np.where(rank_f < rank_b)[0][:6]
R["examples"] = [{"question": test_df.question[i], "answer": test_df.answer[i], "ticker": test_df.ticker[i],
                  "rank_before": int(rank_b[i]), "rank_after": int(rank_f[i]),
                  "base_top3": topk(idx_b, q_b, i), "ft_top3": topk(idx_f, q_f, i)} for i in wins]
loss_ex = np.where(rank_f > rank_b)[0][:2]
R["regressions"] = [{"question": test_df.question[i], "rank_before": int(rank_b[i]),
                     "rank_after": int(rank_f[i])} for i in loss_ex]

# 2-D map: PCA of a few companies' test questions + their passages, before vs after
from sklearn.decomposition import PCA
tick = test_df.ticker.value_counts().head(5).index.tolist()
sel = np.where(test_df.ticker.isin(tick))[0][:250]
def proj(idx, qv):
    X = np.vstack([qv[sel], idx[gold_idx[sel]]])
    Y = PCA(2, random_state=0).fit_transform(X)
    Y = (Y - Y.min(0)) / (Y.max(0) - Y.min(0)); return Y.round(4).tolist()
R["pca"] = {"tickers": test_df.ticker.values[sel].tolist(), "n": int(len(sel)),
            "before": proj(idx_b, q_b), "after": proj(idx_f, q_f)}

# toy similarity demo for the explainer
demo_q = "What area did NVIDIA initially focus on?"
R["demo_query"] = demo_q
R["demo_search"] = {"base": [], "ft": []}
for name, (m_idx, m) in {"ft": (idx_f, model)}.items():
    qv = enc(m, [demo_q])[0]; s = m_idx @ qv; t = np.argsort(-s)[:3]
    R["demo_search"][name] = [{"text": P[j], "ticker": passages.ticker[j], "score": round(float(s[j]), 3)} for j in t]
bm = SentenceTransformer(BASE, device=device); bm.max_seq_length = a.max_seq; qv = enc(bm, [demo_q])[0]; s = idx_b @ qv; t = np.argsort(-s)[:3]
R["demo_search"]["base"] = [{"text": P[j], "ticker": passages.ticker[j], "score": round(float(s[j]), 3)} for j in t]
R["demo_vector_head"] = enc(model, [demo_q])[0][:12].round(3).tolist()

R["total_seconds"] = round(time.time() - t0, 1)
(OUT / "run_results.json").write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
log("DONE ->", OUT / "run_results.json")
