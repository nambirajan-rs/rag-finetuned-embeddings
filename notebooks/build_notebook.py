"""Builds a fresh, output-free copy of the notebook: 01_finetune_embeddings_blank.ipynb (run: python build_notebook.py).
The committed 01_finetune_embeddings.ipynb is the Colab-run version with real outputs."""
import json, pathlib

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                               "outputs": [], "source": s.strip("\n")})

md("""
# Fine-tuning an embedding model for financial-document RAG

**Goal:** make retrieval (the "R" in RAG) better on a specific domain, financial annual reports, and **measure** the gain.

**Plan**
1. Load the `virattt/financial-qa-10K` dataset (7,000 question/context pairs from real 10-K filings)
2. Split it **by context**, so no test passage is seen during training (this prevents data leakage)
3. Measure the base model `BAAI/bge-small-en-v1.5`: Hit@k, MRR@10, NDCG@10
4. Fine-tune with **MultipleNegativesRankingLoss** (contrastive learning with in-batch negatives)
5. Measure again, then compare
6. Build a search index with **both** models, then ask **Gemini** using each one's retrieved passages (full RAG)
7. Launch a **Gradio** web demo with a free public link
8. *(Optional)* Push the model to the Hugging Face Hub

> **Gemini key:** click the key icon (**Secrets**) in Colab's left sidebar → Add new secret → Name `GEMINI_API_KEY`, paste your key, switch on "Notebook access". Never paste the key into a cell.

> **Runtime:** Runtime → Change runtime type → **T4 GPU**. Training takes about 5–10 minutes.
""")

code("""
!pip -q install -U sentence-transformers datasets accelerate google-genai gradio
""")

md("""
## 1. Load and clean the data
Each row has a question, the context sentence that answers it, and its source (ticker + filing).
""")
code("""
import numpy as np, pandas as pd, torch, json
from datasets import load_dataset, Dataset

ds = load_dataset("virattt/financial-qa-10K", split="train")
df = ds.to_pandas()[["question", "answer", "context", "ticker", "filing"]].dropna()
df = df.drop_duplicates(subset=["question"]).reset_index(drop=True)
print(df.shape)
print("unique contexts:", df["context"].nunique())
df.head(3)
""")

md("""
## 2. Split by context (prevent leakage)
If we split by row, the same passage could appear in both train and test, and the model would just
"remember" it, so the test score would look better than it really is. Splitting by **unique context**
keeps every test passage unseen during training.

**Interview point:** "How did you avoid leakage in your evaluation?"
""")
code("""
rng = np.random.default_rng(42)
contexts = df["context"].unique()
rng.shuffle(contexts)
test_ctx = set(contexts[: int(0.1 * len(contexts))])

train_df = df[~df["context"].isin(test_ctx)].reset_index(drop=True)
test_df = df[df["context"].isin(test_ctx)].reset_index(drop=True)
print("train:", len(train_df), " test:", len(test_df))
assert not set(train_df.context) & set(test_df.context), "leakage!"
""")

md("""
## 3. The evaluator: how retrieval is measured
- **Corpus** = ALL unique passages (train + test), about 7,000 documents to search, like a real RAG index
- **Queries** = test questions only
- For each query, is its true passage in the top k?
  - **Hit@k (accuracy@k):** found in the top k, yes or no
  - **MRR@10:** 1/rank of the correct passage (1st = 1.0, 2nd = 0.5, ...). Rewards ranking it high.
  - **NDCG@10:** a ranking-quality score that also rewards higher positions
""")
code("""
from sentence_transformers import SentenceTransformer
from sentence_transformers.evaluation import InformationRetrievalEvaluator

corpus = {f"c{i}": c for i, c in enumerate(df["context"].unique())}
ctx2id = {c: k for k, c in corpus.items()}
queries = {f"q{i}": q for i, q in enumerate(test_df["question"])}
relevant = {f"q{i}": {ctx2id[c]} for i, c in enumerate(test_df["context"])}

evaluator = InformationRetrievalEvaluator(
    queries=queries, corpus=corpus, relevant_docs=relevant, name="fin",
    accuracy_at_k=[1, 3, 5, 10], precision_recall_at_k=[10], mrr_at_k=[10], ndcg_at_k=[10],
    map_at_k=[10], batch_size=64, show_progress_bar=False,
)

KEYS = ["accuracy@1", "accuracy@3", "accuracy@5", "accuracy@10", "mrr@10", "ndcg@10"]
def summarize(res):
    return {k: round(res[f"fin_cosine_{k}"], 4) for k in KEYS}
""")

md("""
## 4. Baseline: the model before fine-tuning
""")
code("""
BASE = "BAAI/bge-small-en-v1.5"
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

model = SentenceTransformer(BASE, device=device)
before = summarize(evaluator(model))
before
""")

md("""
## 5. Fine-tune with MultipleNegativesRankingLoss
Training data = (anchor = question, positive = its context) pairs. **No negatives are needed:**
in a batch of 64, every other context in the batch is used as a negative for each question
(*in-batch negatives*). The loss pulls each question towards its own context and pushes it away from the other 63.

- `NO_DUPLICATES` batch sampler: the same context must not appear twice in one batch. Otherwise it
  would be treated as a negative for a question it actually answers (a *false negative*).
- A bigger batch means more negatives, which usually gives a better model.
- A small learning rate (2e-5) nudges the model's existing knowledge instead of overwriting it.
""")
code("""
from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
from sentence_transformers.training_args import BatchSamplers

train_ds = Dataset.from_pandas(
    train_df[["question", "context"]].rename(columns={"question": "anchor", "context": "positive"}),
    preserve_index=False,
)
loss = losses.MultipleNegativesRankingLoss(model)

args = SentenceTransformerTrainingArguments(
    output_dir="bge-small-financial-rag",
    num_train_epochs=3,
    per_device_train_batch_size=64,
    learning_rate=2e-5,
    warmup_ratio=0.1,
    fp16=torch.cuda.is_available(),
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    save_strategy="no",
    logging_steps=20,
    report_to="none",
    seed=42,
)
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=train_ds, loss=loss)
trainer.train()
""")

md("""
## 6. After fine-tuning: compare
""")
code("""
after = summarize(evaluator(model))
cmp = pd.DataFrame({"base": before, "fine-tuned": after})
cmp["gain (pts)"] = ((cmp["fine-tuned"] - cmp["base"]) * 100).round(2)
cmp
""")

md("""
**Write these numbers in the README.** If the gain is small or negative, that's still a valid result:
it means the base model already handles this domain well. Report it honestly and explain why.
""")

md("""
## 7. Build the RAG search index (base vs fine-tuned)
Each passage becomes a vector. To search, we embed the question and take the passages with the highest
**cosine similarity** (the vectors are normalized, so this is just a dot product). This is what a vector DB
such as Chroma or FAISS does under the hood. With about 7,000 passages, plain NumPy is fast enough.
""")
code("""
model.save("bge-small-financial-rag")                       # fine-tuned copy on disk
ft_model = model
base_model = SentenceTransformer(BASE, device=device)       # fresh, untouched base model

passages = df.drop_duplicates("context")[["context", "ticker", "filing"]].reset_index(drop=True)

def build_index(m):
    return m.encode(passages["context"].tolist(), batch_size=128,
                    normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)

idx_base = build_index(base_model)
idx_ft = build_index(ft_model)
print("index shape:", idx_ft.shape)          # (num_passages, 384)

def search(m, idx, question, k=5):
    qv = m.encode([question], normalize_embeddings=True, convert_to_numpy=True)[0]
    scores = idx @ qv
    top = np.argsort(-scores)[:k]
    return [{"rank": r + 1, "text": passages.context[i], "ticker": passages.ticker[i],
             "filing": passages.filing[i], "score": round(float(scores[i]), 3)} for r, i in enumerate(top)]

search(ft_model, idx_ft, "What area did NVIDIA initially focus on?", k=3)
""")

md("""
## 8. Add Gemini: the "G" in RAG
The retrieved passages go into the prompt. The LLM must answer **only** from them and cite `[n]`.
If the answer isn't there, it must say so. This is how RAG reduces hallucination.
""")
code("""
import time
from google import genai
from google.colab import userdata

client = genai.Client(api_key=userdata.get("GEMINI_API_KEY"))
GEMINI_MODEL = "gemini-3.5-flash-lite"   # free tier: lite models have the biggest quota

def rag_answer(m, idx, question, k=5):
    hits = search(m, idx, question, k)
    sources = "\\n\\n".join(f"[{h['rank']}] ({h['ticker']} {h['filing']}) {h['text']}" for h in hits)
    prompt = (
        "Answer the question using ONLY the sources below. Cite sources inline like [1]. "
        "If the answer is not in the sources, reply exactly: Not found in the provided filings.\\n\\n"
        f"Sources:\\n{sources}\\n\\nQuestion: {question}\\nAnswer:"
    )
    text = "[Gemini error]"
    for name in [GEMINI_MODEL, "gemini-3.1-flash-lite"]:   # fall back if the main model is busy
        try:
            text = client.models.generate_content(model=name, contents=prompt).text
            break
        except Exception as e:                  # 503 busy / quota / network
            text = f"[Gemini error] {e}"
    return text, hits

ans, hits = rag_answer(ft_model, idx_ft, "What area did NVIDIA initially focus on?")
print(ans)
""")

md("""
## 9. Side by side: where fine-tuning changes the answer
From unseen **test** questions, find the ones where the fine-tuned model retrieves the right passage
in its top 5 and the base model does not. Then ask Gemini with each model's passages and compare
both answers with the true answer.
""")
code("""
sample = test_df.sample(min(300, len(test_df)), random_state=1).reset_index(drop=True)

def hit_at5(m, idx):
    qv = m.encode(sample.question.tolist(), normalize_embeddings=True, batch_size=128, convert_to_numpy=True)
    top = np.argsort(-(qv @ idx.T), axis=1)[:, :5]
    return np.array([sample.context[i] in set(passages.context.iloc[top[i]]) for i in range(len(sample))])

hb, hf = hit_at5(base_model, idx_base), hit_at5(ft_model, idx_ft)
print(f"Hit@5 on {len(sample)} test questions -> base: {hb.mean():.1%}  fine-tuned: {hf.mean():.1%}")
print("fine-tuned wins:", int((hf & ~hb).sum()), "  base wins:", int((hb & ~hf).sum()))
wins = sample[hf & ~hb].head(3)
""")
code("""
for _, row in wins.iterrows():
    a_base, _ = rag_answer(base_model, idx_base, row.question)
    time.sleep(5)                                   # stay under the free-tier rate limit
    a_ft, _ = rag_answer(ft_model, idx_ft, row.question)
    time.sleep(5)
    print("=" * 100)
    print("Q:          ", row.question)
    print("TRUE:       ", row.answer)
    print("BASE:       ", a_base.strip())
    print("FINE-TUNED: ", a_ft.strip())
""")

md("""
## 10. Web demo (free deployment from Colab)
`share=True` gives a public `https://....gradio.live` link. It lasts up to a week, as long as this notebook is running.
Open it on your phone and try your own questions about companies in the dataset (e.g. NVIDIA, Apple, Tesla).
""")
code("""
import gradio as gr

def compare(question):
    a_base, h_base = rag_answer(base_model, idx_base, question)
    a_ft, h_ft = rag_answer(ft_model, idx_ft, question)
    fmt = lambda hs: "\\n\\n".join(f"**[{h['rank']}] {h['ticker']} {h['filing']}** (score {h['score']})  \\n{h['text']}" for h in hs)
    return a_base, fmt(h_base), a_ft, fmt(h_ft)

with gr.Blocks(title="10-K RAG") as demo:
    gr.Markdown("## Ask the 10-K filings: base vs fine-tuned embeddings (+ Gemini)")
    q = gr.Textbox(label="Question", placeholder="What area did NVIDIA initially focus on?")
    btn = gr.Button("Ask")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Base bge-small")
            ab, sb = gr.Markdown(), gr.Markdown()
        with gr.Column():
            gr.Markdown("### Fine-tuned")
            af, sf = gr.Markdown(), gr.Markdown()
    btn.click(compare, inputs=q, outputs=[ab, sb, af, sf])

demo.launch(share=True)
""")

md("""
## 11. (Optional) Save the metrics and push the model to the Hugging Face Hub
Skip this if you only want to test. To push, create a free account at huggingface.co → Settings → Access Tokens → **New token (Write)**, then uncomment the second cell.
""")
code("""
with open("metrics.json", "w") as f:
    json.dump({"base_model": BASE, "dataset": "virattt/financial-qa-10K",
               "train_pairs": len(train_df), "test_queries": len(test_df),
               "corpus_size": len(corpus), "before": before, "after": after}, f, indent=2)
from google.colab import files
files.download("metrics.json")
""")
code("""
# from huggingface_hub import notebook_login
# notebook_login()
# HF_USER = "your-hf-username"
# model.push_to_hub(f"{HF_USER}/bge-small-financial-rag")
""")

md("""
## Interview questions this notebook prepares you for
1. Why fine-tune the embedding model instead of the LLM? *(cheaper, faster, fixes retrieval, which is the most common RAG failure; works with any LLM)*
2. What does MultipleNegativesRankingLoss do, and why does batch size matter?
3. What is a false negative in contrastive training, and how did you avoid it?
4. MRR vs Hit@k vs NDCG: when would you use each?
5. How did you prevent data leakage between train and test?
6. What does the "G" add, and how do you stop the LLM from hallucinating? *(answer only from sources, cite, "not found" fallback)*
7. How would you get training pairs when you **don't** have labelled questions? *(generate synthetic questions per chunk with an LLM)*
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = pathlib.Path(__file__).with_name("01_finetune_embeddings_blank.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
