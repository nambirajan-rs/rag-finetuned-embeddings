"""Full RAG with Gemini: base vs fine-tuned retrieval on the example questions from run_pipeline.py.

Needs GEMINI_API_KEY in the environment (never hard-code it). Optional GEMINI_MODEL.
Writes results/gemini_answers.json.
"""
import json, os, time, pathlib
import numpy as np, pandas as pd
from datasets import load_dataset
from google import genai
from sentence_transformers import SentenceTransformer

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "run_results.json").read_text(encoding="utf-8"))
from google.genai import types
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACKS = [GEMINI_MODEL, "gemini-3.1-flash-lite"]
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=60000))
used = set()

df = load_dataset("virattt/financial-qa-10K", split="train").to_pandas().dropna(subset=["context"])
passages = df.drop_duplicates("context")[["context", "ticker", "filing"]].reset_index(drop=True)
P = passages.context.tolist()

models = {"base": SentenceTransformer(R["base_model"]),
          "fine_tuned": SentenceTransformer(str(ROOT / "bge-small-financial-rag"))}
for m in models.values(): m.max_seq_length = R.get("max_seq_len", 256)
CACHE = ROOT / "results" / ".cache"; CACHE.mkdir(exist_ok=True)
idx = {}
for k, m in models.items():
    f = CACHE / f"idx_{k}.npy"
    idx[k] = np.load(f) if f.exists() else m.encode(P, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    np.save(f, idx[k])

PROMPT = ("Answer the question using ONLY the sources below. Cite sources inline like [1]. "
          "If the answer is not in the sources, reply exactly: Not found in the provided filings.\n\n"
          "Sources:\n{sources}\n\nQuestion: {q}\nAnswer:")

def rag(name, q, k=5):
    qv = models[name].encode([q], normalize_embeddings=True, convert_to_numpy=True)[0]
    s = idx[name] @ qv; top = np.argsort(-s)[:k]
    hits = [{"rank": r + 1, "ticker": passages.ticker[i], "filing": passages.filing[i],
             "score": round(float(s[i]), 3), "text": P[i]} for r, i in enumerate(top)]
    prompt = PROMPT.format(sources="\n\n".join(f"[{h['rank']}] ({h['ticker']} {h['filing']}) {h['text']}" for h in hits), q=q)
    err = ""
    for attempt in range(2):
        for m in FALLBACKS:
            try:
                txt = client.models.generate_content(model=m, contents=prompt).text.strip()
                used.add(m); return txt, hits, prompt
            except Exception as e:
                err = f"{m}: {str(e)[:150]}"; print("  retry:", err, flush=True)
        time.sleep(20)
    return f"[Gemini error] {err}", hits, prompt

out = {"model": GEMINI_MODEL, "items": []}
qs = [(e["question"], e["answer"]) for e in R["examples"][:4]] + [(R["demo_query"], None)]
for q, gold in qs:
    item = {"question": q, "true_answer": gold}
    for name in models:
        ans, hits, prompt = rag(name, q)
        item[name] = {"answer": ans, "sources": hits[:3]}
        time.sleep(4)                               # free-tier rate limit
    out["items"].append(item)
    print("Q:", q, "\n  base:", item["base"]["answer"][:150], "\n  ft:  ", item["fine_tuned"]["answer"][:150], flush=True)
out["example_prompt"] = prompt
out["model"] = ", ".join(sorted(used)) or GEMINI_MODEL
(ROOT / "results" / "gemini_answers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("saved")
