# RAG over 10-K filings with a fine-tuned embedding model

Most RAG answers go wrong at the **retrieval** step: the LLM never sees the right passage. This project
fine-tunes a small embedding model (`BAAI/bge-small-en-v1.5`, 33M params) on financial-filing questions,
measures the retrieval gain on a leakage-free test set, and plugs the model into a RAG pipeline that
answers with **Gemini** using only the retrieved passages, with citations.

Everything is free: Hugging Face dataset, Google Colab GPU (or a laptop CPU), Gemini free tier, Gradio demo.

## Results (678 unseen test questions, searched against all 6,900 passages)

| Metric | Base | Fine-tuned, Colab T4 (3 epochs) | Fine-tuned, laptop CPU (1 epoch) |
|---|---:|---:|---:|
| Hit@1 | 62.1% | **75.1%** (+13.0 pts) | 71.7% |
| Hit@3 | 76.6% | **86.4%** | 84.8% |
| Hit@5 | 81.7% | **89.8%** | 88.9% |
| Hit@10 | 86.4% | **93.1%** | 92.3% |
| MRR@10 | 0.705 | **0.815** | 0.792 |
| NDCG@10 | 0.744 | **0.843** | 0.824 |

- **Colab:** 294 steps, 83 seconds of training on a free T4 GPU. The outputs are saved in `notebooks/01_finetune_embeddings.ipynb`.
- **Laptop:** 98 steps, about 45 min on a 4-thread CPU with 16 GB RAM (`scripts/run_pipeline.py`).
- **End-to-end RAG (Colab):** on 300 test questions, the right passage reached Gemini's top-5 context 81.3% of the time with the base model and 90.7% with the fine-tuned model. On the questions where only the fine-tuned model found the passage, the base pipeline answered *"Not found in the provided filings"* while the fine-tuned pipeline gave the correct answer.

## How it works

1. **Data:** [`virattt/financial-qa-10K`](https://huggingface.co/datasets/virattt/financial-qa-10K), 7,000 question / answer / passage rows from US 10-K filings, de-duplicated.
2. **Leakage-free split:** split by *unique passage* (90/10), so no test passage is seen in training (checked with an `assert`).
3. **Evaluation:** `InformationRetrievalEvaluator`. Each test question searches the full corpus; reports Hit@k, MRR@10, NDCG@10.
4. **Fine-tuning:** `CachedMultipleNegativesRankingLoss` (in-batch negatives with GradCache, batch 64 in chunks of 16) and the `NO_DUPLICATES` batch sampler to avoid false negatives.
5. **RAG:** cosine search over normalized embeddings → top-5 passages → Gemini prompt with "answer only from sources, cite [n], otherwise say *Not found*".
6. **Demo:** Gradio app (in the notebook) that shows base vs fine-tuned answers side by side.

## Run it

**Colab (recommended):** upload `notebooks/01_finetune_embeddings.ipynb`, set Runtime → T4 GPU, add a
`GEMINI_API_KEY` secret (key icon in the left bar), run all cells. The last cell prints a public Gradio link.

**Local (CPU):**
```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt scikit-learn
.venv/Scripts/python scripts/run_pipeline.py --epochs 1      # train + evaluate -> results/run_results.json
set GEMINI_API_KEY=...                                         # never commit the key
.venv/Scripts/python scripts/rag_gemini.py                     # RAG answers -> results/gemini_answers.json
.venv/Scripts/python scripts/build_guide.py                    # visual guide -> docs/guide.html
```
On Windows without the Visual C++ runtime, `pip install msvc-runtime` provides the DLLs PyTorch needs (no admin rights required).

**API (optional):** `app/` contains a FastAPI service (`/ask`, `/search`, `/health`) and a Dockerfile for Hugging Face Spaces.

## Lessons learned
- A first CPU run crashed with out-of-memory at step 37/98. Switching to the cached (GradCache) loss kept the batch of 64 in-batch negatives while cutting memory use.
- Fine-tuning made the *wrong* passages score much lower (the gap between the correct and best wrong passage grew from 0.021 to 0.082). That gap is what improves ranking.
- Gemini free tier: `gemini-3.8-flash` hit `429 RESOURCE_EXHAUSTED` (retries burned the quota) and `gemini-2.5-flash` is retired (`404`). Switched to `gemini-3.5-flash-lite` with a fallback model, fewer retries and pauses between calls.
- Not every question improved: 199 moved up, 414 stayed the same, 65 moved down.

## Project layout
```
notebooks/01_finetune_embeddings.ipynb   end-to-end Colab notebook (train → evaluate → RAG → Gradio)
scripts/run_pipeline.py                  same pipeline for a local CPU, saves detailed results
scripts/rag_gemini.py                    base vs fine-tuned RAG answers with Gemini
scripts/build_guide.py                   builds the visual guide (docs/guide.html)
app/                                     FastAPI + Dockerfile (optional deployment)
results/                                 metrics and run logs
```
