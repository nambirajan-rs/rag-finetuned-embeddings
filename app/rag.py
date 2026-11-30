"""RAG core: embed passages, store in ChromaDB, retrieve, answer with Gemini + citations."""
import os
import chromadb
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")   # set to your fine-tuned HF repo
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DATASET = "virattt/financial-qa-10K"
COLLECTION = "fin_10k"


class RAG:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
        self.db = chromadb.EphemeralClient()
        self.col = self.db.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
        self._build_index()
        self.llm = None
        if os.getenv("GEMINI_API_KEY"):
            from google import genai
            self.llm = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def _build_index(self):
        df = load_dataset(DATASET, split="train").to_pandas()
        df = df.dropna(subset=["context"]).drop_duplicates(subset=["context"]).reset_index(drop=True)
        texts = df["context"].tolist()
        embs = self.embedder.encode(texts, batch_size=64, normalize_embeddings=True,
                                    show_progress_bar=False)
        metas = df[["ticker", "filing"]].astype(str).to_dict("records")
        step = 4000                                    # Chroma limits batch size
        for i in range(0, len(texts), step):
            self.col.add(ids=[f"c{j}" for j in range(i, min(i + step, len(texts)))],
                         documents=texts[i:i + step], embeddings=embs[i:i + step].tolist(),
                         metadatas=metas[i:i + step])
        self.size = len(texts)

    def search(self, question: str, top_k: int = 5):
        q = self.embedder.encode([question], normalize_embeddings=True)[0].tolist()
        res = self.col.query(query_embeddings=[q], n_results=top_k)
        return [
            {"rank": r + 1, "id": i, "text": d, "ticker": m["ticker"], "filing": m["filing"],
             "score": round(1 - dist, 4)}
            for r, (i, d, m, dist) in enumerate(zip(res["ids"][0], res["documents"][0],
                                                    res["metadatas"][0], res["distances"][0]))
        ]

    def answer(self, question: str, top_k: int = 5):
        sources = self.search(question, top_k)
        if self.llm is None:
            return {"answer": None, "note": "GEMINI_API_KEY not set - retrieval only", "sources": sources}
        ctx = "\n".join(f"[{s['rank']}] ({s['ticker']} {s['filing']}) {s['text']}" for s in sources)
        prompt = (
            "You answer questions about company 10-K filings using ONLY the sources below.\n"
            "Cite sources inline like [1] or [2]. If the sources do not contain the answer, reply exactly: "
            "\"Not found in the provided filings.\"\n\n"
            f"Sources:\n{ctx}\n\nQuestion: {question}\nAnswer:"
        )
        resp = self.llm.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return {"answer": (resp.text or "").strip(), "llm": GEMINI_MODEL, "sources": sources}
