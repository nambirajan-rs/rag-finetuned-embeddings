"""FastAPI service: /ask (RAG answer), /search (retrieval only), /health, / (demo page)."""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.rag import RAG, EMBED_MODEL

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["rag"] = RAG()          # loads model + builds index once at startup
    yield


app = FastAPI(title="Financial 10-K RAG (fine-tuned embeddings)", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(5, ge=1, le=10)


@app.get("/health")
def health():
    rag = state.get("rag")
    return {"status": "ok" if rag else "loading", "embed_model": EMBED_MODEL,
            "indexed_passages": getattr(rag, "size", 0), "llm_enabled": bool(rag and rag.llm)}


@app.get("/search")
def search(q: str, top_k: int = 5):
    if not q.strip():
        raise HTTPException(400, "q is empty")
    return {"question": q, "results": state["rag"].search(q, min(max(top_k, 1), 10))}


@app.post("/ask")
def ask(req: AskRequest):
    try:
        return {"question": req.question, **state["rag"].answer(req.question, req.top_k)}
    except Exception as e:                       # e.g. Gemini quota / network
        raise HTTPException(502, f"LLM call failed: {e}")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>10-K RAG</title><style>body{font-family:system-ui,Arial;max-width:760px;margin:24px auto;padding:0 16px}
input{width:100%;padding:10px;font-size:16px}button{margin-top:8px;padding:8px 16px}
.src{border-left:3px solid #1F3864;padding:4px 10px;margin:8px 0;color:#333;font-size:14px}</style></head>
<body><h2>Ask the 10-K filings</h2><p>RAG with a fine-tuned <code>bge-small</code> embedding model + Gemini. API docs: <a href="/docs">/docs</a></p>
<input id="q" placeholder="e.g. What area did NVIDIA initially focus on?"><button onclick="ask()">Ask</button>
<h3>Answer</h3><div id="a"></div><h3>Sources</h3><div id="s"></div>
<script>async function ask(){const q=document.getElementById('q').value;document.getElementById('a').textContent='...';
const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});
const j=await r.json();document.getElementById('a').textContent=j.answer||j.note||j.detail;
document.getElementById('s').innerHTML=(j.sources||[]).map(s=>`<div class="src">[${s.rank}] <b>${s.ticker} ${s.filing}</b> (score ${s.score})<br>${s.text}</div>`).join('');}</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
