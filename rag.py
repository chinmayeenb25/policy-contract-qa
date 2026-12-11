import os, io, json, pickle
from pathlib import Path
import numpy as np
import fitz
import requests
from sentence_transformers import SentenceTransformer

DATA=Path("data")
DATA.mkdir(exist_ok=True)
INDEX_FILE=DATA/"index.pkl"
MODEL_NAME=os.getenv("EMBEDDING_MODEL","sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_URL=os.getenv("OLLAMA_URL","http://localhost:11434/api/chat")
OLLAMA_MODEL=os.getenv("OLLAMA_MODEL","llama3.2:3b")
_embedder=None

def embedder():
    global _embedder
    if _embedder is None:
        _embedder=SentenceTransformer(MODEL_NAME)
    return _embedder

def split_words(text, chunk_size=500, overlap=80):
    words=text.split()
    if not words: return []
    step=chunk_size-overlap
    out=[]
    for start in range(0,len(words),step):
        part=words[start:start+chunk_size]
        if part: out.append(" ".join(part))
        if start+chunk_size>=len(words): break
    return out

def ingest_uploaded_pdfs(files):
    chunks=[]
    for uploaded in files:
        raw=uploaded.getvalue()
        doc=fitz.open(stream=raw,filetype="pdf")
        for page_no,page in enumerate(doc, start=1):
            text=page.get_text("text").strip()
            for idx,part in enumerate(split_words(text)):
                chunks.append({"source":uploaded.name,"page":page_no,"chunk":idx,"text":part})
        doc.close()
    if not chunks:
        raise ValueError("No extractable text found. If this is a scanned PDF, OCR it first.")
    vectors=embedder().encode([c["text"] for c in chunks],normalize_embeddings=True,show_progress_bar=False)
    return chunks,np.asarray(vectors,dtype=np.float32)

def save_index(chunks,vectors):
    with open(INDEX_FILE,"wb") as f: pickle.dump({"chunks":chunks,"vectors":vectors},f)

def load_index():
    if not INDEX_FILE.exists(): return None
    with open(INDEX_FILE,"rb") as f: data=pickle.load(f)
    return data["chunks"],data["vectors"]

def retrieve(question,chunks,vectors,k=4):
    q=embedder().encode([question],normalize_embeddings=True)[0]
    scores=vectors @ q
    ids=np.argsort(scores)[::-1][:k]
    return [(chunks[int(i)],float(scores[int(i)])) for i in ids]

def generate_from_ollama(question, passages):
    context="\n\n".join(
        f"[SOURCE {i+1}: {p['source']}, page {p['page']}]\n{p['text']}"
        for i,p in enumerate(passages)
    )
    system=(
      "You are a careful policy-document assistant. Answer ONLY using the supplied context. "
      "Do not use outside knowledge or infer missing facts. If the context does not explicitly "
      "support the answer, respond exactly: Not found in document. "
      "When answering, cite source filename and page number, and include one short exact quotation "
      "from the context. Never invent a citation."
    )
    payload={"model":OLLAMA_MODEL,"stream":False,"messages":[
      {"role":"system","content":system},
      {"role":"user","content":f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nAnswer from context only."}
    ],"options":{"temperature":0}}
    r=requests.post(OLLAMA_URL,json=payload,timeout=120)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()

def answer_question(question,chunks,vectors):
    hits=retrieve(question,chunks,vectors,k=4)
    # Conservative relevance gate; avoids sending clearly unrelated material to the model.
    if not hits or hits[0][1] < float(os.getenv("MIN_SIMILARITY","0.28")):
        return {"answer":"Not found in document.","sources":[]}
    passages=[x[0] for x in hits]
    try:
        answer=generate_from_ollama(question,passages)
    except requests.RequestException:
        answer=("Generation service unavailable. Start Ollama and pull the configured model, "
                "then ask again. No answer was guessed.")
    return {"answer":answer,"sources":passages}
