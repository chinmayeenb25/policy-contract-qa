# Policy & Contract Q&A — 2-hour skill-lab build

A small citation-grounded RAG app. Upload PDFs, extract page text, split into ~500-word chunks with 80-word overlap, create local sentence-transformer embeddings, retrieve relevant chunks, and ask a local Ollama model to answer only from retrieved context. The UI shows expandable source passages and page numbers.

## 1. Setup (Windows PowerShell)

Open PowerShell in this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first run downloads `all-MiniLM-L6-v2` from Hugging Face and can take a few minutes.

## 2. Start local answer generation (Ollama)

Install Ollama from https://ollama.com/download, then in a separate terminal:

```powershell
ollama pull llama3.2:3b
ollama serve
```

If Ollama is already running as a background app, only run the `pull` command. The model runs locally. You can change the model in `.env` (copy `.env.example` to `.env`).

## 3. Run the app

```powershell
streamlit run app.py
```

Upload one or more text-based PDFs in the sidebar and click **Ingest / rebuild index**. Ask questions in the chat box. Click **View source passages** to inspect retrieved evidence.

> The three files in `docs/` are starter demonstration documents. The employee handbook and privacy notice are explicitly synthetic examples; `MIT_LICENSE.txt` is the standard MIT license text. For the assignment demo, also download/choose two or three genuine public PDF documents and upload them in the app. Do not present the synthetic examples as real company policies.

## 4. Evaluation (15 questions; includes 5 unanswerable)

After indexing your chosen documents, edit `evaluation_questions.json` so the 10 answerable questions match facts in those documents and the 5 unanswerable questions ask about facts that are absent. Then run:

```powershell
python evaluate.py
```

It prints the decision accuracy and number of unanswerable questions that were incorrectly answered, and writes `evaluation_report.csv`. Inspect the report manually: the headline metric is not a substitute for checking every answer and citation.

## Architecture

1. **Parse:** PyMuPDF extracts text page-by-page, preserving page number metadata.
2. **Chunk:** whitespace-token approximation of 500 words per chunk, 80-word overlap. (The assignment says tokens; this implementation uses words as a fast approximation. State this honestly in the demo.)
3. **Embed:** `sentence-transformers/all-MiniLM-L6-v2`, normalized local vectors.
4. **Index/retrieve:** cosine similarity via normalized-vector dot product; top 4 passages.
5. **Generate:** Ollama chat with temperature 0 and a strict context-only prompt; low relevance is rejected before generation.
6. **Cite:** the UI displays each retrieved passage with filename and page number.

## Demo script (60–90 seconds)

1. Upload a policy PDF and click Ingest.
2. Ask a question whose answer is explicitly stated.
3. Expand source passages and point to the exact page and quoted evidence.
4. Ask an out-of-scope question (e.g. CEO salary if absent). Show `Not found in document.`
5. Run `python evaluate.py` and show the 15-question report.

## Limitations / honest notes

- Scanned/image-only PDFs need OCR before upload; this app currently extracts embedded text.
- The chunker uses 500 words rather than a tokenizer's exact 500 tokens.
- Similarity thresholds are approximate and should be tuned against your documents.
- The model may still produce unsupported text; manually verify answers against citations. For legal/HR use, require human review.
