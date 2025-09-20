from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import numpy as np
import io
import PyPDF2


app = FastAPI()

def chunk_text(text, chunk_size_words=400):
    """Yield text chunks with roughly chunk_size_words words."""
    words = text.split()
    for i in range(0, len(words), chunk_size_words):
        yield " ".join(words[i:i+chunk_size_words])

async def extract_text_from_upload(file: UploadFile):
    """Extract text from uploaded files. Handles PDFs and plain text."""
    data = await file.read()
    name = file.filename or "uploaded_file"
    if name.lower().endswith('.pdf'):
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(data))
            pages = [p.extract_text() or "" for p in reader.pages]
            return "\n".join(pages)
        except Exception:
            # fallback to naive decode
            return data.decode('utf-8', errors='ignore')
    else:
        return data.decode('utf-8', errors='ignore')


usage_count = {"uploads": 0, "reports": 0}


@app.post('/upload')
async def upload_docs(file: UploadFile):
    try:
        text = await extract_text_from_upload(file)
        chunks = list(chunk_text(text, chunk_size_words=400))
        if len(chunks) == 0:
            return {"error": "No text extracted from file."}

        # Compute embeddings in batch for all chunks
        embeddings = embed_model.encode(chunks, convert_to_numpy=True)
        for chunk, emb in zip(chunks, embeddings):
            doc_store.append({
                'text': chunk,
                'source': file.filename,
                'embedding': emb.astype(np.float32)
            })

        usage_count['uploads'] += 1
        return {"message": f"{file.filename} uploaded and indexed ({len(chunks)} chunks)."}

    except Exception as e:
        return {"error": f"Failed to process file: {str(e)}"}


@app.post('/ask')
async def ask_question(question: str = Form(...)):
    if len(doc_store) == 0:
        return {"answer": "No documents uploaded yet!", "sources": []}

    # Query embedding
    q_emb = embed_model.encode([question], convert_to_numpy=True)[0].astype(np.float32)

    # Build embeddings matrix
    embeddings_matrix = np.stack([d['embedding'] for d in doc_store])  # shape (N, D)

    # Normalize for cosine similarity
    eps = 1e-10
    emb_norms = np.linalg.norm(embeddings_matrix, axis=1, keepdims=True)
    embeddings_norm = embeddings_matrix / (emb_norms + eps)
    q_norm = q_emb / (np.linalg.norm(q_emb) + eps)

    # cosine scores
    scores = embeddings_norm.dot(q_norm)

    # get top-k
    k = min(5, len(scores))
    topk_idx = np.argpartition(-scores, range(k))[:k]
    topk_idx = topk_idx[np.argsort(-scores[topk_idx])]

    relevant_docs = [doc_store[i] for i in topk_idx]

    # Combine relevant text and truncate to avoid summarizer OOM
    combined_text = "\n".join([d['text'] for d in relevant_docs])
    combined_text = " ".join(combined_text.split()[:800])  # ~800 words

    try:
        summary = summarizer(combined_text, max_length=150, min_length=30, do_sample=False)
        answer = summary[0]['summary_text']
    except Exception as e:
        return {"answer": f"Summarization failed: {str(e)}", "sources": [d['source'] for d in relevant_docs]}

    usage_count['reports'] += 1
    return {
        'answer': answer,
        'sources': [d['source'] for d in relevant_docs]
    }


@app.get('/usage')
async def usage():
    return usage_count
