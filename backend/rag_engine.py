# rag_engine.py
import os
import json
import faiss
import numpy as np
import logging
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import joblib
import re

# Text processing
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# ---------------------------
# Environment & logging
# ---------------------------
from dotenv import load_dotenv
load_dotenv()
logger = logging.getLogger("rag")
logger.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO)

USE_GEMINI_EMB = os.getenv("USE_GEMINI_EMB", "true").lower() in ("1", "true", "yes")
GEMINI_MODEL_EMBED = os.getenv("GEMINI_EMBED_MODEL", "models/embedding-001")
GEMINI_GEN_MODEL = os.getenv("GEMINI_GEN_MODEL", "gemini-2.5-pro")
FAISS_INDEX_PATH = Path("data/faiss.index")
EMB_METAS_PATH = Path("data/emb_meta.json")
TFIDF_PATH = Path("data/tfidf.joblib")

# ---------------------------
# Gemini setup
# ---------------------------
try:
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
except Exception as e:
    genai = None
    logger.warning(f"Gemini not available: {e}")


# ---------------------------
# Helper: Clean Gemini markdown & emojis
# ---------------------------
def clean_response(text: str) -> str:
    """Remove markdown symbols and emojis for clean, plain responses."""
    if not text:
        return ""
    text = re.sub(r"[*_#`]+", "", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = text.replace("🏦", "Bank:")
    text = text.replace("🏘️", "Housing:")
    text = text.replace("⚖️", "Legal:")
    text = text.replace("📐", "Conversion:")
    text = text.replace("🏆", "Best Option:")
    return text.strip()


# ---------------------------
# Helper: Chunking function
# ---------------------------
def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50):
    """Split a long text into chunks with overlap."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks


# ---------------------------
# RAG Engine
# ---------------------------
class RAGEngine:
    def __init__(self, kb_path="data/knowledge_base.txt"):
        self.kb_path = Path(kb_path)
        self.texts = []
        self.faiss_index = None
        self.emb_dim = None
        self.use_faiss = False
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.nn = None
        self._load_texts()
        self._try_load_faiss()
        if not self.use_faiss:
            self._try_load_tfidf()

    # ---------------------------
    # Load KB and chunk
    # ---------------------------
    def _load_texts(self):
        if not self.kb_path.exists():
            logger.warning(f"KB file {self.kb_path} not found.")
            self.texts = []
            return

        with open(self.kb_path, "r", encoding="utf-8") as f:
            content = f.read()

        sections, current_section = [], []
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.endswith(":") and len(line) < 50:
                if current_section:
                    sections.append(" ".join(current_section))
                    current_section = []
            current_section.append(line)
        if current_section:
            sections.append(" ".join(current_section))

        # Apply chunking
        self.texts = [chunk for sec in sections for chunk in chunk_text(sec, 300, 50)]
        logger.info(f"Loaded {len(self.texts)} KB chunks from {self.kb_path}")

    # ---------------------------
    # FAISS helpers
    # ---------------------------
    def _try_load_faiss(self):
        if FAISS_INDEX_PATH.exists() and EMB_METAS_PATH.exists():
            try:
                self.faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
                with open(EMB_METAS_PATH, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.emb_dim = int(meta.get("dim"))
                self.use_faiss = True
                logger.info("FAISS index loaded successfully.")
            except Exception as e:
                logger.warning("Failed to load FAISS index: %s", e)
                self.faiss_index, self.use_faiss = None, False
        else:
            self.use_faiss = False

    def save_faiss(self, embeddings: np.ndarray):
        os.makedirs("data", exist_ok=True)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        faiss.write_index(index, str(FAISS_INDEX_PATH))
        with open(EMB_METAS_PATH, "w", encoding="utf-8") as f:
            json.dump({"dim": dim, "count": embeddings.shape[0]}, f)
        self._try_load_faiss()
        logger.info("Saved FAISS index successfully.")

    # ---------------------------
    # TF-IDF fallback
    # ---------------------------
    def _try_load_tfidf(self):
        if TFIDF_PATH.exists():
            try:
                data = joblib.load(str(TFIDF_PATH))
                self.tfidf_vectorizer, self.tfidf_matrix = data["vectorizer"], data["matrix"]
                self.nn = NearestNeighbors(n_neighbors=3, metric="cosine").fit(self.tfidf_matrix)
                logger.info("Loaded TF-IDF fallback.")
                return
            except Exception as e:
                logger.warning("Failed to load TF-IDF: %s", e)

        if not self.texts:
            return

        try:
            logger.info("Building TF-IDF fallback index...")
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=5000, ngram_range=(1, 2), stop_words="english"
            )
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.texts)
            self.nn = NearestNeighbors(n_neighbors=3, metric="cosine").fit(self.tfidf_matrix)
            joblib.dump({"vectorizer": self.tfidf_vectorizer, "matrix": self.tfidf_matrix}, str(TFIDF_PATH))
            logger.info("Saved TF-IDF fallback.")
        except Exception as e:
            logger.error("TF-IDF build failed: %s", e)

    # ---------------------------
    # Gemini embedding
    # ---------------------------
    def _embed_text_gemini(self, text: str):
        if not genai:
            raise RuntimeError("Gemini client not configured")
        resp = genai.embed_content(model=GEMINI_MODEL_EMBED, content=text)
        return np.array(resp["embedding"], dtype="float32")

    def build_index_with_gemini(self):
        if not self.texts:
            raise RuntimeError("No KB texts to embed.")
        if not genai:
            raise RuntimeError("Gemini not available.")
        vectors = [self._embed_text_gemini(t) for t in self.texts]
        self.save_faiss(np.vstack(vectors).astype("float32"))
        logger.info("Built FAISS index using Gemini embeddings.")
        return True

    # ---------------------------
    # Retrieval
    # ---------------------------
    def retrieve(self, query: str, top_k: int = 3):
        if not self.texts:
            return []

        # Try FAISS first
        if self.use_faiss and genai:
            try:
                q_emb = self._embed_text_gemini(query).reshape(1, -1)
                D, I = self.faiss_index.search(q_emb, top_k)
                return [(self.texts[idx], float(1 / (1 + dist)))
                        for dist, idx in zip(D[0], I[0]) if idx < len(self.texts)]
            except Exception as e:
                logger.warning("FAISS search failed: %s", e)

        # TF-IDF fallback
        if self.nn and self.tfidf_vectorizer:
            try:
                q_vec = self.tfidf_vectorizer.transform([query])
                D, I = self.nn.kneighbors(q_vec, n_neighbors=min(top_k, len(self.texts)))
                return [(self.texts[idx], float(1 - dist)) for dist, idx in zip(D[0], I[0])]
            except Exception as e:
                logger.warning("TF-IDF search failed: %s", e)

        # Keyword fallback
        q_lower = query.lower()
        terms = ['loan', 'price', 'legal', 'zone', 'bank', 'interest']
        scored = []
        for i, txt in enumerate(self.texts):
            t_lower = txt.lower()
            score = sum(2 for term in terms if term in q_lower and term in t_lower)
            score += len(set(q_lower.split()) & set(t_lower.split()))
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(self.texts[i], float(s)) for i, s in scored[:top_k]]

    # ---------------------------
    # Generate answer
    # ---------------------------
    def generate_answer(self, query: str, top_k: int = 3):
        retrieved = self.retrieve(query, top_k)
        if not retrieved:
            return "Sorry, I don't have information about that topic."

        context = "\n".join([f"- {t[0]}" for t in retrieved])
        if genai:
            try:
                model = genai.GenerativeModel(GEMINI_GEN_MODEL)
                prompt = f"""
You are a helpful assistant for LandSale Co., a real estate company in Sri Lanka.
Use ONLY the knowledge base below to answer the question.
Be friendly, clear, and remove formatting symbols like * or emojis.

Knowledge Base:
{context}

User Question: {query}

Answer naturally, in clear sentences.
"""
                resp = model.generate_content(prompt)
                return clean_response(resp.text)
            except Exception as e:
                logger.warning("Gemini generate failed: %s - fallback", e)

        # Fallback formatting
        combined = "\n".join([t[0] for t in retrieved])
        return clean_response(combined)
