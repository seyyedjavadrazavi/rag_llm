# -*- coding: utf-8 -*-
"""
persian_rag_agent/indexing.py

Preprocess Persian documents (PDF/DOCX/CSV), chunk + embed with BGE-M3,
and persist a hybrid (dense + sparse) index (FAISS + lexical weights).

No dependency on 'hazm' – uses a lightweight built-in Persian normalizer.

Install (examples):
  pip install -U FlagEmbedding faiss-cpu pymupdf docx2txt pandas numpy tqdm torch

Env (examples):
  RAG_DATA_DIR=.../data
  RAG_INDEX_DIR=.../index
  BGE_M3_NAME=BAAI/bge-m3
  HYBRID_ALPHA_DENSE=0.6
  CHUNK_MAX_CHARS=1200
  CHUNK_OVERLAP=200
  TOPK_DENSE=60
  TOPK_SPARSE=60
  TOPK_FINAL=12
  TOPK_CONTEXT=6
"""
from __future__ import annotations

import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"  # add this line

import transformers
transformers.utils.hub.SAFETENSORS_AVAILABLE = True

import re
import glob
import math
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

import transformers
transformers.utils.hub.SAFETENSORS_AVAILABLE = True
            
# Set Hugging Face environment variables to avoid symlink issues on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

# PDF / DOCX
import fitz  # PyMuPDF
import docx2txt

# Embedding (BGE-M3, multilingual)
from FlagEmbedding import BGEM3FlagModel

# Vector index
import faiss

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA_DIR = os.getenv(
    "RAG_DATA_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")),
)
INDEX_DIR = os.getenv(
    "RAG_INDEX_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "index")),
)
os.makedirs(INDEX_DIR, exist_ok=True)

BGE_M3_NAME = os.getenv("BGE_M3_NAME", "BAAI/bge-m3")

ALPHA_DENSE = float(os.getenv("HYBRID_ALPHA_DENSE", "0.6"))

MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "1200"))
OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

TOPK_DENSE = int(os.getenv("TOPK_DENSE", "60"))
TOPK_SPARSE = int(os.getenv("TOPK_SPARSE", "60"))
TOPK_FINAL = int(os.getenv("TOPK_FINAL", "12"))
TOPK_CONTEXT = int(os.getenv("TOPK_CONTEXT", "6"))

# Persistence files
FAISS_PATH = os.path.join(INDEX_DIR, "faiss.index")
META_PATH = os.path.join(INDEX_DIR, "meta.pkl")
LEX_PATH = os.path.join(INDEX_DIR, "lexical.pkl")
LEX_NORM_PATH = os.path.join(INDEX_DIR, "lex_norms.npy")
EMB_PATH = os.path.join(INDEX_DIR, "emb.npy")

# ---------------------------------------------------------------------
# Lightweight Persian normalizer (no external deps)
# ---------------------------------------------------------------------

# Arabic → Persian character unification
_ARABIC_TO_PERSIAN: Dict[str, str] = {
    "ي": "ی",  # Arabic Yeh -> Persian Yeh
    "ى": "ی",  # Alef Maqsura -> Persian Yeh
    "ك": "ک",  # Arabic Kaf -> Persian Kaf
    "إ": "ا",
    "أ": "ا",
    "ٱ": "ا",
    # Keep 'آ' as is (already normalized form)
    "ؤ": "و",  # best-effort
    "ۀ": "ه",  # best-effort
}

# Normalize punctuation variants
_PUNCT_MAP: Dict[str, str] = {
    """: '"', """: '"', "„": '"', "'": "'", "‚": ",",
    "«": "«", "»": "»",
    "–": "-", "—": "-", "―": "-",
    "…": "...",
    "؍": ".", "،": ",",
}

# Normalize digits to Latin (choose a single canonical form for indexing)
_DIGIT_MAP: Dict[str, str] = {
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
    "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
}

# Remove diacritics and tatweel
_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL_RE = re.compile(r"\u0640")

# Whitespace cleanup
_MANY_NL_RE = re.compile(r"\n{2,}")
_SPACES_RE = re.compile(r"[ \t\f\v]+")

def _translate_chars(text: str, mapping: Dict[str, str]) -> str:
    # Faster than chaining replace() for small maps
    return "".join(mapping.get(ch, ch) for ch in text)

def normalize_persian(text: str) -> str:
    """Normalize Persian/Arabic shaping, punctuation, digits, and whitespace."""
    if not text:
        return ""
    # Unify Arabic variants
    text = _translate_chars(text, _ARABIC_TO_PERSIAN)
    # Strip diacritics & tatweel
    text = _DIACRITICS_RE.sub("", text)
    text = _TATWEEL_RE.sub("", text)
    # Normalize punctuation & digits
    text = _translate_chars(text, _PUNCT_MAP)
    text = _translate_chars(text, _DIGIT_MAP)
    # Newlines & spaces
    text = text.replace("\r", "\n")
    text = _MANY_NL_RE.sub("\n", text)
    text = _SPACES_RE.sub(" ", text)
    # Optional: keep or drop ZWNJ (here we keep it)
    # text = text.replace("\u200c", " ")  # <- enable if you prefer replacing ZWNJ with space
    return text.strip()

def fa_normalize(text: str) -> str:
    """Compatibility wrapper used by the pipeline."""
    return normalize_persian(text)

# ---------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------

def chunk_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP) -> List[str]:
    """Greedy fixed-size char chunking with overlap (post-normalization)."""
    text = fa_normalize(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks

# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------

@dataclass
class Chunk:
    id: int
    text: str
    source: str
    location: str  # e.g., "صفحه 3", "سند", "ردیف‌ها"

# ---------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------

def load_pdf(path: str) -> List[Chunk]:
    doc = fitz.open(path)
    chunks: List[Chunk] = []
    cid = 0
    for page_idx in range(len(doc)):
        page = doc.load_page(page_idx)
        txt = page.get_text("text")
        for c in chunk_text(txt):
            chunks.append(
                Chunk(
                    id=cid,
                    text=c,
                    source=os.path.basename(path),
                    location=f"صفحه {page_idx + 1}",
                )
            )
            cid += 1
    return chunks

def load_docx(path: str) -> List[Chunk]:
    txt = docx2txt.process(path) or ""
    chunks: List[Chunk] = []
    cid = 0
    for c in chunk_text(txt):
        chunks.append(
            Chunk(id=cid, text=c, source=os.path.basename(path), location="سند")
        )
        cid += 1
    return chunks

def load_csv(path: str) -> List[Chunk]:
    """Read CSV with several fallback encodings; serialize rows to text blocks."""
    try_encodings = ["utf-8", "utf-8-sig", "cp1256"]
    df = None
    for enc in try_encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except Exception:
            continue
    if df is None:
        raise RuntimeError(f"Cannot read CSV: {path}")
    rows: List[str] = []
    for _, row in df.iterrows():
        parts = []
        for col, val in row.items():
            parts.append(f"{col}: {val}")
        rows.append(" | ".join(parts))
    big = "\n".join(rows)
    chunks: List[Chunk] = []
    cid = 0
    for c in chunk_text(big):
        chunks.append(
            Chunk(id=cid, text=c, source=os.path.basename(path), location="ردیف‌ها")
        )
        cid += 1
    return chunks

def load_all_from_dir(data_dir: str = DATA_DIR) -> List[Chunk]:
    chunks: List[Chunk] = []
    files: List[str] = []
    files += glob.glob(os.path.join(data_dir, "**", "*.pdf"), recursive=True)
    files += glob.glob(os.path.join(data_dir, "**", "*.docx"), recursive=True)
    files += glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    cid_base = 0
    for fp in tqdm(files, desc="Loading files"):
        if fp.lower().endswith(".pdf"):
            cs = load_pdf(fp)
        elif fp.lower().endswith(".docx"):
            cs = load_docx(fp)
        else:
            cs = load_csv(fp)
        # Ensure globally unique IDs
        for c in cs:
            c.id += cid_base
        cid_base += len(cs)
        chunks.extend(cs)
    return chunks

# ---------------------------------------------------------------------
# Hybrid Index (dense + sparse) with BGE-M3
# ---------------------------------------------------------------------

class HybridIndex:
    """
    Dense (FAISS cosine via inner product on L2-normalized vectors)
    + learned sparse lexical weights (BGE-M3).
    Persists FAISS, embeddings, and lexical weights to disk.
    """

    def __init__(self, model_name: str = BGE_M3_NAME, use_fp16: bool = False, device: Optional[str] = None):
        try:
            print(f"Loading BGE-M3 model: {model_name}")
            print(f"Device: {device}, FP16: {use_fp16}")
            
            # Try to force safetensors usage
            
            self.model = BGEM3FlagModel(model_name, use_fp16=use_fp16, device=device if device else None)
            self.device = device
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Trying alternative approach...")
            try:
                # Try without forcing safetensors
                self.model = BGEM3FlagModel(
                    model_name, 
                    use_fp16=use_fp16, 
                    device=device if device else None
                )
                self.device = device
                print("Model loaded successfully with fallback method!")
            except Exception as e2:
                print(f"Error loading model: {e2}")
                print("Please upgrade PyTorch to version 2.6+ or use a different model.")
                raise e2
            
        self.dim = 1024  # BGE-M3 dense size
        self.faiss = faiss.IndexFlatIP(self.dim)
        self.docs: List[Chunk] = []
        self.emb: Optional[np.ndarray] = None
        self.lexical_by_doc: List[Dict[str, float]] = []
        self.inverted: Dict[str, List[Tuple[int, float]]] = {}
        self.lex_norms: Optional[np.ndarray] = None

    # ---- encoding ----
    def _encode_dense_and_sparse(self, texts: List[str], return_sparse=True):
        out = self.model.encode(
            texts,
            batch_size=16,
            max_length=8192,
            return_dense=True,
            return_sparse=return_sparse,
            return_colbert_vecs=False,
        )
        dense = np.array(out["dense_vecs"], dtype=np.float32)
        faiss.normalize_L2(dense)  # use IP as cosine
        lex_ids = out.get("lexical_weights", None) if return_sparse else None
        lex_tok = self.model.convert_id_to_token(lex_ids) if lex_ids is not None else None
        return dense, lex_tok

    # ---- indexing ----
    def add_documents(self, chunks: List[Chunk]):
        texts = [c.text for c in chunks]
        dense, lex_tok = self._encode_dense_and_sparse(texts, return_sparse=True)

        if self.emb is None:
            self.emb = dense
        else:
            self.emb = np.vstack([self.emb, dense])

        start_id = len(self.docs)
        for i, c in enumerate(chunks):
            self.docs.append(c)
            lw = lex_tok[i] if lex_tok is not None else {}
            self.lexical_by_doc.append(lw)
            for tok, w in lw.items():
                self.inverted.setdefault(tok, []).append((start_id + i, float(w)))

        self.faiss.add(dense)
        self._recompute_lex_norms()

    def _recompute_lex_norms(self):
        norms = np.zeros(len(self.lexical_by_doc), dtype=np.float32)
        for i, lw in enumerate(self.lexical_by_doc):
            s = sum((w * w) for w in lw.values())
            norms[i] = math.sqrt(s) if s > 0 else 1e-6
        self.lex_norms = norms

    # ---- sparse scoring ----
    def _sparse_scores(self, q_lex: Dict[str, float]) -> Dict[int, float]:
        if not q_lex:
            return {}
        qnorm = math.sqrt(sum((w * w) for w in q_lex.values())) or 1e-6
        acc: Dict[int, float] = {}
        for tok, qw in q_lex.items():
            if tok not in self.inverted:
                continue
            for doc_id, dw in self.inverted[tok]:
                acc[doc_id] = acc.get(doc_id, 0.0) + qw * dw
        for doc_id in list(acc.keys()):
            acc[doc_id] = acc[doc_id] / (qnorm * (self.lex_norms[doc_id] or 1e-6))
        return acc

    # ---- search ----
    def search(
        self,
        query: str,
        k: int = TOPK_FINAL,
        topk_dense: int = TOPK_DENSE,
        topk_sparse: int = TOPK_SPARSE,
        alpha_dense: float = ALPHA_DENSE,
    ) -> List[Tuple[Chunk, float]]:
        q = fa_normalize(query)
        q_dense, q_lex_list = self._encode_dense_and_sparse([q], return_sparse=True)
        q_dense = q_dense[0]

        # Dense (cosine via IP) – retrieve candidates
        D, I = self.faiss.search(q_dense.reshape(1, -1), topk_dense)
        dense_scores = {int(idx): float(score) for idx, score in zip(I[0], D[0]) if idx >= 0}

        # Sparse via lexical weights (cosine)
        q_lex = q_lex_list[0] if q_lex_list else {}
        sparse_scores_all = self._sparse_scores(q_lex)

        # Limit sparse to topk_sparse by score (optional small optimization)
        if len(sparse_scores_all) > topk_sparse:
            sparse_ids_sorted = sorted(sparse_scores_all.items(), key=lambda x: x[1], reverse=True)[:topk_sparse]
            sparse_scores = dict(sparse_ids_sorted)
        else:
            sparse_scores = sparse_scores_all

        # Candidate union
        cand_ids = set(dense_scores.keys()) | set(sparse_scores.keys())
        if not cand_ids:
            return []

        # Min–max normalize each channel to [0,1]
        def norm(scores: Dict[int, float]) -> Dict[int, float]:
            if not scores:
                return {}
            vals = list(scores.values())
            vmin, vmax = min(vals), max(vals)
            if abs(vmax - vmin) < 1e-9:
                return {k: 0.5 for k in scores}
            return {k: (v - vmin) / (vmax - vmin) for k, v in scores.items()}

        dn = norm(dense_scores)
        sn = norm(sparse_scores)

        final: List[Tuple[int, float]] = []
        for i in cand_ids:
            score = alpha_dense * dn.get(i, 0.0) + (1.0 - alpha_dense) * sn.get(i, 0.0)
            final.append((i, score))
        final.sort(key=lambda x: x[1], reverse=True)
        final = final[:k]
        return [(self.docs[i], float(s)) for i, s in final]

    # ---- persistence ----
    def save(self):
        if self.emb is not None:
            np.save(EMB_PATH, self.emb)
        faiss.write_index(self.faiss, FAISS_PATH)
        with open(META_PATH, "wb") as f:
            pickle.dump(self.docs, f)
        with open(LEX_PATH, "wb") as f:
            pickle.dump(self.lexical_by_doc, f)
        if self.lex_norms is not None:
            np.save(LEX_NORM_PATH, self.lex_norms)

    def load(self) -> bool:
        if os.path.exists(FAISS_PATH) and os.path.exists(META_PATH):
            self.faiss = faiss.read_index(FAISS_PATH)
            with open(META_PATH, "rb") as f:
                self.docs = pickle.load(f)
            if os.path.exists(EMB_PATH):
                self.emb = np.load(EMB_PATH)
            if os.path.exists(LEX_PATH):
                with open(LEX_PATH, "rb") as f:
                    self.lexical_by_doc = pickle.load(f)
            if os.path.exists(LEX_NORM_PATH):
                self.lex_norms = np.load(LEX_NORM_PATH)
            # rebuild inverted
            self.inverted = {}
            for doc_id, lw in enumerate(self.lexical_by_doc):
                for tok, w in lw.items():
                    self.inverted.setdefault(tok, []).append((doc_id, float(w)))
            return True
        return False

# ---------------------------------------------------------------------
# Build / load helpers + runtime ingestion
# ---------------------------------------------------------------------

_INDEX_CACHE: Optional[HybridIndex] = None

def build_or_load_index(force_rebuild: bool = False) -> HybridIndex:
    """Create or load a persisted index from DATA_DIR / INDEX_DIR."""
    global _INDEX_CACHE
    if _INDEX_CACHE is not None and not force_rebuild:
        return _INDEX_CACHE

    idx = HybridIndex(BGE_M3_NAME, use_fp16=True)

    if not force_rebuild and idx.load():
        _INDEX_CACHE = idx
        return idx

    # (re)build from DATA_DIR
    if not os.path.isdir(DATA_DIR):
        raise RuntimeError(f"DATA_DIR not found: {DATA_DIR}")
    chunks = load_all_from_dir(DATA_DIR)
    if not chunks:
        print(f"[WARN] No files found under {DATA_DIR}. The retriever will be empty.")
    idx.add_documents(chunks)
    idx.save()
    _INDEX_CACHE = idx
    return idx

def ingest_files(paths: List[str]) -> dict:
    """
    Add more files to the index at runtime.
    Returns a small JSON status for tooling/UI.
    """
    idx = build_or_load_index(force_rebuild=False)
    new_chunks: List[Chunk] = []
    for p in paths:
        if p.lower().endswith(".pdf"):
            cs = load_pdf(p)
        elif p.lower().endswith(".docx"):
            cs = load_docx(p)
        elif p.lower().endswith(".csv"):
            cs = load_csv(p)
        else:
            continue
        base = len(idx.docs) + len(new_chunks)  # offset IDs to remain unique
        for c in cs:
            c.id += base
        new_chunks.extend(cs)

    if new_chunks:
        idx.add_documents(new_chunks)
        idx.save()

    return {
        "status": "success",
        "added_chunks": len(new_chunks),
        "files": [os.path.basename(p) for p in paths],
    }

# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

if __name__ == "__main__":

    ap = argparse.ArgumentParser(description="Build or load Persian RAG index (no hazm)")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild index from DATA_DIR")
    args = ap.parse_args()

    build_or_load_index(force_rebuild=args.rebuild)
    print("Index ready at:", INDEX_DIR)