import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from flask import Flask, jsonify, request, session
from flask_session import Session
from gensim.models import Word2Vec
import nltk
from nltk.tokenize import word_tokenize
from transformers import Pipeline, pipeline


# ---------------------------------------------
# LOGGING SETUP
# ---------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("mhbot")


# ---------------------------------------------
# GLOBAL CONFIGURATION
# ---------------------------------------------
MAX_HISTORY = 4
TOP_K = 4
KB_PATH = Path(os.getenv("KB_PATH", "data/mental_health_kb_en.json")).resolve()
CACHE_DIR = Path(os.getenv("CACHE_DIR", "cache")).resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)
EMB_PATH = CACHE_DIR / "kb_embeddings.npy"
MODEL_PATH = CACHE_DIR / "kb_word2vec.model"
META_PATH = CACHE_DIR / "kb_embeddings_meta.json"

SESSION_FOLDER = Path(os.getenv("SESSION_FOLDER", ".flask_session")).resolve()
SESSION_FOLDER.mkdir(parents=True, exist_ok=True)

nltk.download("punkt", quiet=True)


# ---------------------------------------------
# FLASK SETUP
# ---------------------------------------------
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "mh_secret_key")
app.config.update(
    SESSION_TYPE="filesystem",
    SESSION_FILE_DIR=str(SESSION_FOLDER),
    SESSION_PERMANENT=False,
)
Session(app)


# ---------------------------------------------
# KNOWLEDGE BASE UTILITIES
# ---------------------------------------------
def compute_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_kb(path: Path) -> List[Dict]:
    if not path.exists():
        log.warning("Knowledge base file not found at %s", path)
        return []

    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        log.error("Invalid JSON in %s: %s", path, exc)
        return []

    if not isinstance(data, list):
        log.error("Knowledge base JSON must be a list of entries.")
        return []

    cleaned: List[Dict] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue

        e: Dict[str, str] = {}
        e["id"] = str(entry.get("id", "")).strip()
        e["title"] = entry.get("name", "").strip() or "Untitled"
        e["description"] = entry.get("description", "").strip()
        e["key_signs"] = entry.get("key_signs", "").strip()
        e["when_to_seek_help"] = entry.get("when_to_seek_help", "").strip()
        e["severity_note"] = entry.get("severity_note", "").strip()
        e["what_it_is_not"] = entry.get("what_it_is_not", "").strip()
        e["crisis_message"] = entry.get("crisis_message", "").strip()
        e["tags"] = ", ".join(entry.get("tags", []))

        text_for_bow = " ".join(
            [
                e["title"],
                e["description"],
                e["key_signs"],
                e["when_to_seek_help"],
                e["severity_note"],
                e["what_it_is_not"],
                e["crisis_message"],
                e["tags"],
            ]
        )
        e["_bow"] = set(re.findall(r"[a-zA-Z]+", text_for_bow.lower()))
        cleaned.append(e)

    log.info("Loaded %d knowledge base entries from %s", len(cleaned), path)
    return cleaned


def build_embeddings(entries: List[Dict]) -> Tuple[Word2Vec, np.ndarray]:
    docs_tokenized = [
        word_tokenize((e["description"] + " " + e["key_signs"]).lower())
        for e in entries
    ]

    model = Word2Vec(
        sentences=docs_tokenized,
        vector_size=120,
        window=5,
        min_count=1,
        workers=min(4, os.cpu_count() or 1),
        epochs=50,
    )

    vectors: List[np.ndarray] = []
    for tokens in docs_tokenized:
        embeddings = [model.wv[word] for word in tokens if word in model.wv]
        if embeddings:
            vectors.append(np.mean(embeddings, axis=0))
        else:
            vectors.append(np.zeros(model.vector_size, dtype=np.float32))

    matrix = np.vstack(vectors) if vectors else np.zeros((0, model.vector_size))
    return model, matrix


def save_embeddings(
    model: Word2Vec, matrix: np.ndarray, meta: Dict[str, str], model_path: Path, emb_path: Path, meta_path: Path
) -> None:
    model.save(str(model_path))
    np.save(emb_path, matrix)
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle)


def load_cached_embeddings(entries: List[Dict], kb_hash: Optional[str]) -> Tuple[Optional[Word2Vec], Optional[np.ndarray]]:
    if not MODEL_PATH.exists() or not EMB_PATH.exists() or not META_PATH.exists():
        return None, None

    try:
        with META_PATH.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
    except json.JSONDecodeError:
        return None, None

    if kb_hash is None or meta.get("kb_hash") != kb_hash or meta.get("entries") != len(entries):
        return None, None

    try:
        model = Word2Vec.load(str(MODEL_PATH))
        matrix = np.load(EMB_PATH)
    except (OSError, ValueError) as exc:
        log.warning("Failed to load cached embeddings: %s", exc)
        return None, None

    if matrix.shape[0] != len(entries):
        return None, None

    return model, matrix


def prepare_embeddings(entries: List[Dict]) -> Tuple[Optional[Word2Vec], np.ndarray]:
    if not entries:
        return None, np.zeros((0, 0), dtype=np.float32)

    kb_hash = compute_file_hash(KB_PATH) if KB_PATH.exists() else None
    model, matrix = load_cached_embeddings(entries, kb_hash)
    if model is not None and matrix is not None:
        log.info("Loaded cached embeddings for knowledge base.")
        return model, matrix

    log.info("Building embeddings (this may take a moment)...")
    model, matrix = build_embeddings(entries)
    save_embeddings(
        model,
        matrix,
        {"kb_hash": kb_hash, "entries": len(entries)},
        MODEL_PATH,
        EMB_PATH,
        META_PATH,
    )
    log.info("Embedding matrix built and cached.")
    return model, matrix


# ---------------------------------------------
# GLOBAL STATE
# ---------------------------------------------
kb_entries: List[Dict] = load_kb(KB_PATH)
w2v_model, KB_EMB = prepare_embeddings(kb_entries)
_generator: Optional[Pipeline] = None


# ---------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------
def embed_query(text: str) -> np.ndarray:
    if w2v_model is None or KB_EMB.size == 0:
        return np.zeros((1, 0), dtype=np.float32)

    tokens = word_tokenize(text.lower())
    vectors = [w2v_model.wv[word] for word in tokens if word in w2v_model.wv]
    if not vectors:
        return np.zeros((1, w2v_model.vector_size), dtype=np.float32)
    return np.mean(vectors, axis=0, keepdims=True)


def retrieve_context(query: str, top_k: int = TOP_K) -> List[Dict]:
    if not kb_entries or KB_EMB.size == 0:
        return []

    q_vector = embed_query(query)
    if q_vector.size == 0:
        return kb_entries[:top_k]

    similarities = KB_EMB @ q_vector.T
    sims = similarities.flatten()

    query_words = set(re.findall(r"[a-zA-Z]+", query.lower()))
    for idx, entry in enumerate(kb_entries):
        overlap = len(query_words & entry["_bow"])
        sims[idx] += overlap * 0.15

    top_indices = sims.argsort()[-top_k:][::-1]
    return [kb_entries[i] for i in top_indices]


def assemble_context_text(entries: List[Dict]) -> str:
    blocks = []
    for entry in entries:
        block = (
            f"### Topic: {entry['title']}\n"
            f"- Description: {entry['description']}\n"
            f"- Key signs: {entry['key_signs']}\n"
            f"- When to seek help: {entry['when_to_seek_help']}\n"
            f"- What it is NOT: {entry['what_it_is_not']}\n"
            f"- Severity notes: {entry['severity_note']}\n"
            f"- Tags: {entry['tags']}\n"
        )
        blocks.append(block)
    return "\n".join(blocks)


def build_prompt(user_message: str, context_text: str, history: List[Tuple[str, str]]) -> str:
    history_formatted = "\n".join(
        f"User: {u}\nAssistant: {a}" for u, a in history[-MAX_HISTORY:]
    )

    prompt = f"""
You are a warm, factual mental health educator.
Your job is to answer using only the information provided in the reference notes below.
Do NOT diagnose. Do NOT invent new conditions. Be clear, calm, and supportive.
Offer educational explanations and 1–2 practical tips, if present in the notes.

Reference Notes:
{context_text}

Conversation so far:
{history_formatted}

User: {user_message}

Now write the Assistant reply (max 120 words), factual but friendly:
"""
    return prompt.strip()


def get_history() -> List[Tuple[str, str]]:
    return session.get("mh_hist", [])


def set_history(history: List[Tuple[str, str]]) -> None:
    session["mh_hist"] = history


def get_generator() -> Pipeline:
    global _generator
    if _generator is None:
        model_name = os.getenv("GENERATION_MODEL", "google/flan-t5-base")
        device = 0 if os.getenv("USE_GPU", "0") == "1" else -1
        log.info("Loading text generation model: %s", model_name)
        _generator = pipeline(
            "text2text-generation",
            model=model_name,
            device=device,
        )
        log.info("Model loaded.")
    return _generator


# ---------------------------------------------
# ROUTES
# ---------------------------------------------
@app.route("/mh_chat", methods=["POST"])
def mh_chat() -> Tuple[str, int]:
    data = request.get_json(force=True) or {}
    message = str(data.get("message", "")).strip()

    if not message:
        return jsonify({"response": "Try writing a message to begin."}), 200

    if not kb_entries:
        return (
            jsonify(
                {
                    "response": "The knowledge base is not available. Please add entries to data/mental_health_kb_en.json and restart the server."
                }
            ),
            503,
        )

    history = get_history()
    entries = retrieve_context(message)
    context_text = assemble_context_text(entries)

    prompt = build_prompt(message, context_text, history)
    log.debug("\n==== PROMPT ====\n%s\n================", prompt)

    generator = get_generator()
    output = generator(prompt, max_new_tokens=200)[0]["generated_text"].strip()
    log.info("Bot: %s", output)

    history.append((message, output))
    if len(history) > MAX_HISTORY:
        history = history[-MAX_HISTORY:]
    set_history(history)

    return jsonify({"response": output}), 200


@app.route("/reset_chat", methods=["POST", "GET"])
def reset_chat() -> Tuple[str, int]:
    session.pop("mh_hist", None)
    return jsonify({"ok": True}), 200


@app.route("/health", methods=["GET"])
def healthcheck() -> Tuple[str, int]:
    status = {
        "kb_entries": len(kb_entries),
        "embeddings_ready": int(KB_EMB.size != 0),
        "model_loaded": bool(_generator),
    }
    return jsonify(status), 200


# ---------------------------------------------
# MAIN ENTRY POINT
# ---------------------------------------------
if __name__ == "__main__":
    host = os.getenv("FLASK_RUN_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_RUN_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    log.info("Starting Mental Health RAG Chatbot on %s:%s", host, port)
    app.run(host=host, port=port, debug=debug)
