
from sentence_transformers import SentenceTransformer
import os

_model = None
_model_name = None

# Default multilingual model for HK/GBA bilingual support
DEFAULT_MODEL = "paraphrase-multilingual-mpnet-base-v2"
FALLBACK_MODEL = "all-MiniLM-L6-v2"

def get_model():
    global _model, _model_name
    if _model is None:
        # Allow override via environment variable
        model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)
        try:
            _model = SentenceTransformer(model_name)
            _model_name = model_name
        except Exception as e:
            # Fallback to smaller model if download fails
            _model = SentenceTransformer(FALLBACK_MODEL)
            _model_name = FALLBACK_MODEL
    return _model

def embed_text(text):
    if not text or not isinstance(text, str):
        text = ""
    return get_model().encode(text, normalize_embeddings=True)

def get_model_name():
    get_model()  # Ensure loaded
    return _model_name
