"""Configuración central del pipeline RAG.

Los valores se pueden sobrescribir con variables de entorno o con un archivo .env
(ver .env.example).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent

# Carpetas
PAPERS_DIR = Path(os.getenv("PAPERS_DIR", ROOT_DIR / "data" / "papers"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT_DIR / "chroma_db"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "scoping_review")

# Modelos locales servidos por Ollama
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))

# Fragmentación de documentos
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Recuperación
TOP_K = int(os.getenv("TOP_K", "5"))
FETCH_K = int(os.getenv("FETCH_K", "20"))
