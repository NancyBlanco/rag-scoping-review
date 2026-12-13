"""Etapa 1 del pipeline: ingesta.

Carga los PDF de data/papers, los divide en fragmentos, genera embeddings con
Ollama y los guarda en una base vectorial Chroma persistente.

Uso:
    python -m src.ingest            # indexa (o reindexa) todos los PDF
    python -m src.ingest --reset    # borra el índice anterior y lo crea de cero
"""

import argparse
import shutil

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


def load_pdfs():
    """Carga cada PDF página por página y conserva archivo y página como metadatos."""
    pdfs = sorted(config.PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(
            f"No hay PDF en {config.PAPERS_DIR}. Copia ahí los artículos y vuelve a intentar."
        )

    docs = []
    for pdf in pdfs:
        try:
            pages = PyPDFLoader(str(pdf)).load()
        except Exception as exc:  # PDF dañado o protegido
            print(f"  ! Se omitió {pdf.name}: {exc}")
            continue
        for page in pages:
            page.metadata["source"] = pdf.name
            page.metadata["page"] = int(page.metadata.get("page", 0)) + 1  # 1-indexado
        docs.extend(pages)
        print(f"  - {pdf.name}: {len(pages)} páginas")
    return docs


def split(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    return [c for c in chunks if c.page_content.strip()]


def build_index(chunks):
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(config.CHROMA_DIR),
    )


def main():
    parser = argparse.ArgumentParser(description="Indexa los PDF de la scoping review.")
    parser.add_argument("--reset", action="store_true", help="Borra el índice existente antes de indexar.")
    args = parser.parse_args()

    if args.reset and config.CHROMA_DIR.exists():
        shutil.rmtree(config.CHROMA_DIR)
        print(f"Índice anterior eliminado ({config.CHROMA_DIR}).")

    print(f"1/3 Cargando PDF desde {config.PAPERS_DIR} ...")
    docs = load_pdfs()

    print(f"2/3 Fragmentando {len(docs)} páginas ...")
    chunks = split(docs)
    print(f"    {len(chunks)} fragmentos (tamaño {config.CHUNK_SIZE}, traslape {config.CHUNK_OVERLAP}).")

    print(f"3/3 Generando embeddings con '{config.EMBEDDING_MODEL}' y guardando en Chroma ...")
    build_index(chunks)
    print(f"Listo. Índice guardado en {config.CHROMA_DIR}.")


if __name__ == "__main__":
    main()
