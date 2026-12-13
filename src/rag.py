"""Etapa 2 del pipeline: recuperación y generación (RAG).

Construye una cadena LangChain (LCEL):

    pregunta -> retriever (Chroma, MMR) -> contexto con citas -> prompt -> Llama (Ollama) -> respuesta

La respuesta se acompaña de las fuentes recuperadas (archivo y página).
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings

from src import config

SYSTEM_PROMPT = """Eres un asistente de investigación que apoya una scoping review sobre \
modelado y simulación de grupos de trabajo para la evaluación de software colaborativo.

Responde SOLO con base en los fragmentos del contexto. Reglas:
- Cita cada afirmación con la fuente entre corchetes, por ejemplo [Autor2021.pdf, p. 4].
- Si el contexto no alcanza para responder, dilo claramente; no inventes datos.
- Responde en el mismo idioma de la pregunta, de forma breve y precisa.

Contexto:
{context}"""

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
)


def format_docs(docs: list[Document]) -> str:
    blocks = []
    for doc in docs:
        src = doc.metadata.get("source", "desconocido")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[{src}, p. {page}]\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(blocks)


def get_vectorstore() -> Chroma:
    if not config.CHROMA_DIR.exists():
        raise SystemExit("No existe el índice. Ejecuta primero: python -m src.ingest")
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
    )


def build_chain():
    """Devuelve un Runnable que recibe la pregunta (str) y regresa {answer, sources}."""
    retriever = get_vectorstore().as_retriever(
        search_type="mmr",  # Maximal Marginal Relevance: fragmentos relevantes y diversos
        search_kwargs={"k": config.TOP_K, "fetch_k": config.FETCH_K},
    )
    llm = ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.TEMPERATURE,
    )

    generate = (
        RunnablePassthrough.assign(context=RunnableLambda(lambda x: format_docs(x["docs"])))
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return RunnableParallel(docs=retriever, question=RunnablePassthrough()).assign(
        answer=generate
    ) | RunnableLambda(_package)


def _package(result: dict) -> dict:
    sources = []
    seen = set()
    for doc in result["docs"]:
        key = (doc.metadata.get("source"), doc.metadata.get("page"))
        if key not in seen:
            seen.add(key)
            sources.append({"source": key[0], "page": key[1]})
    return {"question": result["question"], "answer": result["answer"], "sources": sources}
