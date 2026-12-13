# RAG local para scoping review con LangChain + Llama

Pipeline de **Retrieval-Augmented Generation (RAG)** que permite hacer preguntas en lenguaje natural sobre los artículos de una scoping review y obtener respuestas **con citas a la fuente (archivo y página)**.

Todo corre **en local** con [Ollama](https://ollama.com) y el modelo **Llama 3.2**: no se envían los artículos a servicios externos ni se paga por uso de API.

Caso de uso: apoyo a la revisión de alcance *"Modelado y simulación de grupos de trabajo para la evaluación de software colaborativo"* (Doctorado en Ciencias de la Computación, Universidad Veracruzana).

## Arquitectura del pipeline

```mermaid
flowchart LR
    subgraph Ingesta["1. Ingesta  (src/ingest.py)"]
        A[PDF de artículos] --> B[PyPDFLoader<br/>texto por página]
        B --> C[RecursiveCharacterTextSplitter<br/>fragmentos de 1000 car.]
        C --> D[Embeddings<br/>nomic-embed-text]
        D --> E[(Chroma<br/>base vectorial)]
    end
    subgraph Consulta["2. Recuperación y generación  (src/rag.py)"]
        Q[Pregunta] --> R[Retriever MMR<br/>top-k diversos]
        E --> R
        R --> P[Prompt con contexto<br/>y reglas de citación]
        P --> L[Llama 3.2<br/>vía Ollama]
        L --> O[Respuesta + fuentes]
    end
```

| Etapa | Componente | Detalle |
|---|---|---|
| Carga | `PyPDFLoader` | Conserva archivo y página como metadatos para poder citar. |
| Fragmentación | `RecursiveCharacterTextSplitter` | 1000 caracteres con 150 de traslape. |
| Embeddings | `OllamaEmbeddings` (`nomic-embed-text`) | Vectorización local. |
| Almacenamiento | `Chroma` | Índice persistente en `chroma_db/`. |
| Recuperación | Retriever **MMR** | Fragmentos relevantes y no redundantes (`k=5`, `fetch_k=20`). |
| Generación | `ChatOllama` (`llama3.2`) | Prompt que obliga a citar y a reconocer cuando no hay evidencia. |
| Orquestación | LangChain **LCEL** | `RunnableParallel` → prompt → LLM → parser. |

## Requisitos

- Python 3.10 o superior
- [Ollama](https://ollama.com/download) instalado y en ejecución
- ~4 GB de espacio para los modelos

## Instalación

```bash
# 1. Modelos locales
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Entorno de Python
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Uso

1. Copia los artículos en PDF a `data/papers/`.
2. Construye el índice:

   ```bash
   python -m src.ingest
   ```

3. Haz preguntas:

   ```bash
   python -m src.ask "¿Qué enfoques se usan para simular grupos de trabajo?"
   # modo interactivo
   python -m src.ask
   # guardar respuestas en outputs/respuestas.md
   python -m src.ask --save
   ```

Ejemplo de salida:

```text
Respuesta:
Los trabajos revisados usan principalmente simulación basada en agentes ... [Autor2021.pdf, p. 4]

Fuentes recuperadas:
  - Autor2021.pdf (p. 4)
  - Autor2019.pdf (p. 7)
```

Si agregas o cambias artículos, vuelve a indexar con `python -m src.ingest --reset`.

## Configuración

Copia `.env.example` como `.env` para cambiar el modelo (por ejemplo `llama3.1:8b`), el tamaño de fragmento o el número de fragmentos recuperados.

## Estructura

```text
rag-scoping-review/
├── data/papers/        # PDF de entrada (no se suben al repositorio)
├── src/
│   ├── config.py       # parámetros del pipeline
│   ├── ingest.py       # carga, fragmentación, embeddings e indexado
│   ├── rag.py          # cadena RAG con LangChain LCEL
│   └── ask.py          # interfaz de línea de comandos
├── requirements.txt
└── .env.example
```

> Los PDF y el índice están en `.gitignore` porque los artículos pueden estar protegidos por derechos de autor.

## Autora

**Nancy Blanco Hernández** · Doctorante en Ciencias de la Computación, Universidad Veracruzana
Línea de investigación: agentes con IA, CSCW y dinámicas de grupo.

## Licencia

MIT
