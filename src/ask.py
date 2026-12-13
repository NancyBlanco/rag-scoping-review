"""Interfaz de línea de comandos para consultar el pipeline RAG.

Uso:
    python -m src.ask "¿Qué técnicas se usan para simular grupos de trabajo?"
    python -m src.ask              # modo interactivo
    python -m src.ask --save       # además guarda cada respuesta en outputs/respuestas.md
"""

import argparse
from datetime import datetime

from src import config
from src.rag import build_chain

OUTPUT_FILE = config.ROOT_DIR / "outputs" / "respuestas.md"


def show(result: dict) -> None:
    print("\nRespuesta:\n" + result["answer"].strip())
    print("\nFuentes recuperadas:")
    for s in result["sources"]:
        print(f"  - {s['source']} (p. {s['page']})")
    print()


def save(result: dict) -> None:
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    fuentes = "\n".join(f"- {s['source']} (p. {s['page']})" for s in result["sources"])
    with OUTPUT_FILE.open("a", encoding="utf-8") as f:
        f.write(
            f"## {result['question']}\n_{datetime.now():%Y-%m-%d %H:%M}_ · modelo `{config.LLM_MODEL}`\n\n"
            f"{result['answer'].strip()}\n\n**Fuentes:**\n{fuentes}\n\n"
        )


def main():
    parser = argparse.ArgumentParser(description="Pregunta a tu corpus de artículos.")
    parser.add_argument("question", nargs="*", help="Pregunta (si se omite, entra en modo interactivo).")
    parser.add_argument("--save", action="store_true", help="Guarda las respuestas en outputs/respuestas.md")
    args = parser.parse_args()

    chain = build_chain()

    if args.question:
        result = chain.invoke(" ".join(args.question))
        show(result)
        if args.save:
            save(result)
        return

    print(f"RAG con {config.LLM_MODEL} sobre {config.PAPERS_DIR.name}. Escribe 'salir' para terminar.")
    while True:
        try:
            q = input("\nPregunta> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"salir", "exit", "quit"}:
            break
        if not q:
            continue
        result = chain.invoke(q)
        show(result)
        if args.save:
            save(result)


if __name__ == "__main__":
    main()
