"""Avalia as RESPOSTAS GERADAS pelos LLMs no livro de exemplo.

Para cada pergunta de eval/questions.json (em inglês e português), o RAG busca
os trechos (configuração padrão: multilingual-e5 + re-ranking) e cada LLM
escreve a resposta. Uma resposta é avaliada automaticamente por:

  correta   -> contém alguma das palavras-chave esperadas (ex.: "vitamina C" para
               escorbuto). Checagem simples: não mede se o resto do texto está certo.
  recusa    -> disse que o contexto não tem a informação
  idioma ok -> respondeu no idioma da pergunta (contagem de palavras comuns)

Os resultados ficam em eval/results/<modelo>.json; rodar de novo continua de onde
parou. Na CPU, cada resposta leva de 30 s a 2 min, então a avaliação completa
de um modelo (44 respostas) leva cerca de 30 a 80 minutos.

Uso (rode `python main.py build` antes):
    python -m eval.run_generation_eval                         # todos os LLMs
    python -m eval.run_generation_eval --llms google/gemma-2b-it --langs pt
    python -m eval.run_generation_eval --report                # só mostra a tabela
"""
import argparse
import json
import os
import re
import time
import unicodedata

from rag import config
from rag.generation import prompt_formatter
from rag.pipeline import RAG

from .run_eval import BOOK_INDEX, QUESTIONS_PATH

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
MAX_NEW_TOKENS = 300

REFUSAL = re.compile(
    r"does not (provide|specify|contain|mention)|cannot answer|can't answer|no information"
    r"|nao (fornece|especifica|contem|menciona)|nao (e possivel|posso) responder|nao ha informac",
    re.IGNORECASE)
PT_WORDS = {"de", "que", "e", "o", "a", "os", "as", "um", "uma", "para", "com", "nao", "do",
            "da", "em", "por", "se", "mais", "sao", "pode", "como", "no", "na"}
EN_WORDS = {"the", "is", "of", "and", "to", "in", "that", "it", "for", "with", "as", "are",
            "by", "this", "be", "can", "which", "or", "an", "on"}


def normalize(text: str) -> str:
    """minúsculas e sem acentos, para comparar 'Sódio' com 'sodio'."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def judge(answer: str, keywords: list[str], lang: str) -> dict:
    text = f" {normalize(answer)} "  # espaços nas pontas: palavras-chave como " sal "
    words = re.findall(r"[a-z]+", text)
    pt = sum(w in PT_WORDS for w in words)
    en = sum(w in EN_WORDS for w in words)
    return {"correct": any(normalize(k) in text for k in keywords),
            "refused": bool(REFUSAL.search(text)),
            "language_ok": pt > en if lang == "pt" else en >= pt}


def results_path(llm: str) -> str:
    return os.path.join(RESULTS_DIR, llm.replace("/", "__") + ".json")


def load_results(llm: str) -> dict:
    if os.path.exists(results_path(llm)):
        with open(results_path(llm), encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_results(llm: str, results: dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(results_path(llm), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


def run(llms: list[str], langs: list[str], questions: list[dict]):
    rag = RAG()
    rag.load(BOOK_INDEX)
    contexts = {}  # a busca é a mesma para todos os LLMs: calcula uma vez
    for llm in llms:
        rag.llm = llm
        results = load_results(llm)
        for lang in langs:
            for q in questions:
                key = f"{lang}:{q[lang]}"
                if key in results:
                    continue  # já avaliada numa execução anterior
                if key not in contexts:
                    contexts[key] = rag.search(q[lang])
                start = time.time()
                answer = rag.generator.generate(prompt_formatter(q[lang], contexts[key]),
                                                MAX_NEW_TOKENS)
                results[key] = {"lang": lang, "question": q[lang], "answer": answer,
                                "seconds": round(time.time() - start, 1),
                                **judge(answer, q["keywords"], lang)}
                save_results(llm, results)  # salva a cada resposta: dá para interromper
                r = results[key]
                print(f"[{llm.split('/')[-1]}] {'OK ' if r['correct'] else 'ERR'} "
                      f"{'(recusa) ' if r['refused'] else ''}{q[lang]} ({r['seconds']} s)", flush=True)


def report(llms: list[str], langs: list[str], questions: list[dict]):
    print("| LLM | Idioma | Corretas | Corretas no idioma certo | Recusas | Idioma certo | s/resposta |")
    print("|---|---|---|---|---|---|---|")
    for llm in llms:
        results = load_results(llm)
        for lang in langs:
            # julga de novo a partir das respostas salvas: mudar as palavras-chave
            # não exige gerar tudo outra vez
            rows = [{**results[f"{lang}:{q[lang]}"],
                     **judge(results[f"{lang}:{q[lang]}"]["answer"], q["keywords"], lang)}
                    for q in questions if f"{lang}:{q[lang]}" in results]
            if not rows:
                continue
            n = len(rows)
            pct = lambda field: f"{sum(r[field] for r in rows) / n:.0%}"
            useful = sum(r["correct"] and r["language_ok"] for r in rows) / n
            seconds = sum(r["seconds"] for r in rows) / n
            print(f"| {llm} | {lang} | {pct('correct')} | {useful:.0%} | {pct('refused')} | {pct('language_ok')} "
                  f"| {seconds:.0f} |" + ("" if n == len(questions) else f" ({n}/{len(questions)})"))


def main():
    parser = argparse.ArgumentParser(description="Avaliação das respostas geradas")
    parser.add_argument("--llms", nargs="+", default=list(config.LLM_MODELS))
    parser.add_argument("--langs", nargs="+", default=["en", "pt"], choices=["en", "pt"])
    parser.add_argument("--report", action="store_true", help="só mostra a tabela")
    args = parser.parse_args()

    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)
    if not args.report:
        if not os.path.exists(BOOK_INDEX):
            raise SystemExit("Livro não indexado. Rode antes: python main.py build")
        run(args.llms, args.langs, questions)
    print()
    report(args.llms, args.langs, questions)


if __name__ == "__main__":
    main()
