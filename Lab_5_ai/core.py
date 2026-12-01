import json
import os
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
DOCUMENTS = BASE / "documents"
DATA = BASE / "data"  
RESULTS = BASE / "results"
COLLECTION = "lab5_documents"

LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
VECTOR_SIZE = 768
NO_ANSWER = "У наданих документах немає достатньої інформації для відповіді."

QUESTIONS = [
    "Як штучний інтелект може персоналізувати навчання?",
    "Для чого викладачі використовують ШІ під час підготовки матеріалів?",
    "Які ризики для конфіденційності виникають під час роботи з ШІ?",
    "Що таке Prompt Engineering і навіщо потрібен контекст?",
    "Чому навчальні відповіді мовної моделі потрібно перевіряти?",
]
OUTSIDE_QUESTION = "Яка висота гори Олімп на Марсі?"


def load_documents():
    paths = sorted(DOCUMENTS.glob("*.txt"))
    if not 3 <= len(paths) <= 5:
        raise ValueError("У папці documents повинно бути від 3 до 5 TXT-документів.")
    result = []
    for path in paths:
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            raise ValueError(f"Документ порожній: {path.name}")
        result.append({"source": path.name, "text": content})
    return result


def split_into_chunks(text, max_chars=850, overlap_words=15):
    if max_chars < 100 or overlap_words < 0:
        raise ValueError("Некоректні параметри chunking.")
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end, length = start, 0
        while end < len(words):
            extra = len(words[end]) + (1 if end > start else 0)
            if end > start and length + extra > max_chars:
                break
            length += extra
            end += 1
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        overlap = min(overlap_words, (end - start) // 4)
        start = max(start + 1, end - overlap)
    return chunks


def prepare_chunks():
    chunks = []
    for document in load_documents():
        parts = split_into_chunks(document["text"])
        for number, part in enumerate(parts, 1):
            chunks.append({
                "id": f"{Path(document['source']).stem}_{number:03d}",
                "source": document["source"],
                "number": number,
                "text": part,
            })
    return chunks


def gemini_client():
    key = "" #API
    if not key:
        raise ValueError(
            "Не задано GEMINI_API_KEY. Встанови ключ у PowerShell і перезапусти app.py."
        )
    from google import genai
    from google.genai import types
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=90000))


def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
    if not texts:
        return []
    from google.genai import types
    vectors = []
    with gemini_client() as client:
        for pos in range(0, len(texts), 8):
            batch = texts[pos:pos + 8]
            answer = client.models.embed_content(
                model=EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=VECTOR_SIZE,
                ),
            )
            part = [list(embedding.values) for embedding in (answer.embeddings or [])]
            if len(part) != len(batch) or any(len(vector) != VECTOR_SIZE for vector in part):
                raise RuntimeError("Gemini повернув неповні embeddings. Повтори індексацію.")
            vectors.extend(part)
    return vectors


def ask_gemini(prompt):
    from google.genai import types
    with gemini_client() as client:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Відповідай українською. Дотримуйся обмежень у запиті. "
                    "Не вигадуй фактів або джерел."
                ),
                temperature=0.1,
                max_output_tokens=900,
            ),
        )
    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini повернув порожню відповідь.")
    return text


def chroma_client():
    import chromadb
    DATA.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(DATA / "chroma"))


def get_collection():
    client = chroma_client()
    try:
        return client.get_collection(name=COLLECTION, embedding_function=None)
    except (ValueError, KeyError) as error:
        raise ValueError("Індекс ще не створений. Спочатку виконай завдання 3.") from error
    except Exception as error:
        if "not exist" in str(error).lower() or "not found" in str(error).lower():
            raise ValueError("Індекс ще не створений. Спочатку виконай завдання 3.") from error
        raise


def build_index():
    chunks = prepare_chunks()
    vectors = embed_texts([item["text"] for item in chunks], "RETRIEVAL_DOCUMENT")
    if not chunks or len(vectors) != len(chunks):
        raise RuntimeError("Не вдалося створити вектори для всіх фрагментів.")

    client = chroma_client()
    names = {getattr(item, "name", item) for item in client.list_collections()}
    if COLLECTION in names:
        client.delete_collection(name=COLLECTION)
    collection = client.create_collection(
        name=COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
    )
    for i in range(0, len(chunks), 100):
        batch = chunks[i:i + 100]
        collection.add(
            ids=[row["id"] for row in batch],
            documents=[row["text"] for row in batch],
            metadatas=[{"source": row["source"], "chunk_number": row["number"]}
                       for row in batch],
            embeddings=vectors[i:i + 100],
        )
    return {"documents": len(load_documents()), "chunks": collection.count(),
            "dimensions": len(vectors[0])}


def index_info():
    collection = get_collection()
    if not collection.count():
        return {"count": 0, "samples": []}
    data = collection.get(limit=4, include=["documents", "metadatas", "embeddings"])
    samples = []
    for i, chunk_id in enumerate(data["ids"]):
        vector = data["embeddings"][i]
        samples.append({
            "id": chunk_id,
            "source": data["metadatas"][i]["source"],
            "chunk_number": data["metadatas"][i]["chunk_number"],
            "text": data["documents"][i][:180],
            "vector": [round(float(v), 5) for v in vector[:8]],
            "dimension": len(vector),
        })
    return {"count": collection.count(), "samples": samples}


def search(question, top_k=3, min_similarity=0.55):
    if not question or not question.strip():
        raise ValueError("Введи запитання.")
    if not (1 <= top_k <= 10 and 0 <= min_similarity <= 1):
        raise ValueError("Некоректні параметри пошуку.")
    collection = get_collection()
    if not collection.count():
        raise ValueError("Колекція порожня. Спочатку виконай завдання 3.")
    vector = embed_texts([question.strip()], "RETRIEVAL_QUERY")[0]
    found = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for i, chunk_id in enumerate(found["ids"][0]):
        distance = float(found["distances"][0][i])
        similarity = 1.0 - distance 
        meta = found["metadatas"][0][i]
        hits.append({
            "id": chunk_id,
            "source": meta["source"],
            "number": meta["chunk_number"],
            "text": found["documents"][0][i],
            "similarity": round(similarity, 4),
            "accepted": similarity >= min_similarity,
        })
    return hits


def make_prompt(question, hits):
    context = "\n\n".join(
        f"[Джерело: {hit['source']}; chunk: {hit['id']}]\n{hit['text']}"
        for hit in hits
    )
    return (
        "Ти працюєш як RAG-помічник за наданими документами. "
        "Відповідай ВИКЛЮЧНО за контекстом нижче. "
        "Якщо точна відповідь не підтверджена контекстом, напиши дослівно: "
        f"'{NO_ANSWER}' "
        "Не використовуй знання поза контекстом та не вигадуй джерела. "
        "Якщо відповідь є, в кінці назви відповідний файл-джерело.\n\n"
        f"КОНТЕКСТ:\n{context}\n\nЗАПИТАННЯ:\n{question}"
    )


def rag_answer(question, top_k=3, min_similarity=0.55):
    hits = search(question, top_k=top_k, min_similarity=min_similarity)
    accepted = [hit for hit in hits if hit["accepted"]]
    answer = ask_gemini(make_prompt(question, accepted)) if accepted else NO_ANSWER
    return {"question": question, "hits": hits,
            "sources": list(dict.fromkeys(hit["source"] for hit in accepted)),
            "answer": answer, "used_chunks": len(accepted)}


def load_results():
    path = RESULTS / "experiments.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_results(results):
    RESULTS.mkdir(exist_ok=True)
    results["updated_at"] = datetime.now().isoformat(timespec="seconds")
    (RESULTS / "experiments.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(results)


def run_five_questions(top_k=3, min_similarity=0.55):
    data = load_results()
    data["five_questions"] = []
    for question in QUESTIONS:
        data["five_questions"].append(rag_answer(question, top_k, min_similarity))
        save_results(data)
    return data["five_questions"]


def run_outside(question=OUTSIDE_QUESTION, top_k=3, min_similarity=0.55):
    result = rag_answer(question, top_k, min_similarity)
    data = load_results()
    data["outside_question"] = result
    save_results(data)
    return result


def run_comparison(question, top_k=3, min_similarity=0.55):
    if not question or not question.strip():
        raise ValueError("Введи запитання для порівняння.")
    baseline = ask_gemini("Відповідай українською на запитання:\n" + question)
    rag = rag_answer(question, top_k, min_similarity)
    comparison = {"question": question, "without_rag": baseline, "with_rag": rag}
    data = load_results()
    data["comparison"] = comparison
    save_results(data)
    return comparison


def clean_md(value):
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def write_report(data):
    path = RESULTS / "RESULTS.md"
    lines = [
        "# Результати лабораторної №5 — RAG-система",
        "",
        "." + data["updated_at"],
        "", "## Завдання 7. П'ять запитань", "",
        "| № | Запит | Знайдений фрагмент | Джерело | Відповідь LLM |",
        "|---|---|---|---|---|",
    ]
    for i, result in enumerate(data.get("five_questions", []), 1):
        best = next((h for h in result["hits"] if h["accepted"]), None)
        snippet = best["text"][:220] + ("…" if len(best["text"]) > 220 else "") if best else "Немає релевантного фрагмента"
        lines.append("| " + " | ".join(map(clean_md, [
            i, result["question"], snippet, ", ".join(result["sources"]), result["answer"]
        ])) + " |")
    if data.get("outside_question"):
        r = data["outside_question"]
        lines += ["", "## Завдання 8. Запит поза базою", "",
                  "**Запит:** " + r["question"], "",
                  "**Знайдені chunks (включно з відхиленими порогом):**"]
        lines.extend([f"- {h['source']}, {h['id']}, схожість {h['similarity']}, "
                      f"{'використано' if h['accepted'] else 'відхилено'}"
                      for h in r["hits"]])
        lines += ["", "**Відповідь:** " + r["answer"], "",
                  "**Аналіз:** впиши свій висновок про достатність контексту та галюцинації."]
    if data.get("comparison"):
        r = data["comparison"]
        lines += ["", "## Додаткове завдання. LLM без RAG та з RAG", "",
                  "**Запит:** " + r["question"], "",
                  "**Без RAG:** " + r["without_rag"], "",
                  "**З RAG:** " + r["with_rag"]["answer"], "",]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
