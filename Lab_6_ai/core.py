import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
DOCUMENTS = BASE / "documents"
DATA = BASE / "data"
RESULTS = BASE / "results"
COLLECTION = "lab6_education_topics"

API_KEY = ""
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
VECTOR_SIZE = 768

CATEGORIES = (
    "ПЕРСОНАЛІЗАЦІЯ",
    "МАТЕРІАЛИ",
    "КОНФІДЕНЦІЙНІСТЬ",
    "ПРОМПТИ",
)
DESCRIPTIONS = {
    "ПЕРСОНАЛІЗАЦІЯ": "адаптація навчання до рівня та потреб студента",
    "МАТЕРІАЛИ": "підготовка занять, навчальних завдань, тестів і вправ",
    "КОНФІДЕНЦІЙНІСТЬ": "захист приватних даних, паролів, API-ключів",
    "ПРОМПТИ": "формулювання запитів, контекст, chunking, робота з LLM",
}
SOURCE_CATEGORIES = {
    "01_osnovy_ta_personalizatsiia.txt": "ПЕРСОНАЛІЗАЦІЯ",
    "02_materialy_ta_zvorotnyi_zviazok.txt": "МАТЕРІАЛИ",
    "03_konfidentsiinist_i_dobrochesnist.txt": "КОНФІДЕНЦІЙНІСТЬ",
    "04_kontekst_ta_prompt_engineering.txt": "ПРОМПТИ",
}

TEST_CASES = [
    {"text": "Поясни цикли Python простими словами для студента-початківця.",
     "expected": "ПЕРСОНАЛІЗАЦІЯ"},
    {"text": "Адаптуй пояснення складного алгоритму до рівня студента старших курсів.",
     "expected": "ПЕРСОНАЛІЗАЦІЯ"},
    {"text": "Підготуй план лекції й тестові запитання з основ кібербезпеки.",
     "expected": "МАТЕРІАЛИ"},
    {"text": "Створи варіант контрольної роботи з практичними завданнями.",
     "expected": "МАТЕРІАЛИ"},
    {"text": "Чи можна надсилати паспортні дані студентів сторонньому чат-боту?",
     "expected": "КОНФІДЕНЦІЙНІСТЬ"},
    {"text": "Як не допустити публікації секретного API-ключа у відкритому репозиторії?",
     "expected": "КОНФІДЕНЦІЙНІСТЬ"},
    {"text": "Як правильно задати роль моделі й формат відповіді у запиті?",
     "expected": "ПРОМПТИ"},
    {"text": "Навіщо розбивати довгий документ на chunks перед роботою з LLM?",
     "expected": "ПРОМПТИ"},
]

FEW_SHOT = [
    ("Поясни дроби школяру за допомогою побутових прикладів.", "ПЕРСОНАЛІЗАЦІЯ"),
    ("Склади п'ять тестів для перевірки засвоєння лекції.", "МАТЕРІАЛИ"),
    ("Чи безпечно додавати приватне листування до запиту ШІ?", "КОНФІДЕНЦІЙНІСТЬ"),
    ("Як додати контекст та приклад бажаної відповіді в промпт?", "ПРОМПТИ"),
]
METHODS = ("prompt", "rag", "few_shot")
METHOD_NAMES = {"prompt": "Prompt Engineering", "rag": "RAG", "few_shot": "Імітація Fine-tuning"}


def load_documents():
    docs = []
    for source, category in SOURCE_CATEGORIES.items():
        path = DOCUMENTS / source
        if not path.exists():
            raise FileNotFoundError(f"Немає документа {source} у папці documents")
        data = path.read_text(encoding="utf-8").strip()
        if not data:
            raise ValueError(f"Порожній документ: {source}")
        docs.append({"source": source, "category": category, "text": data})
    return docs


def split_into_chunks(text, max_chars=850, overlap_words=15):
    """Поділ за словами, перекриття на межах фрагментів."""
    if max_chars < 100 or overlap_words < 0:
        raise ValueError("Некоректні параметри chunking")
    words = text.split()
    result = []
    start = 0
    while start < len(words):
        end, size = start, 0
        while end < len(words):
            add = len(words[end]) + (1 if end > start else 0)
            if end > start and size + add > max_chars:
                break
            size += add
            end += 1
        result.append(" ".join(words[start:end]))
        if end == len(words):
            break
        overlap = min(overlap_words, (end - start) // 4)
        start = max(start + 1, end - overlap)
    return result


def prepare_chunks():
    chunks = []
    for document in load_documents():
        for number, text in enumerate(split_into_chunks(document["text"]), start=1):
            chunks.append({
                "id": f"{Path(document['source']).stem}_{number:03d}",
                "source": document["source"],
                "category": document["category"],
                "number": number,
                "text": text,
            })
    return chunks


def gemini_client():
    from google import genai
    from google.genai import types
    key = (API_KEY or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("Встанови GEMINI_API_KEY або впиши ключ у змінну API_KEY в core.py")
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=90000))


def is_temporary_error(error):
    status = str(error).lower()
    return any(text in status for text in (
        "503", "429", "500", "unavailable", "resource_exhausted", "high demand", "deadline exceeded"))


def ask_gemini(prompt):
    """Однакові параметри LLM для всіх трьох методів; повтори лише на 429/5xx."""
    from google.genai import types
    for attempt in range(3):
        try:
            with gemini_client() as client:
                response = client.models.generate_content(
                    model=LLM_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0,
                        max_output_tokens=1200,
                        system_instruction=(
                            "Ти класифікатор коротких українських навчальних текстів. "
                            "Виконуй інструкції користувача. Не вигадуй джерел."
                        ),
                    ),
                )
            result = (response.text or "").strip()
            if not result:
                raise ValueError("Gemini повернув порожню відповідь")
            return result
        except Exception as error:
            if attempt == 2 or not is_temporary_error(error):
                raise
            time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError("Gemini не повернув відповідь")


def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
    from google.genai import types
    if not texts:
        return []
    vectors = []
    for offset in range(0, len(texts), 8):
        batch = texts[offset:offset + 8]
        for attempt in range(3):
            try:
                with gemini_client() as client:
                    result = client.models.embed_content(
                        model=EMBED_MODEL,
                        contents=batch,
                        config=types.EmbedContentConfig(
                            task_type=task_type, output_dimensionality=VECTOR_SIZE),
                    )
                part = [list(embed.values) for embed in (result.embeddings or [])]
                if len(part) != len(batch) or any(len(v) != VECTOR_SIZE for v in part):
                    raise ValueError("Gemini повернув неповні embeddings")
                vectors.extend(part)
                break
            except Exception as error:
                if attempt == 2 or not is_temporary_error(error):
                    raise
                time.sleep(1.5 * (2 ** attempt))
    return vectors


def chroma_client():
    import chromadb
    DATA.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(DATA / "chroma"))


def get_collection():
    client = chroma_client()
    try:
        collection = client.get_collection(name=COLLECTION, embedding_function=None)
    except Exception as error:
        if "not exist" in str(error).lower() or "not found" in str(error).lower():
            raise ValueError("Спочатку натисни «Створити RAG-індекс» у завданні 3") from error
        raise
    if not collection.count():
        raise ValueError("Індекс порожній. Створи його в завданні 3")
    return collection


def build_index():
    """Повторно використана архітектура лабораторної №5: chunks + Gemini + Chroma."""
    chunks = prepare_chunks()
    vectors = embed_texts([c["text"] for c in chunks])
    if len(vectors) != len(chunks) or not chunks:
        raise RuntimeError("Не всі embeddings були отримані")
    client = chroma_client()
    existing = {getattr(x, "name", x) for x in client.list_collections()}
    if COLLECTION in existing:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        name=COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    collection.add(
        ids=[x["id"] for x in chunks],
        documents=[x["text"] for x in chunks],
        metadatas=[{"source": x["source"], "category": x["category"],
                    "number": x["number"]} for x in chunks],
        embeddings=vectors,
    )
    return {"documents": len(load_documents()), "chunks": collection.count(),
            "dimensions": len(vectors[0])}


def search(question, top_k=3, min_similarity=0.50):
    collection = get_collection()
    if not question.strip() or not 0 <= min_similarity <= 1:
        raise ValueError("Некоректний текст або поріг схожості")
    vector = embed_texts([question], "RETRIEVAL_QUERY")[0]
    query = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for i, chunk_id in enumerate(query["ids"][0]):
        metadata = query["metadatas"][0][i]
        similarity = 1 - float(query["distances"][0][i])
        hits.append({
            "id": chunk_id,
            "source": metadata["source"],
            "category": metadata["category"],
            "text": query["documents"][0][i],
            "similarity": round(similarity, 4),
            "accepted": similarity >= min_similarity,
        })
    return hits


def base_prompt(text):
    descriptions = "\n".join(f"- {cat}: {description}" for cat, description in DESCRIPTIONS.items())
    return (
        "Визнач одну найвідповіднішу категорію навчального тексту.\n"
        "Дозволені категорії (обери тільки одну):\n"
        f"{descriptions}\n"
        "Поверни ЛИШЕ назву категорії, без пояснень і розділових знаків.\n"
        f"ТЕКСТ: {text}\nКАТЕГОРІЯ:"
    )


def few_shot_prompt(text):
    demonstrations = "\n\n".join(
        f"ТЕКСТ: {example}\nКАТЕГОРІЯ: {category}" for example, category in FEW_SHOT)
    return (
        "Ось приклади правильної класифікації. Це навчальні приклади, "
        "а НЕ додаткове навчання ваг моделі.\n\n"
        f"{demonstrations}\n\n"
        f"Тепер класифікуй НОВИЙ текст тим самим способом.\n{base_prompt(text)}"
    )


def rag_prompt(text, accepted_hits):
    context = "\n\n".join(
        f"[Джерело: {hit['source']}; тематична категорія: {hit['category']}; "
        f"схожість: {hit['similarity']:.3f}]\n{hit['text']}" for hit in accepted_hits)
    return (
        "Нижче наведені релевантні фрагменти навчальних документів. "
        "Використовуй їх як додатковий контекст, не змінюючи набір категорій.\n"
        "Якщо контекст не містить відповіді, спробуй класифікувати за явним "
        "значенням запиту; якщо це неможливо — поверни НЕВИЗНАЧЕНО.\n\n"
        f"КОНТЕКСТ:\n{context or '(немає фрагментів вище порога)'}\n\n"
        f"{base_prompt(text)}"
    )


def normalize_answer(text):
    if not isinstance(text, str):
        return "НЕКОРЕКТНА ВІДПОВІДЬ"
    cleaned = re.sub(r"[`*_]", "", text.upper()).strip()
    found = [label for label in CATEGORIES if label in cleaned]
    return found[0] if len(found) == 1 else "НЕКОРЕКТНА ВІДПОВІДЬ"


def classify(text, method, min_similarity=0.50):

    if method not in METHODS:
        raise ValueError(f"Невідомий метод: {method}")
    if method == "prompt":
        raw = ask_gemini(base_prompt(text))
        hits = []
    elif method == "few_shot":
        raw = ask_gemini(few_shot_prompt(text))
        hits = []
    else:
        hits = search(text, min_similarity=min_similarity)
        raw = ask_gemini(rag_prompt(text, [hit for hit in hits if hit["accepted"]]))
    return {"raw": raw, "label": normalize_answer(raw), "hits": hits}


def results_path():
    return RESULTS / "experiments.json"


def load_results():
    file = results_path()
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {
        "model": LLM_MODEL,
        "embedding_model": EMBED_MODEL,
        "cases": {},
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_results(results):
    RESULTS.mkdir(parents=True, exist_ok=True)
    results["updated_at"] = datetime.now().isoformat(timespec="seconds")
    results_path().write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(results)


def run_test(index, min_similarity=0.50, force=False):
    if not 0 <= index < len(TEST_CASES):
        raise IndexError("Неправильний номер тесту")
    results = load_results()
    current = results.setdefault("cases", {}).setdefault(str(index + 1), {
        "text": TEST_CASES[index]["text"],
        "expected": TEST_CASES[index]["expected"],
    })
    for method in METHODS:
        if not force and method in current:
            continue
        prediction = classify(TEST_CASES[index]["text"], method, min_similarity)
        current[method] = {
            **prediction,
            "correct": prediction["label"] == TEST_CASES[index]["expected"],
        }
        save_results(results)
    return current


def run_all(min_similarity=0.50):
    for index in range(len(TEST_CASES)):
        run_test(index, min_similarity)
    return load_results()


def summary(results=None):
    results = results or load_results()
    cases = results.get("cases", {})
    report = {}
    for method in METHODS:
        completed = [case[method] for case in cases.values() if method in case]
        correct = sum(item["correct"] for item in completed)
        report[method] = {
            "count": len(completed),
            "correct": correct,
            "total": len(TEST_CASES),
            "accuracy": round(100 * correct / len(completed), 1) if completed else None,
        }
    return report


QUALITATIVE = {
    "Простота реалізації": {"prompt": 5, "rag": 2, "few_shot": 4},
    "Економність ресурсів": {"prompt": 5, "rag": 2, "few_shot": 4},
    "Швидкість підготовки": {"prompt": 5, "rag": 2, "few_shot": 4},
    "Робота з новими документами": {"prompt": 2, "rag": 5, "few_shot": 2},
    "Контроль джерел / результату": {"prompt": 2, "rag": 5, "few_shot": 3},
}

SITUATIONS = [
    ("Генератор рекламних текстів із заданою структурою", "Prompt Engineering",
     "Вимоги до стилю, обсягу й формату можна задати інструкцією; окрема база знань не потрібна."),
    ("Чат-бот за внутрішньою документацією компанії", "RAG",
     "Відповідь має базуватися на актуальних внутрішніх документах із посиланням на джерела."),
    ("Специфічний стиль за великим набором прикладів", "Справжній Fine-tuning",
     "Доцільне додаткове навчання моделі для стійкого відтворення стилю; few-shot лише його імітує."),
]


def analysis(results=None):
    info = summary(results)
    all_ready = all(info[method]["count"] == len(TEST_CASES) for method in METHODS)
    if all_ready:
        best_score = max(info[method]["accuracy"] for method in METHODS)
        winners = [METHOD_NAMES[m] for m in METHODS if info[m]["accuracy"] == best_score]
        winner = ", ".join(winners) + f" ({best_score:.1f}%)"
    else:
        winner = "Ще не визначено: необхідно завершити всі 8 тестів для кожного підходу."
    return [
        ("Який підхід дав найкращий результат?", winner),
        ("Який підхід найпростіший?", "Prompt Engineering: достатньо інструкції до готової моделі."),
        ("Який підхід потребує найбільше ресурсів?",
         "У цьому досліді RAG: embeddings, Chroma і додаткові запити. Справжній fine-tuning не виконувався."),
        ("Коли достатньо prompt?", "Коли задача зрозуміла, не потрібні приватні чи нові документи."),
        ("Коли доцільний RAG?", "Коли відповідь слід прив'язати до актуальних зовнішніх документів."),
        ("Коли потрібен Fine-tuning?", "Коли потрібна стійка спеціалізація стилю/поведінки на багатьох прикладах."),
        ("Чи завжди складніший підхід кращий?",
         "Ні. Це треба підтверджувати експериментом; складність не гарантує точності."),
        ("Чи допомогло додавання прикладів?",
         (f"Prompt: {info['prompt']['accuracy']}%, few-shot: {info['few_shot']['accuracy']}%. "
          "Порівнюємо лише після повного експерименту.") if all_ready else
         "Результат ще не визначено, поки не проведені всі тести."),
        ("Що обрати для реальної задачі?",
         "Для простої класифікації — Prompt Engineering. RAG корисний, якщо визначення категорій "
         "часто змінюються в документах. Вибір за точністю — після експерименту."),
    ]


def write_report(results):
    stats = summary(results)
    lines = [
        "# Лабораторна робота №6 — результати фактичного експерименту",
        "",
        "**Тема:** Порівняння Prompt Engineering, RAG та імітації Fine-tuning.",
        "**Задача:** класифікація навчальних текстів за 4 категоріями.",
        f"**Мовна модель:** `{results.get('model', LLM_MODEL)}`; **embedding:** `{EMBED_MODEL}`.",
        "",
        "## 1. Мета та обрана задача", "",
        "Мета: порівняти три способи адаптації мовної моделі на одній задачі та "
        "визначити їхні переваги, обмеження і точність на однакових тестах.",
        "Задача: автоматично визначити тему короткого запиту про ШІ в освіті.",
        "Категорії: " + ", ".join(CATEGORIES) + ".",
        "", "## 2. Тестові дані", "",
        "Вісім заздалегідь розмічених текстів: по два на кожну категорію. "
        "Ті самі тексти використовуються у всіх трьох підходах.",
        "", "## 3. Prompt Engineering", "",
        "Моделі подається завдання, чотири категорії з описами та вимога "
        "повернути тільки одну назву категорії. Параметр temperature = 0.",
        "", "```text", base_prompt(TEST_CASES[0]["text"]), "```", "",
        "## 4. RAG (реалізація з лабораторної №5)", "",
        "4 документи з теоретичного матеріалу лабораторної №4, використані також "
        "в лабораторній №5, поділяються на фрагменти. Gemini формує embeddings, "
        "Chroma зберігає вектори та джерела; релевантні chunks передаються "
        "Gemini як контекст для класифікації.",
        "Документи: " + ", ".join(SOURCE_CATEGORIES) + ".",
        "", "## 5. Імітація Fine-tuning (few-shot)", "",
        "Справжнє донавчання не виконується; "
        "ваги моделі не змінюються. Приклади не збігаються з тестовими текстами.",
        ""]
    for example, category in FEW_SHOT:
        lines.append(f"- **{category}**: {example}")
    lines += ["", "## Завдання 5 — спільна таблиця результатів",
        "",
        "| № | Вхідні дані | Правильна відповідь | Prompt | RAG | Few-shot |",
        "|---|---|---|---|---|---|",
    ]
    cases = results.get("cases", {})
    for i, test in enumerate(TEST_CASES, start=1):
        case = cases.get(str(i), {})
        answers = [case.get(method, {}).get("label", "—") for method in METHODS]
        clean = test["text"].replace("|", "\\|")
        lines.append("| " + " | ".join([str(i), clean, test["expected"], *answers]) + " |")
    lines += ["", "## Точність", "", "| Підхід | Правильно | Перевірено | Accuracy |",
              "|---|---:|---:|---:|"]
    for method in METHODS:
        score = stats[method]
        pct = "—" if score["accuracy"] is None else f"{score['accuracy']}%"
        lines.append(f"| {METHOD_NAMES[method]} | {score['correct']} | {score['count']}/{score['total']} | {pct} |")
    lines += ["", "**Увага:** відсоток розраховується серед уже перевірених випадків. "
              "Загальний результат інтерпретуй лише після проходження 8/8 тестів кожним методом.",
              "", "## Джерела, знайдені RAG", ""]
    for i in range(1, len(TEST_CASES) + 1):
        rag = cases.get(str(i), {}).get("rag")
        if not rag:
            lines.append(f"**{i}.** Ще не виконано.")
            continue
        sources = [f"`{hit['source']}` ({hit['similarity']:.3f})"
                   for hit in rag["hits"] if hit["accepted"]]
        lines.append(f"**{i}.** " + (", ".join(sources) or "Немає фрагментів вище порога"))
    lines += ["", "## Завдання 6 — оцінка 1–5", "",
              "5 — найкращий показник; для ресурсів 5 означає менші витрати.", "",
              "| Критерій | Prompt | RAG | Імітація Fine-tuning |", "|---|---:|---:|---:|"]
    qualities = {
        method: ("—" if stats[method]["accuracy"] is None else
                 str(max(1, min(5, round(stats[method]["accuracy"] / 20)))))
        for method in METHODS
    }
    lines.append("| Якість результату (за Accuracy) | " + " | ".join(qualities[m] for m in METHODS) + " |")
    for criterion, values in QUALITATIVE.items():
        lines.append("| " + criterion + " | " + " | ".join(str(values[m]) for m in METHODS) + " |")
    lines += ["", "**Якісні бали — аргументована оцінка реалізації, не експериментальне вимірювання швидкості чи вартості.**",
              "", "## Завдання 7 — аналіз", ""]
    for n, (question, answer) in enumerate(analysis(results), 1):
        lines.append(f"{n}. **{question}** {answer}")
    lines += ["", "## Завдання 8 — практичний вибір", ""]
    for n, (scenario, method, why) in enumerate(SITUATIONS, 1):
        lines.append(f"{n}. **{scenario}** — **{method}**. {why}")
    lines += ["", "## Висновок", "",
              "Prompt змінює інструкцію; RAG додає знайдений контекст без зміни ваг моделі; "
              "few-shot показує зразки відповідей, але не донавчає ваги. Вибір методу залежить від "
              "точності на однакових тестах, доступності документів та витрат."]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
