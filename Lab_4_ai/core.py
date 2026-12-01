import json
from google import genai
from google.genai import types

API_KEY = ""
MODEL = "gemini-3.5-flash-lite"
SYSTEM = "Ти помічник. Відповідай українською, чітко і без зайвого тексту."

TEXT = (
    "Штучний інтелект використовують у навчанні для перевірки тестів, "
    "пошуку інформації та створення індивідуальних завдань. "
    "Викладач може швидше підготувати вправи, а студент - отримати пояснення складної теми. "
    "При цьому відповіді мовних моделей інколи містять помилки. "
    "Тому інформацію потрібно перевіряти, а особисті дані - не передавати "
    "невідомим сервісам. На мою думку, ШІ робить навчання цікавішим, "
    "але не може повністю замінити викладача."
)

TASK1 = {
    "Звичайний": f"Проаналізуй текст і визнач основні ідеї:\n\n{TEXT}",
    "Просунутий": (
        "Ти викладач інформатики. Проаналізуй навчальний текст для першокурсника. "
        "Використовуй тільки інформацію з тексту. Виконай етапи: "
        "1) визнач тему; 2) виділи 3–5 ключових ідей; "
        "3) назви основні поняття; 4) напиши висновок одним реченням. "
        "Оформи відповідь під чотирма заголовками: Тема, Ідеї, Поняття, Висновок.\n\n"
        + TEXT
    ),
}

TASK2_ONE = (
    "За цим текстом створи 4 тестові запитання. "
    "Для кожного дай 3 варіанти відповіді (А, Б, В) і вкажи один правильний. "
    "Не додавай фактів, яких немає в тексті.\n\n" + TEXT
)

TASK3_PROMPT = (
    "Проаналізуй текст і відокрем твердження, які можна перевірити, "
    "від оцінок та висновків автора. Не стверджуй, що перевірив факти в інтернеті. "
    "Покажи чотири короткі розділи: "
    "1. План дій (2–3 пункти); "
    "2. Виконання (приклади тверджень із тексту та їх категорії); "
    "3. Перевірка (чи класифікація відповідає тексту); "
    "4. Результат (короткий висновок).\n\n" + TEXT
)

TASK4_PROMPT = (
    "Проаналізуй текст і поверни ЛИШЕ JSON із полями: "
    '"topic" (рядок), "key_ideas" (список із 3–5 рядків), '
    '"keywords" (список із 3–5 рядків), "conclusion" (рядок). '
    "Не додавай інших полів. Користуйся тільки текстом.\n\n" + TEXT
)

TASK6_PROMPT = (
    "Запропонуй 5 різних ідей використання штучного інтелекту "
    "для навчання студентів. Напиши короткий нумерований список: "
    "одна ідея — одне речення."
)


def ask(prompt, temperature=None, top_p=None, json_mode=False, max_tokens=4096):
    if not API_KEY or API_KEY == "ВСТАВ_СВІЙ_API_КЛЮЧ":
        raise ValueError("Встав Gemini API-ключ у core.py")

    settings = {
        "system_instruction": SYSTEM,
        "max_output_tokens": max_tokens,
    }
    if temperature is not None:
        settings["temperature"] = temperature
    if top_p is not None:
        settings["top_p"] = top_p
    if json_mode:
        settings["response_mime_type"] = "application/json"

    with genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(timeout=45000),
    ) as client:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(**settings),
        )

    answer = (response.text or "").strip()
    if not answer:
        raise ValueError("Gemini не повернув текст. Спробуй повторити запит.")
    return answer


def make_tests_step_by_step():
    step1 = ask(
        "Виділи 4 головні поняття та факти, які можна перевірити за текстом. "
        "Пиши тільки те, що є в тексті.\n\n" + TEXT,
        max_tokens=1300,
    )
    step2 = ask(
        "На основі наведених понять і фактів склади 4 запитання, "
        "на які можна відповісти за текстом. Без варіантів відповідей.\n\n"
        f"Поняття й факти:\n{step1}\n\nПочатковий текст:\n{TEXT}",
        max_tokens=1300,
    )
    step3 = ask(
        "До кожного з 4 запитань додай варіанти А, Б, В. "
        "Познач одну правильну відповідь. Перевір, щоб правильні відповіді "
        "підтверджувалися початковим текстом.\n\n"
        f"Запитання:\n{step2}\n\nПочатковий текст:\n{TEXT}",
        max_tokens=2200,
    )
    return {"Етап 1. Поняття та факти": step1,
            "Етап 2. Запитання": step2,
            "Етап 3. Варіанти і відповіді": step3}


def parse_json(answer):
    data = json.loads(answer)
    fields = ("topic", "key_ideas", "keywords", "conclusion")
    if not isinstance(data, dict) or set(data) != set(fields):
        raise ValueError("JSON отримано, але набір полів не відповідає вимогам")
    if not isinstance(data["topic"], str) or not isinstance(data["conclusion"], str):
        raise ValueError("Поля topic та conclusion мають бути рядками")
    for field in ("key_ideas", "keywords"):
        if not isinstance(data[field], list) or not all(isinstance(x, str) for x in data[field]):
            raise ValueError(f"Поле {field} має бути списком рядків")
    return json.dumps(data, ensure_ascii=False, indent=2)


def split_into_chunks(text, max_chars=4500):
    words = text.split()
    chunks = []
    current = []
    size = 0
    for word in words:
        if current and size + len(word) + 1 > max_chars:
            chunks.append(" ".join(current))
            current, size = [], 0
        current.append(word)
        size += len(word) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def summarize_whole(text):
    return ask(
        "Зроби узагальнення наведеного документа українською. "
        "Виділи 5 основних ідей і короткий висновок. Не додавай нових фактів.\n\n" + text,
        max_tokens=2200,
    )
    

def summarize_by_chunks(text):
    chunks = split_into_chunks(text)
    if len(chunks) < 2:
        raise ValueError("Текст замалий для chunking. Встав довший документ.")
    if len(chunks) > 10:
        raise ValueError("Вийшло понад 10 фрагментів. Для цієї демонстрації обери коротший документ.")

    summaries = []
    for i, chunk in enumerate(chunks, 1):
        print(f"Chunk {i}/{len(chunks)}")
        part = ask(
            "Стисло підсумуй цей фрагмент документа у 3–4 реченнях. "
            "Збережи важливі факти; нічого не вигадуй.\n\n" + chunk,
            max_tokens=850,
        )
        summaries.append(part)

    joined = "\n\n".join(
        f"Частина {i}: {summary}" for i, summary in enumerate(summaries, 1)
    )
    final = ask(
        "Створи загальне узагальнення документа з наведених часткових підсумків. "
        "Виділи 5 основних ідей і висновок. Не додавай інформацію, якої немає в частинах.\n\n"
        + joined,
        max_tokens=1300,
    )
    return chunks, summaries, final
