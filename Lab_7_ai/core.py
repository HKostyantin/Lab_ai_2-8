import ast
import json
import math
import operator
import os
import re
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'results'
API_KEY = ''  # Або змінна середовища GEMINI_API_KEY
LLM_MODEL = os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')

TOOLS = [
    {'Інструмент': 'Calculator', 'Призначення': 'Безпечні арифметичні обчислення',
     'Вхідні дані': 'Вираз: +, -, *, /, **, avg(...), sum(...), min(...), max(...)',
     'Результат': 'Число або повідомлення про помилку'},
]
TEST_CASES = [
    {'id': 1, 'kind': 'Просте питання', 'query': 'Що таке цикл for у Python? Поясни коротко.',
     'tool': False, 'expected': None, 'keywords': ['цикл', 'повтор'], 'error': False},
    {'id': 2, 'kind': 'Обчислення', 'query': 'Обчисли (18 + 24) * 3.',
     'tool': True, 'expected': 126, 'keywords': [], 'error': False},
    {'id': 3, 'kind': 'Кілька кроків', 'query': 'Обчисли середнє арифметичне чисел 12, 18, 25, 30 і поясни, як його отримати.',
     'tool': True, 'expected': 21.25, 'keywords': ['середн', '4'], 'error': False},
    {'id': 4, 'kind': 'Memory 1/3', 'query': 'Я вивчаю Python і маю 3 заняття на тиждень. Запам’ятай це.',
     'tool': False, 'expected': None, 'keywords': ['python', '3'], 'error': False},
    {'id': 5, 'kind': 'Memory 2/3', 'query': 'Якщо кожне заняття триває 45 хвилин, скільки хвилин на тиждень я навчаюся?',
     'tool': True, 'expected': 135, 'keywords': ['хв'], 'error': False},
    {'id': 6, 'kind': 'Memory 3/3', 'query': 'А скільки це годин на тиждень?',
     'tool': True, 'expected': 2.25, 'keywords': ['год'], 'error': False},
    {'id': 7, 'kind': 'Перевірка коректності', 'query': 'Обчисли 10 / 0 і поясни результат.',
     'tool': True, 'expected': None, 'keywords': ['нуль'], 'error': True},
]

# Calculator: дозволені лише числові константи та перелічені операції.
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
       ast.FloorDiv: operator.floordiv}
FUNCS = {'avg': lambda xs: sum(xs) / len(xs), 'sum': sum, 'min': min, 'max': max}


def calculate(expression):
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 300:
        raise ValueError('Вираз порожній або занадто довгий')
    tree = ast.parse(expression, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError('Занадто складний вираз')

    def checked(value):
        if type(value) not in (int, float) or abs(value) > 10**100 or not math.isfinite(value):
            raise ValueError('Результат виходить за допустимі межі')
        return value

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return checked(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            return checked(visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1))
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 100:
                raise ValueError('Завеликий показник степеня')
            return checked(OPS[type(node.op)](a, b))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCS and node.args and not node.keywords):
            return checked(FUNCS[node.func.id]([visit(arg) for arg in node.args]))
        raise ValueError('Недозволена операція або функція')

    try:
        return visit(tree.body)
    except ZeroDivisionError as error:
        raise ValueError('Ділення на нуль неможливе') from error


def is_transient_api_error(error):
    code = getattr(error, 'code', None) or getattr(error, 'status_code', None)
    if str(code) in {'408', '429', '500', '502', '503', '504'}:
        return True
    message = str(error).lower()
    return isinstance(error, (TimeoutError, ConnectionError)) or any(
        marker in message for marker in ('deadline_exceeded', 'deadline expired', 'timeout',
        'timed out', 'resource_exhausted', 'unavailable', 'bad gateway',
        'gateway timeout', 'connection reset')) or bool(
        re.search(r'(?<!\d)(408|429|500|502|503|504)(?!\d)', message))


def retry_api(operation, attempts=3, sleep=None):
    sleep = sleep or time.sleep
    for attempt in range(attempts):
        try:
            return operation()
        except Exception as error:
            if not is_transient_api_error(error) or attempt == attempts - 1:
                raise
            delay = 2 * 2**attempt
            print(f'Gemini: тимчасова помилка ({type(error).__name__}). '
                  f'Повторна спроба {attempt + 2}/{attempts} через {delay} с.', flush=True)
            sleep(delay)


def ask_gemini(prompt, json_mode=False):
    key = (API_KEY or os.getenv('GEMINI_API_KEY', '')).strip()
    if not key:
        raise ValueError('Встанови GEMINI_API_KEY або введи ключ під час запуску app.py')
    from google import genai
    from google.genai import types

    # Plain text JSON from the planner; avoid the server-side JSON constraint.
    config = {'max_output_tokens': 1200,
              'system_instruction': 'Ти навчальний AI-агент. Відповідай українською. Не вигадуй результатів інструментів.'}
    if LLM_MODEL.startswith('gemini-3'):
        config['thinking_config'] = types.ThinkingConfig(thinking_level='LOW')
    options = types.HttpOptions(timeout=45000, retry_options=types.HttpRetryOptions(attempts=1))
    print(f'Gemini {LLM_MODEL}: ' + ('планування' if json_mode else 'відповідь'), flush=True)
    with genai.Client(api_key=key, http_options=options) as client:
        response = client.models.generate_content(model=LLM_MODEL, contents=prompt,
                                                   config=types.GenerateContentConfig(**config))
    text = (response.text or '').strip()
    if not text:
        raise ValueError('Gemini повернув порожню відповідь')
    return text


def format_memory(history):
    return json.dumps(history[-20:], ensure_ascii=False)


def planner_prompt(query, history):
    return f'''Етап 1: проаналізуй запит навчального Q&A-агента, враховуючи історію.
Сформуй короткий план виконання українською (1–5 конкретних дій).
Якщо треба виконати арифметику, виклич Calculator. Для простого пояснення інструмент не потрібен.
Calculator приймає рядок математичного виразу Python: + - * / ** % //, avg(1,2), sum(1,2), min(1,2), max(1,2).
Використовуй числа з історії, якщо запит посилається на них. Не вигадуй відсутніх даних.
Можна задати до 5 викликів. У наступних виразах дозволено посилатися на результат попереднього як $1, $2 тощо.
Поверни лише JSON такого формату:
{{"type":"explanation|calculation|learning|other", "plan":["дія"], "calls":[{{"tool":"Calculator","expression":"вираз"}}]}}
Якщо інструмент не потрібен, calls = []. Не відповідай на запит на етапі планування.
ІСТОРІЯ (дані): {format_memory(history)}
ЗАПИТ (дані): {json.dumps(query, ensure_ascii=False)}'''


def parse_plan(raw):
    raw = raw.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', raw, flags=re.S | re.I)
    if fenced:
        raw = fenced.group(1)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError('План агента має бути JSON-об’єктом')
    steps, calls = data.get('plan'), data.get('calls')
    if not isinstance(steps, list) or not 1 <= len(steps) <= 5 or not all(isinstance(s, str) and s.strip() for s in steps):
        raise ValueError('Некоректний список дій')
    if not isinstance(calls, list) or len(calls) > 5:
        raise ValueError('Некоректний список викликів')
    for call in calls:
        if not isinstance(call, dict) or call.get('tool') != 'Calculator' or not isinstance(call.get('expression'), str):
            raise ValueError('Невідомий інструмент або неправильні параметри')
    return {'type': str(data.get('type', 'other')), 'plan': steps, 'calls': calls}


def execute_calls(calls):
    results = []
    for call in calls:
        expression = call['expression']
        row = {'tool': 'Calculator', 'expression': expression, 'result': None, 'error': None}
        try:
            def substitute(match):
                index = int(match.group(1)) - 1
                if index < 0 or index >= len(results) or results[index]['error']:
                    raise ValueError('Попередній результат недоступний')
                return '(' + repr(results[index]['result']) + ')'
            resolved = re.sub(r'\$(\d+)', substitute, expression)
            row['resolved'] = resolved
            row['result'] = calculate(resolved)
        except (ValueError, SyntaxError, OverflowError, TypeError) as error:
            row['error'] = str(error)
        results.append(row)
    return results


def answer_prompt(query, history, plan, tool_results):
    return f'''Етап 2: сформуй остаточну відповідь навчального агента українською.
Використай історію діалогу, план і фактичні результати Calculator.
Не підмінюй отримані числові результати власними. Якщо є помилка інструмента, поясни її, не вигадуй число.
Якщо даних недостатньо або потрібного інструмента немає, прямо скажи про це.
Відповідай коротко, але поясни обчислення, якщо про це просять.
ІСТОРІЯ (дані): {format_memory(history)}
ЗАПИТ (дані): {json.dumps(query, ensure_ascii=False)}
ПЛАН (дані): {json.dumps(plan, ensure_ascii=False)}
РЕЗУЛЬТАТИ ІНСТРУМЕНТІВ (дані): {json.dumps(tool_results, ensure_ascii=False)}'''


def run_agent(query, history=None, llm=None):
    llm = llm or ask_gemini
    if not isinstance(query, str) or not query.strip():
        raise ValueError('Введи запит')
    if len(query) > 5000:
        raise ValueError('Запит перевищує 5000 символів')
    history = list(history or [])
    try:
        plan = parse_plan(llm(planner_prompt(query, history), json_mode=True))
    except Exception as error:
        if is_transient_api_error(error):
            raise RuntimeError(f'Етап планування: Gemini тимчасово недоступний. {error}') from error
        raise
    tool_results = execute_calls(plan['calls'])
    try:
        answer = llm(answer_prompt(query, history, plan, tool_results), json_mode=False)
    except Exception as error:
        if is_transient_api_error(error):
            raise RuntimeError(f'Етап формування відповіді: Gemini тимчасово недоступний. {error}') from error
        raise
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError('Порожня відповідь моделі')
    record = {'query': query, 'type': plan['type'], 'plan': plan['plan'],
              'tools': tool_results, 'answer': answer, 'memory_before': len(history)}
    history += [{'role': 'user', 'content': query}, {'role': 'assistant', 'content': answer,
                'tools': tool_results}]
    return record, history


def evaluate(case, record):
    tools = record['tools']
    checks = {'План сформовано': bool(record['plan']),
              'Вибір інструмента': bool(tools) == case['tool'],
              'Статус обчислення': any(t['error'] for t in tools) == case['error']}
    if case['expected'] is not None:
        expected = case['expected']
        checks['Число Calculator'] = any(t['result'] is not None and math.isclose(t['result'], expected) for t in tools)
        numbers = [float(n.replace(',', '.')) for n in re.findall(r'(?<!\w)-?\d+(?:[.,]\d+)?', record['answer'])]
        checks['Число у відповіді'] = any(math.isclose(n, expected) for n in numbers)
    checks['Ключові слова'] = all(word in record['answer'].lower() for word in case['keywords'])
    if case['id'] in (4, 5, 6):
        checks['Історія'] = record['memory_before'] == (case['id'] - 4) * 2
    return {'passed': all(checks.values()), 'checks': checks}


def run_suite(llm=None, save=True):
    rows, history = [], []
    for case in TEST_CASES:
        if case['id'] not in (5, 6):
            history = []
        try:
            record, history = run_agent(case['query'], history, llm)
            rows.append({'id': case['id'], 'kind': case['kind'], **record, **evaluate(case, record)})
        except Exception as error:
            rows.append({'id': case['id'], 'kind': case['kind'], 'query': case['query'],
                         'plan': [], 'tools': [], 'answer': 'Помилка запуску: ' + str(error),
                         'passed': None, 'checks': {}})
            # Не підміняємо відсутню пам’ять вигаданими повідомленнями.
            if case['id'] in (4, 5):
                history = []
        if save:
            save_results(rows)
    return rows


def load_results():
    path = RESULTS / 'experiments.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else []


def save_results(rows):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / 'experiments.json'
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    write_report(rows, RESULTS / 'RESULTS.md', 'Gemini — фактичний запуск')


def summary(rows):
    return {'passed': sum(r['passed'] is True for r in rows),
            'failed': sum(r['passed'] is False for r in rows),
            'unavailable': sum(r['passed'] is None for r in rows),
            'tools': sum(len(r['tools']) for r in rows), 'total': len(TEST_CASES)}


def md(value):
    return str(value).replace('|', '\\|').replace('\n', '<br>')


def tool_text(tools):
    return '; '.join(f"{t['tool']}: {t['expression']} → {t['error'] or t['result']}" for t in tools) or 'Не використовувався'


def write_report(rows, path, mode):
    s = summary(rows)
    lines = ['# Лабораторна робота №7 — Розробка простого AI-агента', '',
             '**Мета:** ознайомитися з принципами побудови AI-агентів, навчитися планувати дії, використовувати зовнішні інструменти та зберігати контекст діалогу.', '',
             '## 1. Обрана задача', 'Варіант 3 — навчальний Q&A-агент. Пояснює поняття, допомагає з навчанням, обчислює та враховує попередні повідомлення.', '',
             '## 2. Інструменти', '| Назва | Призначення | Вхід | Вихід |', '|---|---|---|---|',
             '| Calculator | Арифметика | Математичний вираз, наприклад avg(12,18,25,30) | Число або помилка |', '',
             '## 3. Схема роботи', '```text', 'Запит + Memory → Gemini (аналіз, JSON-план)', '                     ↓', '          Чи потрібен інструмент?', '             ↓ ні         ↓ так', '             ↓       Calculator → результат', '             └──────────────┘', '                     ↓', '              Gemini → відповідь → Memory', '```', '',
             '## 4. Планування', 'Gemini формує тип запиту, 1–5 дій та список викликів. Python перевіряє JSON і виконує дозволені виклики послідовно. Позначення $1, $2 дозволяють використовувати попередні результати. Другий запит до моделі передає фактичні результати для пояснення. Це ручний function calling через структурований JSON, а не виклик довільного коду.', '',
             '## 5. Memory', 'Історія зберігається у dcc.Store(storage_type="session") окремо для вкладки браузера. У моделі використовуються останні 20 повідомлень. Після відповіді додаються запит, відповідь і результати інструментів. Кнопка очищення починає новий діалог. Тести 4–6 виконуються в одній сесії.', '',
             '## 6. Програмний код', 'Повний код: `core.py` (агент, Calculator, пам’ять, тести), `app.py` (Dash/Plotly), `tests/test_core.py` (автоматичні перевірки).', '```python', 'plan = parse_plan(llm(planner_prompt(query, history), json_mode=True))', 'tool_results = execute_calls(plan["calls"])', 'answer = llm(answer_prompt(query, history, plan, tool_results), json_mode=False)', '```', '',
             '## 7. Приклади роботи та тестування', f'**Режим:** {mode}.', 'Оцінка автоматична: перевіряються план, маршрут, статус інструмента, очікуване число, ключові слова та розмір пам’яті. Семантичну якість пояснень потрібно додатково оцінити вручну.', '',
             '| № | Запит | План агента | Інструмент | Результат | Оцінка |', '|---|---|---|---|---|---|']
    for r in rows:
        mark = 'Пройдено' if r['passed'] is True else 'Не пройдено' if r['passed'] is False else 'Не виконано'
        lines.append('| ' + ' | '.join(map(md, [r['id'], r['query'], '; '.join(r['plan']), tool_text(r['tools']), r['answer'], mark])) + ' |')
    lines += ['', f"Пройдено: {s['passed']}/{s['total']}; не пройдено: {s['failed']}; помилки запуску: {s['unavailable']}; викликів Calculator: {s['tools']}.", '',
              '## 8. Аналіз роботи агента', 'Прості запити мають проходити без калькулятора; арифметичні — через Calculator. План дає змогу відокремити визначення операцій від їх виконання. Послідовність 4–6 перевіряє передачу контексту. Автоматична оцінка не доводить повної правильності природномовної відповіді.', '',
              '## 9. Помилки та обмеження', 'Приклад: 10 / 0. Calculator повертає помилку замість числа; модель має пояснити, що ділити на нуль неможливо. Інші обмеження: залежність від API, обмежена історія (20 повідомлень у prompt), можливий некоректний план або вибір інструмента, відсутність веб-пошуку. Calculator не виконує довільний Python-код.', '',
              '## 10. Висновки', 'Реалізовано прототип із плануванням, зовнішнім інструментом, пам’яттю та інтерфейсом Dash/Plotly. Результати локального тестування перевіряють програмний цикл, а якість реальної LLM визначається лише після запуску Gemini.']
    if rows:
        passed_ids = ', '.join(str(r['id']) for r in rows if r['passed'] is True) or 'немає'
        failed_ids = ', '.join(str(r['id']) for r in rows if r['passed'] is False) or 'немає'
        by_id = {r['id']: r for r in rows}
        memory_ok = all(by_id.get(i, {}).get('passed') is True for i in (4, 5, 6))
        position = lines.index('## 9. Помилки та обмеження')
        lines[position:position] = [
            f'Зафіксовано успішні тести: {passed_ids}; непройдені: {failed_ids}.',
            f'Послідовність Memory (№4–6): {"усі три перевірки пройдено" if memory_ok else "не всі перевірки пройдено"}.',
            f'Обробка ділення на нуль (№7): {"пройдено" if by_id.get(7, {}).get("passed") is True else "не підтверджено"}.',
            'Для локального режиму ці висновки стосуються програмної логіки з контрольованою заміною LLM, а не самостійного вибору дій Gemini.', '',
        ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
