import os
import getpass
import core as rag_core

from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html

from core import (
    API_KEY, CATEGORIES, DESCRIPTIONS, EMBED_MODEL, FEW_SHOT, LLM_MODEL,
    METHODS, METHOD_NAMES, QUALITATIVE, SITUATIONS, TEST_CASES,
    analysis, base_prompt, build_index, classify, few_shot_prompt,
    load_documents, load_results, prepare_chunks, run_all, run_test, summary,
)

if __name__ == "__main__" and not (rag_core.API_KEY or os.getenv("GEMINI_API_KEY", "")).strip():
    print("\nДля запитів до Gemini потрібен API-ключ.")
    print("Введи його тут або один раз впиши в core.py: API_KEY = \"...\"")
    try:
        rag_core.API_KEY = getpass.getpass("Gemini API-ключ (символи не видно): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nКлюч не введено. Його можна додати пізніше у core.py.")
    API_KEY = rag_core.API_KEY

app = Dash(__name__)
app.title = "Лабораторна №6 — Порівняння LLM-підходів"
PAGE = {"fontFamily": "Arial, sans-serif", "maxWidth": "1070px", "margin": "26px auto",
        "padding": "0 16px", "color": "#253145"}
BOX = {"border": "1px solid #dbe3eb", "borderRadius": "12px", "padding": "20px",
       "marginBottom": "18px", "backgroundColor": "#ffffff"}
BUTTON = {"padding": "10px 15px", "borderRadius": "6px", "border": "1px solid #8da4bb",
          "backgroundColor": "#f5f9ff", "cursor": "pointer", "margin": "5px 9px 5px 0",
          "fontSize": "14px"}
TEXT = {"whiteSpace": "pre-wrap", "overflowWrap": "anywhere", "backgroundColor": "#f5f7fb",
        "padding": "12px", "borderRadius": "8px", "lineHeight": "1.6"}


def section(number, title, intro, buttons, extra=None):
    elements = [html.H2(f"Завдання {number}. {title}"), html.P(intro)]
    if extra is not None:
        elements.append(extra)
    for key, label in buttons:
        elements.append(html.Button(label, id=key, style=BUTTON))
    elements.append(dcc.Loading(html.Div(id=f"result-{number}"), type="circle"))
    return html.Div(elements, style=BOX)


def table(columns, rows):
    return dash_table.DataTable(
        columns=[{"id": column, "name": column} for column in columns],
        data=rows,
        style_table={"overflowX": "auto", "maxHeight": "520px", "overflowY": "auto"},
        style_header={"backgroundColor": "#eaf0f6", "fontWeight": "bold"},
        style_cell={"padding": "10px", "textAlign": "left", "whiteSpace": "normal",
                    "height": "auto", "maxWidth": "350px", "fontFamily": "Arial", "fontSize": "13px"},
        page_size=10,
    )


def problem(error):
    return html.Pre("Помилка: " + str(error), style={**TEXT, "color": "#a11d2c"})


def render_hits(hits):
    if not hits:
        return html.P("Для цього підходу зовнішні документи не використовуються.")
    views = []
    for hit in hits:
        status = "ВИКОРИСТАНО" if hit["accepted"] else "НИЖЧЕ ПОРОГА"
        views.append(html.Details([
            html.Summary(
                f"{hit['source']} · {hit['category']} · схожість {hit['similarity']:.3f} · {status}"
            ),
            html.Pre(hit["text"], style=TEXT),
        ], open=hit["accepted"], style={"marginBottom": "10px"}))
    return views


def render_prediction(result, method):
    return [
        html.H4(f"Результат: {METHOD_NAMES[method]}"),
        html.P([html.B("Категорія: "), result["label"]]),
        html.Details([html.Summary("Сира відповідь Gemini"),
                      html.Pre(result["raw"], style=TEXT)]),
        *([html.H4("RAG: джерела й фрагменти"), *render_hits(result["hits"])]
          if method == "rag" else []),
    ]


def experiment_table(saved):
    cases = saved.get("cases", {})
    rows = []
    for i, case in enumerate(TEST_CASES, 1):
        entry = cases.get(str(i), {})
        rows.append({
            "№": i,
            "Текст": case["text"],
            "Правильно": case["expected"],
            **{METHOD_NAMES[method]: entry.get(method, {}).get("label", "—")
               for method in METHODS},
        })
    return table(["№", "Текст", "Правильно", *[METHOD_NAMES[m] for m in METHODS]], rows)


def accuracy_table(saved):
    rows = []
    for method, values in summary(saved).items():
        rows.append({
            "Метод": METHOD_NAMES[method],
            "Правильні": values["correct"],
            "Виконано": f"{values['count']}/{values['total']}",
            "Accuracy": "—" if values["accuracy"] is None else f"{values['accuracy']}%",
        })
    return table(["Метод", "Правильні", "Виконано", "Accuracy"], rows)


app.layout = html.Div(style=PAGE, children=[
    html.H1("Лабораторна робота №6"),
    html.P("Порівняння Prompt Engineering, RAG та імітації Fine-tuning (few-shot prompting)."),
    html.P(f"Gemini: {LLM_MODEL}; embeddings: {EMBED_MODEL}. "
           + ("API-ключ вказано." if (API_KEY or os.getenv("GEMINI_API_KEY", "")).strip()
                else "API-ключ не вказано; запити до Gemini не виконуються.")),

    section(1, "Обрана задача та тестові дані",
            "Класифікувати короткі навчальні тексти на 4 категорії. "
            "Для трьох методів використовуються ті самі 8 прикладів.",
            [("show-data", "Показати категорії, документи та 8 текстів")],
            extra=html.Div([
                html.P("Обери тестовий приклад для демонстрації завдань 2–4:"),
                dcc.Dropdown(id="example", clearable=False, value="0",
                             options=[{"label": f"{i+1}. {case['text']}", "value": str(i)}
                                      for i, case in enumerate(TEST_CASES)]),
            ])),

    section(2, "Prompt Engineering",
            "Один чіткий промпт, 4 дозволені категорії. Перевіряється на тих самих 8 текстах.",
            [("show-prompt", "Показати промпт"),
             ("try-prompt", "Перевірити на обраному тексті")]),

    section(3, "RAG із лабораторної №5",
            "4 TXT-документи з попередньої лабораторної → chunks → Gemini embeddings → "
            "Chroma → релевантний контекст → Gemini. Індекс створюється один раз.",
            [("index-rag", "Створити RAG-індекс"),
             ("try-rag", "Перевірити RAG на обраному тексті")],
            extra=html.Div([
                html.P("Мінімальна косинусна схожість (застосовується й у завданні 5):"),
                dcc.Slider(id="threshold", min=0, max=0.9, step=0.05, value=0.50,
                           marks={0: "0", 0.3: "0.3", 0.5: "0.5", 0.7: "0.7", 0.9: "0.9"}),
            ])),

    section(4, "Імітація Fine-tuning через few-shot",
            "Надаємо Gemini 4 приклади класифікації перед новим текстом. "
            "Справжнього донавчання моделі немає.",
            [("show-few-shot", "Показати few-shot приклади"),
             ("try-few-shot", "Перевірити на обраному тексті")]),

    section(5, "Порівняльний експеримент",
            "Три підходи отримують однакові тексти. Результат кожного успішного "
            "запиту автоматично записується в results/experiments.json. "
            "Після помилки 503 можна повторити запуск — виконані кроки не дублюються.",
            [("run-one", "Виконати 3 методи для обраного тексту"),
             ("run-all", "Виконати решту для всіх 8 текстів"),
             ("show-results", "Показати наявні результати")]),

    section(6, "Оцінювання якості та порівняння",
            "Обчислюємо Accuracy = правильні / виконані × 100%. "
            "Критерії оцінюємо за шкалою 1–5 (5 — найкраще; для витрат 5 — економніше).",
            [("show-scores", "Показати точність і таблицю оцінок")]),

    section(7, "Аналіз результатів",
            "Відповіді на 9 аналітичних запитань із методички з урахуванням "
            "фактично виконаних експериментів.",
            [("show-analysis", "Показати аналіз")]),

    section(8, "Практичний вибір підходу",
            "Оберемо доцільний метод для рекламного генератора, корпоративного чат-бота "
            "та адаптації стилю на великому наборі прикладів.",
            [("show-situations", "Показати 3 ситуації")]),

    html.P("Після досліду відкрий results/RESULTS.md — там автоматично з'являться "
           "таблиця результатів, точність, джерела та аналіз. ",
           style={"color": "#59687a"}),
])


@app.callback(Output("result-1", "children"), Input("show-data", "n_clicks"),
              prevent_initial_call=True)
def task1(_):
    try:
        documents = load_documents()
        return [
            html.H4("4 категорії"),
            table(["Категорія", "Опис"], [
                {"Категорія": name, "Опис": DESCRIPTIONS[name]} for name in CATEGORIES]),
            html.H4("Документи з лабораторної №5"),
            table(["Джерело", "Тема", "Символів"], [
                {"Джерело": row["source"], "Тема": row["category"],
                 "Символів": len(row["text"])} for row in documents]),
            html.P(f"Підготовлено chunks: {len(prepare_chunks())}"),
            html.H4("Тестові тексти (8 штук)"),
            table(["№", "Текст", "Правильно"], [
                {"№": i+1, "Текст": item["text"], "Правильно": item["expected"]}
                for i, item in enumerate(TEST_CASES)]),
        ]
    except Exception as error:
        return problem(error)


@app.callback(Output("result-2", "children"),
              Input("show-prompt", "n_clicks"), Input("try-prompt", "n_clicks"),
              State("example", "value"), prevent_initial_call=True)
def task2(_, __, test_index):
    text = TEST_CASES[int(test_index)]["text"]
    result = [html.H4("Промпт"), html.Pre(base_prompt(text), style=TEXT)]
    if ctx.triggered_id == "try-prompt":
        try:
            result += render_prediction(classify(text, "prompt"), "prompt")
        except Exception as error:
            return result + [problem(error)]
    return result


@app.callback(Output("result-3", "children"),
              Input("index-rag", "n_clicks"), Input("try-rag", "n_clicks"),
              State("example", "value"), State("threshold", "value"),
              prevent_initial_call=True)
def task3(_, __, test_index, threshold):
    try:
        if ctx.triggered_id == "index-rag":
            info = build_index()
            return [html.P(
                f"Індекс створено: {info['documents']} документи, "
                f"{info['chunks']} chunks, embeddings розмірності {info['dimensions']}. "
                "Збережено в data/chroma."),
                html.P("Повторно індексувати потрібно лише після зміни документів."),
            ]
        result = classify(TEST_CASES[int(test_index)]["text"], "rag", threshold)
        return render_prediction(result, "rag")
    except Exception as error:
        return problem(error)


@app.callback(Output("result-4", "children"),
              Input("show-few-shot", "n_clicks"), Input("try-few-shot", "n_clicks"),
              State("example", "value"), prevent_initial_call=True)
def task4(_, __, test_index):
    text = TEST_CASES[int(test_index)]["text"]
    response = [html.H4("Навчальні приклади"),
                table(["Текст", "Категорія"], [
                    {"Текст": item, "Категорія": category} for item, category in FEW_SHOT]),
                html.Details([html.Summary("Повний few-shot промпт"),
                              html.Pre(few_shot_prompt(text), style=TEXT)]),
                html.P("Ці 4 приклади не входять до 8 тестових даних.")]
    if ctx.triggered_id == "try-few-shot":
        try:
            response += render_prediction(classify(text, "few_shot"), "few_shot")
        except Exception as error:
            response += [problem(error)]
    return response


@app.callback(Output("result-5", "children"),
              Input("run-one", "n_clicks"), Input("run-all", "n_clicks"),
              Input("show-results", "n_clicks"),
              State("example", "value"), State("threshold", "value"),
              prevent_initial_call=True)
def task5(_, __, ___, test_index, threshold):
    note = None
    try:
        if ctx.triggered_id == "run-one":
            run_test(int(test_index), threshold)
            note = f"Приклад №{int(test_index) + 1} перевірено, результат збережено."
        elif ctx.triggered_id == "run-all":
            run_all(threshold)
            note = "Виконано всі відсутні тести."
    except Exception as error:
        note = ("Тимчасова помилка: " + str(error) + "\n"
                "Уже виконані результати збережені. Повтори запуск, щоб продовжити.")
    saved = load_results()
    elements = [html.Pre(note, style=TEXT)] if note else []
    return elements + [experiment_table(saved), html.H4("Проміжна точність"),
                       accuracy_table(saved),
                       html.P("Поки не виконано 8/8 для кожного методу, оцінка є проміжною.")]


@app.callback(Output("result-6", "children"), Input("show-scores", "n_clicks"),
              prevent_initial_call=True)
def task6(_):
    scores = summary()
    quality = {method: ("—" if scores[method]["accuracy"] is None else
                        max(1, min(5, round(scores[method]["accuracy"] / 20))))
               for method in METHODS}
    marks = [{"Критерій": "Якість результату (на основі точності)",
              **{METHOD_NAMES[method]: quality[method] for method in METHODS}}]
    for criterion, values in QUALITATIVE.items():
        marks.append({"Критерій": criterion,
                      **{METHOD_NAMES[method]: values[method] for method in METHODS}})
    return [html.H4("Кількість правильних і точність"), accuracy_table(load_results()),
            html.H4("Оцінки за критеріями (1–5)"),
            table(["Критерій", *[METHOD_NAMES[m] for m in METHODS]], marks),
            html.P("Оцінки простоти, ресурсів і швидкості — обґрунтована експертна "
                   "оцінка за шкалою 1–5, а не виміряний час чи ціна.")]


@app.callback(Output("result-7", "children"), Input("show-analysis", "n_clicks"),
              prevent_initial_call=True)
def task7(_):
    views = []
    for number, (question, answer) in enumerate(analysis(), start=1):
        views.append(html.P([html.B(f"{number}. {question} "), answer]))
    return views


@app.callback(Output("result-8", "children"), Input("show-situations", "n_clicks"),
              prevent_initial_call=True)
def task8(_):
    return [html.Div([
        html.H4(f"Ситуація {number}: {scenario}"),
        html.P([html.B(f"Вибір: {method}. "), why]),
    ]) for number, (scenario, method, why) in enumerate(SITUATIONS, start=1)]


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
