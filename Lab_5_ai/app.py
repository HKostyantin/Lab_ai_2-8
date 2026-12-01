import os
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html

from core import (
    LLM_MODEL, EMBED_MODEL, OUTSIDE_QUESTION, QUESTIONS,
    build_index, index_info, load_documents, prepare_chunks,
    rag_answer, run_comparison, run_five_questions, run_outside, search,
)

app = Dash(__name__)
app.title = "Лабораторна №5 - RAG"

PAGE = {"fontFamily": "Arial, sans-serif", "maxWidth": "1040px", "margin": "26px auto",
        "padding": "0 15px", "color": "#20242a"}
BOX = {"padding": "18px", "border": "1px solid #dfe3e8", "borderRadius": "10px",
       "marginBottom": "18px"}
BUTTON = {"padding": "10px 14px", "cursor": "pointer", "margin": "6px 9px 6px 0"}
TEXT = {"whiteSpace": "pre-wrap", "overflowWrap": "anywhere", "background": "#f7f8fa",
        "borderRadius": "7px", "padding": "12px", "lineHeight": "1.5"}
FIELD = {"width": "100%", "minHeight": "78px", "boxSizing": "border-box",
         "padding": "10px", "fontFamily": "Arial"}


def section(number, name, description, buttons, extra=None):
    content = [html.H2(f"Завдання {number}. {name}"), html.P(description)]
    if extra is not None:
        content.append(extra)
    for button_id, title in buttons:
        content.append(html.Button(title, id=button_id, style=BUTTON))
    content.append(dcc.Loading(html.Div(id=f"result-{number}"), type="circle"))
    return html.Div(content, style=BOX)


def error_view(error):
    return html.Pre("Помилка: " + str(error), style={**TEXT, "color": "#b00020"})


def output_table(columns, rows):
    return dash_table.DataTable(
        columns=[{"name": col, "id": col} for col in columns],
        data=rows, style_table={"overflowX": "auto", "maxHeight": "450px", "overflowY": "auto"},
        style_cell={"textAlign": "left", "whiteSpace": "normal", "height": "auto",
                    "minWidth": "95px", "maxWidth": "360px", "padding": "8px",
                    "fontFamily": "Arial", "fontSize": "13px"},
        style_header={"fontWeight": "bold", "backgroundColor": "#f2f4f6"},
        page_size=12,
    )


def hits_view(hits):
    if not hits:
        return [html.P("Фрагментів не знайдено.")]
    content = []
    for hit in hits:
        flag = "ВИКОРИСТАНО" if hit["accepted"] else "НИЖЧЕ ПОРОГА"
        content.append(html.Details([
            html.Summary(f"{hit['source']} · {hit['id']} · схожість {hit['similarity']:.3f} · {flag}"),
            html.Pre(hit["text"], style=TEXT),
        ], style={"marginBottom": "10px"}, open=bool(hit["accepted"])))
    return content


def rag_view(result):
    return [
        html.H4("Відповідь Gemini з RAG"),
        html.Pre(result["answer"], style=TEXT),
        html.P("Використані джерела: " + (", ".join(result["sources"]) or "немає")),
        html.P(f"Контекстних фрагментів: {result['used_chunks']}"),
        html.H4("Знайдені фрагменти та їхні джерела"),
        *hits_view(result["hits"]),
    ]


app.layout = html.Div(style=PAGE, children=[
    html.H1("Лабораторна робота №5"),
    html.P("Побудова простої RAG-системи: документи → chunks → Gemini embeddings → Chroma → пошук → Gemini."),
    html.P(f"Мовна модель: {LLM_MODEL}. Embedding-модель: {EMBED_MODEL}. "
           + ("API-ключ задано." if os.getenv("GEMINI_API_KEY", "").strip()
              else "API-ключ не задано"),
           style={"color": "#555"}),

    section(1, "Підготовка документів",
            "Завантаж 4 TXT-документи на тему використання ШІ в освіті; усі взято з material.txt лабораторної №4.",
            [("t1-run", "Показати документи")]),

    section(2, "Chunking",
            "Розбити кожен документ на частини приблизно по 850 символів із перекриттям, збережи назву джерела.",
            [("t2-run", "Розбити на chunks")]),

    section(3, "Embeddings",
            "Gemini створить справжні 768-вимірні embeddings для chunks. Та сама кнопка записує їх у Chroma (завдання 4). Потрібен API-ключ та інтернет.",
            [("t3-run", "Створити embeddings та індекс")]),

    section(4, "Векторне сховище Chroma",
            "Перевір кількість векторів, розмірність і збережені джерела (база розташована в data/chroma).",
            [("t4-run", "Перевірити Chroma")]),

    section(5, "Пошук релевантних фрагментів",
            "Запит теж перетворюється на embedding. Chroma повертає найближчі chunks та їхню косинусну схожість.",
            [("t5-run", "Знайти фрагменти")], extra=html.Div([
                html.P("Запитання:"),
                dcc.Textarea(id="question", value=QUESTIONS[0], style=FIELD),
                html.P("Мінімальна схожість (евристика; можна змінювати для експерименту):"),
                dcc.Slider(id="min-similarity", min=0, max=0.9, step=0.05, value=0.55,
                           marks={0: "0", 0.3: "0.3", 0.55: "0.55", 0.7: "0.7", 0.9: "0.9"}),
            ])),

    section(6, "Генерація відповіді LLM",
            "Те саме запитання з завдання 5. У prompt передаються тільки фрагменти, які пройшли поріг.",
            [("t6-run", "Отримати RAG-відповідь")]),

    section(7, "Перевірка п'яти запитань",
            "Автоматично виконай 5 RAG-запитів. Фактичні відповіді та джерела збережуться у results/experiments.json і results/RESULTS.md. Це щонайменше 5 embedding-запитів і до 5 LLM-запитів.",
            [("t7-run", "Перевірити всі 5 запитань")]),

    section(8, "Обмеження RAG",
            "Постав запитання, якого немає в базі, і окремо порівняй LLM без RAG та з RAG (додаткове завдання).",
            [("t8-outside", "Перевірити запит поза базою"),
             ("t8-compare", "Порівняти без RAG і з RAG")],
            extra=html.Div([
                html.P("Запит, якого немає в документах:"),
                dcc.Textarea(id="outside-question", value=OUTSIDE_QUESTION, style=FIELD),
                html.P("Запит для порівняння:"),
                dcc.Textarea(id="compare-question", value=QUESTIONS[0], style=FIELD),
                html.P("Поріг із завдання 5 застосовується також у завданнях 6–8.",
                       style={"color": "#555"}),
            ])),

])


@app.callback(Output("result-1", "children"), Input("t1-run", "n_clicks"), prevent_initial_call=True)
def task1(_):
    try:
        docs = load_documents()
        return [html.P(f"Завантажено документів: {len(docs)}"),
                output_table(["Джерело", "Символів", "Початок тексту"], [
                    {"Джерело": d["source"], "Символів": len(d["text"]),
                     "Початок тексту": d["text"][:220]} for d in docs])]
    except Exception as e:
        return error_view(e)


@app.callback(Output("result-2", "children"), Input("t2-run", "n_clicks"), prevent_initial_call=True)
def task2(_):
    try:
        chunks = prepare_chunks()
        return [html.P(f"Створено chunks: {len(chunks)}"),
                output_table(["Chunk ID", "Джерело", "№", "Текст (початок)"], [
                    {"Chunk ID": c["id"], "Джерело": c["source"], "№": c["number"],
                     "Текст (початок)": c["text"][:330]} for c in chunks]),
                html.H4("Повний текст перших трьох chunks"),
                *[html.Details([html.Summary(c["id"]), html.Pre(c["text"], style=TEXT)])
                  for c in chunks[:3]]]
    except Exception as e:
        return error_view(e)


@app.callback(Output("result-3", "children"), Input("t3-run", "n_clicks"), prevent_initial_call=True)
def task3(_):
    try:
        info = build_index()
        stored = index_info()
        return [html.P(f"Проіндексовано документів: {info['documents']}; "
                       f"фрагментів: {info['chunks']}; розмірність embedding: {info['dimensions']}."),
                html.P("Вектори збережені в Chroma та залишаться після закриття програми."),
                html.Pre(str(stored["samples"][0]["vector"]), style=TEXT)]
    except Exception as e:
        return error_view(e)


@app.callback(Output("result-4", "children"), Input("t4-run", "n_clicks"), prevent_initial_call=True)
def task4(_):
    try:
        info = index_info()
        return [html.P(f"Збережено векторів: {info['count']}"),
                output_table(["Chunk ID", "Джерело", "№", "Розмірність", "Вектор (перші 8)", "Текст"], [
                    {"Chunk ID": s["id"], "Джерело": s["source"], "№": s["chunk_number"],
                     "Розмірність": s["dimension"], "Вектор (перші 8)": str(s["vector"]),
                     "Текст": s["text"]} for s in info["samples"]])]
    except Exception as e:
        return error_view(e)


@app.callback(Output("result-5", "children"), Input("t5-run", "n_clicks"),
              State("question", "value"), State("min-similarity", "value"), prevent_initial_call=True)
def task5(_, question, threshold):
    try:
        hits = search(question, min_similarity=float(threshold))
        return [html.P(f"Знайдено chunks: {len(hits)}; пройшли поріг: "
                       f"{sum(h['accepted'] for h in hits)}."), *hits_view(hits)]
    except Exception as e:
        return error_view(e)


@app.callback(Output("result-6", "children"), Input("t6-run", "n_clicks"),
              State("question", "value"), State("min-similarity", "value"), prevent_initial_call=True)
def task6(_, question, threshold):
    try:
        return rag_view(rag_answer(question, min_similarity=float(threshold)))
    except Exception as e:
        return error_view(e)


@app.callback(Output("result-7", "children"), Input("t7-run", "n_clicks"),
              State("min-similarity", "value"), prevent_initial_call=True)
def task7(_, threshold):
    try:
        rows = run_five_questions(min_similarity=float(threshold))
        return [html.P("П'ять результатів збережені в results/RESULTS.md та experiments.json."),
                output_table(["№", "Запит", "Фрагмент", "Джерело", "Відповідь LLM"], [
                    {"№": i, "Запит": r["question"],
                     "Фрагмент": next((h["text"][:360] for h in r["hits"] if h["accepted"]), "не знайдено"),
                     "Джерело": ", ".join(r["sources"]) or "немає",
                     "Відповідь LLM": r["answer"]} for i, r in enumerate(rows, 1)])]
    except Exception as e:
        return [error_view(e), html.P("Якщо частина запитів встигла завершитися, "
                                      "вона вже збережена в results/RESULTS.md.")]


@app.callback(Output("result-8", "children"), Input("t8-outside", "n_clicks"),
              Input("t8-compare", "n_clicks"), State("outside-question", "value"),
              State("compare-question", "value"), State("min-similarity", "value"),
              prevent_initial_call=True)
def task8(_, __, outside_question, compare_question, threshold):
    try:
        if ctx.triggered_id == "t8-outside":
            result = run_outside(outside_question, min_similarity=float(threshold))
            return [html.P("Перевір, чи відмовляється модель від вигадування факту."),
                    *rag_view(result),
                    html.P("Поріг схожості — лише евристика. Навіть близький chunk може не "
                           "містити відповіді; остаточно це перевіряється за текстом контексту.")]
        result = run_comparison(compare_question, min_similarity=float(threshold))
        return [html.H4("Однакове запитання"), html.P(result["question"]),
                html.H4("Gemini БЕЗ RAG"), html.Pre(result["without_rag"], style=TEXT),
                html.H4("Gemini З RAG"), *rag_view(result["with_rag"])]
    except Exception as e:
        return error_view(e)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
