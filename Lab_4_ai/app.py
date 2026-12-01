from pathlib import Path
from dash import Dash, dcc, html, dash_table, Input, Output, State, ctx
from core import (
    MODEL, TEXT, TASK1, TASK2_ONE, TASK3_PROMPT, TASK4_PROMPT,
    TASK6_PROMPT, ask, make_tests_step_by_step, parse_json,
    split_into_chunks, summarize_whole, summarize_by_chunks,
)

app = Dash(__name__)
app.title = "Лабораторна №4"

PAGE = {"fontFamily": "Arial, sans-serif", "maxWidth": "950px", "margin": "25px auto", "padding": "0 14px", "color": "#222"}
BOX = {"border": "1px solid #ddd", "borderRadius": "10px", "padding": "18px", "marginBottom": "18px"}
BUTTON = {"padding": "10px 14px", "margin": "6px 9px 6px 0", "cursor": "pointer"}
ANSWER = {"whiteSpace": "pre-wrap", "overflowWrap": "anywhere", "background": "#f5f5f5", "padding": "12px", "borderRadius": "6px", "lineHeight": "1.5"}


def section(number, title, description, buttons, extra=None):
    children = [html.H2(f"Завдання {number}. {title}"), html.P(description)]
    if extra is not None:
        children.append(extra)
    for button_id, caption in buttons:
        children.append(html.Button(caption, id=button_id, style=BUTTON))
    children.extend([
        dcc.Store(id=f"data-{number}", data={}),
        dcc.Loading(html.Div(id=f"result-{number}"), type="circle"),
    ])
    return html.Div(children, style=BOX, id=f"task-{number}")


def block(title, prompt, answer, extra=None):
    children = [html.H4(title)]
    if prompt:
        children.extend([html.B("Prompt:"), html.Pre(prompt, style=ANSWER)])
    if extra:
        children.append(html.P(extra))
    children.extend([html.B("Відповідь Gemini:"), html.Pre(answer, style=ANSWER)])
    return html.Div(children, style={"borderTop": "1px solid #ddd", "marginTop": "15px"})


def error_text(error):
    return html.P("Помилка: " + str(error), style={"color": "#b00020"})


def show(data, prompts):
    return [block(name, prompts[name], answer) for name, answer in data.items()]


with open(Path(__file__).with_name("material.txt"), "r", encoding="utf-8") as file:
    SAMPLE = file.read()

scores = [
    "Звичайний prompt", "Просунутий prompt", "Декомпозиція", "Chunking",
    "Temperature = 0", "Temperature = 0.5", "Temperature = 1",
]

app.layout = html.Div(style=PAGE, children=[
    html.H1("Лабораторна робота №4"),
    html.P("Просунутий Prompt Engineering, Context Engineering та керування генерацією."),
    html.P("Модель: " + MODEL + "."),
    section(1, "Звичайний і просунутий prompt",
            "Один текст, два способи формулювання завдання.",
            [("t1-simple", "Звичайний prompt"), ("t1-advanced", "Просунутий prompt")]),
    section(2, "Декомпозиція задачі",
            "Порівняй один загальний запит із трьома послідовними запитами. Другий варіант робить 3 API-виклики.",
            [("t2-one", "Один запит"), ("t2-steps", "Покроково (3 запити)")]),
    section(3, "Імітація ReAct",
            "Задача → план → виконання → перевірка → результат. Без справжнього AI-агента.",
            [("t3-run", "Виконати ReAct")]),
    section(4, "Структурований результат JSON",
            "Gemini повертає JSON. Python перевіряє, чи він коректний і чи має потрібні поля.",
            [("t4-run", "Отримати JSON")]),
    section(5, "Великий контекст і chunking",
            "Встав свій довгий текст або залиш готовий приклад. Chunking надсилає окремий запит для кожної частини й один підсумковий. Це може зайняти більше часу.",
            [("t5-whole", "Без chunking"), ("t5-chunks", "Із chunking")],
            extra=html.Div([
                html.P("Документ для порівняння:"),
                dcc.Textarea(id="long-text", value=SAMPLE,
                             style={"width": "100%", "height": "180px", "boxSizing": "border-box"}),
                html.P(f"Готовий приклад: {len(SAMPLE)} символів, "
                       f"{len(split_into_chunks(SAMPLE))} фрагменти.",
                       style={"fontSize": "14px", "color": "#555"}),
            ])),
    section(6, "Параметри temperature та top-p",
            "Один і той самий prompt. Змінюється тільки потрібний параметр: temperature (top-p = 1) або top-p (temperature = 0.7).",
            [("t6-temp0", "Temperature 0"), ("t6-temp05", "Temperature 0.5"),
             ("t6-temp1", "Temperature 1"), ("t6-top05", "Top-p 0.5"),
             ("t6-top08", "Top-p 0.8"), ("t6-top1", "Top-p 1.0")]),
    html.Div(style=BOX, id="task-7", children=[
    ]),
])


@app.callback(Output("data-1", "data"), Output("result-1", "children"),
              Input("t1-simple", "n_clicks"), Input("t1-advanced", "n_clicks"),
              State("data-1", "data"), prevent_initial_call=True)
def task1(n1, n2, data):
    name = "Звичайний" if ctx.triggered_id == "t1-simple" else "Просунутий"
    data = dict(data or {})
    try:
        data[name] = ask(TASK1[name])
        return data, show(data, TASK1)
    except Exception as e:
        return data, show(data, TASK1) + [error_text(e)]


@app.callback(Output("data-2", "data"), Output("result-2", "children"),
              Input("t2-one", "n_clicks"), Input("t2-steps", "n_clicks"),
              State("data-2", "data"), prevent_initial_call=True)
def task2(n1, n2, data):
    data = dict(data or {})
    try:
        if ctx.triggered_id == "t2-one":
            data["one"] = ask(TASK2_ONE, max_tokens=1500)
        else:
            data["steps"] = make_tests_step_by_step()
    except Exception as e:
        error = error_text(e)
    else:
        error = None
    result = []
    if "one" in data:
        result.append(block("Один загальний prompt", TASK2_ONE, data["one"]))
    if "steps" in data:
        for name, answer in data["steps"].items():
            result.append(block(name, "Послідовний етап на основі попередньої відповіді", answer))
    if error:
        result.append(error)
    return data, result


@app.callback(Output("data-3", "data"), Output("result-3", "children"),
              Input("t3-run", "n_clicks"), State("data-3", "data"), prevent_initial_call=True)
def task3(n, data):
    data = dict(data or {})
    try:
        data["result"] = ask(TASK3_PROMPT)
        return data, [block("Імітація ReAct", TASK3_PROMPT, data["result"])]
    except Exception as e:
        previous = [block("Імітація ReAct", TASK3_PROMPT, data["result"])] if "result" in data else []
        return data, previous + [error_text(e)]


@app.callback(Output("data-4", "data"), Output("result-4", "children"),
              Input("t4-run", "n_clicks"), State("data-4", "data"), prevent_initial_call=True)
def task4(n, data):
    data = dict(data or {})
    try:
        raw = ask(TASK4_PROMPT, json_mode=True)
        data["result"] = parse_json(raw)
        return data, [block("Правильний JSON — перевірено Python", TASK4_PROMPT, data["result"])]
    except Exception as e:
        previous = [block("JSON", TASK4_PROMPT, data["result"])] if "result" in data else []
        return data, previous + [error_text(e)]


@app.callback(Output("data-5", "data"), Output("result-5", "children"),
              Input("t5-whole", "n_clicks"), Input("t5-chunks", "n_clicks"),
              State("long-text", "value"), State("data-5", "data"), prevent_initial_call=True)
def task5(n1, n2, text, data):
    data = dict(data or {})
    if not text or len(text.strip()) < 1000:
        return data, [error_text("Для цього завдання введи довший текст (від 1000 символів).")]
    if data.get("source") != text:
        data = {"source": text}
    try:
        if ctx.triggered_id == "t5-whole":
            data["whole"] = summarize_whole(text)
        else:
            chunks, parts, final = summarize_by_chunks(text)
            data["chunks"] = {"texts": chunks, "summaries": parts, "final": final}
    except Exception as e:
        error = error_text(e)
    else:
        error = None

    result = []
    if "whole" in data:
        result.append(block("Без chunking (1 запит)", "Узагальни увесь документ одразу", data["whole"]))
    if "chunks" in data:
        chunks_data = data["chunks"]
        result.append(html.H4(f"Chunking: {len(chunks_data['texts'])} фрагментів"))
        for i, (chunk, summary) in enumerate(zip(chunks_data["texts"], chunks_data["summaries"]), 1):
            result.append(block(f"Фрагмент {i} ({len(chunk)} символів)",
                                "Узагальни цей фрагмент", summary))
        result.append(block("Загальний результат після chunking", "Об'єднай часткові узагальнення",
                            chunks_data["final"]))
    if error:
        result.append(error)
    return data, result


PARAMS = {
    "t6-temp0": ("Temperature 0", 0, 1.0),
    "t6-temp05": ("Temperature 0.5", 0.5, 1.0),
    "t6-temp1": ("Temperature 1", 1, 1.0),
    "t6-top05": ("Top-p 0.5", 0.7, 0.5),
    "t6-top08": ("Top-p 0.8", 0.7, 0.8),
    "t6-top1": ("Top-p 1.0", 0.7, 1.0),
}


@app.callback(Output("data-6", "data"), Output("result-6", "children"),
              *[Input(button_id, "n_clicks") for button_id in PARAMS],
              State("data-6", "data"), prevent_initial_call=True)
def task6(*args):
    data = dict(args[-1] or {})
    name, temperature, top_p = PARAMS[ctx.triggered_id]
    try:
        data[name] = ask(TASK6_PROMPT, temperature=temperature, top_p=top_p)
        error = None
    except Exception as e:
        error = error_text(e)
    results = [block(name, TASK6_PROMPT, answer,
                     f"temperature = {PARAMS[button_id][1]}; top-p = {PARAMS[button_id][2]}")
               for button_id, (name, _, _) in PARAMS.items() if name in data
               for answer in [data[name]]]
    if error:
        results.append(error)
    return data, results


if __name__ == "__main__":
    app.run(debug=False)
