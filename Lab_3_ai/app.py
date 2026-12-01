
from dash import Dash, html, dcc, Input, Output, State
from core import MODEL, TASK1, TASK2, TASK3, TASK4, ROLE_PROMPT, ask

app = Dash(__name__)
app.title = "Лабораторна №3"

PAGE = {"fontFamily": "Arial", "maxWidth": "900px", "margin": "30px auto", "padding": "0 15px"}
BOX = {"border": "1px solid #ddd", "borderRadius": "8px", "padding": "18px", "marginBottom": "20px"}
ANSWER = {"whiteSpace": "pre-wrap", "background": "#f5f5f5", "padding": "12px", "borderRadius": "6px"}
BUTTON = {"padding": "10px 16px", "marginTop": "12px", "cursor": "pointer"}


def task_block(number, title, prompts, description):
    return html.Div(style=BOX, children=[
        html.H2(f"Завдання {number}. {title}"),
        html.P(description),
        dcc.Dropdown(
            options=list(prompts.keys()),
            value=next(iter(prompts)),
            id=f"choice-{number}",
            clearable=False,
        ),
        html.Button("Отримати відповідь", id=f"run-{number}", style=BUTTON),
        dcc.Store(id=f"data-{number}", data={}),
        dcc.Loading(html.Div(id=f"result-{number}"), type="circle"),
    ])


def show_results(data, prompts, is_role=False):
    blocks = []
    for name, answer in data.items():
        prompt = ROLE_PROMPT if is_role else prompts[name]
        content = [
            html.H4(name),
            html.B("Prompt:"),
            html.Pre(prompt, style={"whiteSpace": "pre-wrap", "fontFamily": "Arial"}),
        ]
        if is_role:
            content += [
                html.B("System role:"),
                html.Pre(prompts[name], style={"whiteSpace": "pre-wrap", "fontFamily": "Arial"}),
            ]
        content += [html.B("Відповідь Gemini:"), html.Pre(answer, style=ANSWER)]
        blocks.append(html.Div(content, style={"borderTop": "1px solid #ddd", "marginTop": "15px"}))
    return blocks


def run_request(name, old_data, prompt, system=None):
    data = dict(old_data or {})
    try:
        if system is None:
            data[name] = ask(prompt)
        else:
            data[name] = ask(prompt, system=system)
        error_message = ""
    except Exception as error:
        error_message = "Помилка API: " + str(error)
    return data, error_message


def add_error(blocks, error):
    if error:
        blocks.append(html.P(error, style={"color": "red"}))
    return blocks


app.layout = html.Div(style=PAGE, children=[
    html.H1("Лабораторна робота №3"),
    html.P("Робота з великими мовними моделями через API. Основи Prompt Engineering."),
    html.P("Модель: " + MODEL + ". Кнопки, відповідають за написання промпту"),
    task_block(1, "П'ять типів запитів", TASK1, "Виконай усі п'ять типів запитів."),
    task_block(2, "Zero-shot і Few-shot", TASK2, "Виконай обидва варіанти, щоб порівняти відповіді."),
    task_block(3, "Удосконалення prompt", TASK3, "Виконай початковий і вдосконалений запити."),
    task_block(4, "Системні ролі", TASK4, "Перевір три ролі на одному запиті."),
])


@app.callback(
    Output("data-1", "data"), Output("result-1", "children"),
    Input("run-1", "n_clicks"), State("choice-1", "value"), State("data-1", "data"),
    prevent_initial_call=True,
)
def task1(clicks, choice, data):
    data, error = run_request(choice, data, TASK1[choice])
    return data, add_error(show_results(data, TASK1), error)


@app.callback(
    Output("data-2", "data"), Output("result-2", "children"),
    Input("run-2", "n_clicks"), State("choice-2", "value"), State("data-2", "data"),
    prevent_initial_call=True,
)
def task2(clicks, choice, data):
    data, error = run_request(choice, data, TASK2[choice])
    return data, add_error(show_results(data, TASK2), error)


@app.callback(
    Output("data-3", "data"), Output("result-3", "children"),
    Input("run-3", "n_clicks"), State("choice-3", "value"), State("data-3", "data"),
    prevent_initial_call=True,
)
def task3(clicks, choice, data):
    data, error = run_request(choice, data, TASK3[choice])
    return data, add_error(show_results(data, TASK3), error)


@app.callback(
    Output("data-4", "data"), Output("result-4", "children"),
    Input("run-4", "n_clicks"), State("choice-4", "value"), State("data-4", "data"),
    prevent_initial_call=True,
)
def task4(clicks, choice, data):
    data, error = run_request(choice, data, ROLE_PROMPT, system=TASK4[choice])
    return data, add_error(show_results(data, TASK4, is_role=True), error)


if __name__ == "__main__":
    app.run(debug=False)
