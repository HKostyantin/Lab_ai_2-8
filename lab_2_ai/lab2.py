import base64
import io
import os

import numpy as np
from PIL import Image
from dash import dcc, html, Input, Output, State, ctx
import core

FOLDER = os.path.join(os.path.dirname(__file__), "train_images")
FILES = core.list_samples(FOLDER)
START_WEIGHTS = np.random.default_rng(1).uniform(0.01, 0.10, 20).tolist()
P_SAMPLES = [p for label in ("0", "1") for p in FILES[label]]
H_SAMPLES = [p for label in ("0", "1", "2") for p in FILES[label]]


def picture(path):
    with open(path, "rb") as f:
        return "data:image/bmp;base64," + base64.b64encode(f.read()).decode()


def features(path, uploaded=None, source="sample"):
    if source == "upload" and uploaded:
        img = Image.open(io.BytesIO(base64.b64decode(uploaded.split(",", 1)[1])))
        src = uploaded
    else:
        img = Image.open(path)
        src = picture(path)
    absolute, normalized = core.extract_features(img)
    total = absolute.sum()
    threshold = 0.06 * (img.width * img.height / 20) / total if total > 0 else 1.0
    bipolar = np.where(normalized >= threshold, 1, -1)
    return (absolute, normalized, bipolar), src


def vectors(absolute, normalized):
    return html.Div([
        html.P("Абсолютний вектор: " + str(absolute.astype(int).tolist())),
        html.P("Нормований вектор: " + str(np.round(normalized, 3).tolist()))
    ], style={"fontSize": "12px", "overflowWrap": "anywhere"})

def options(paths):
    return [{"label": os.path.basename(p), "value": p} for p in paths]


def perceptron(x, w, b):
    return 1 if np.dot(w, x) > b else -1


def hopfield(refs, x):
    w = sum(np.outer(ref, ref) for ref in refs)
    np.fill_diagonal(w, 0)
    y = x.copy()
    history = [y.copy()]
    stable = False
    for _ in range(30):
        s = w @ y               
        new = np.where(s > 0, 1, np.where(s < 0, -1, y))
        history.append(new.copy())
        if np.array_equal(new, y):
            stable = True
            break
        if len(history) >= 3 and np.array_equal(new, history[-3]):
            break  
        y = new
    return history[-1], w, history, stable


def hamming(refs, x):
    w = np.array(refs).T / 2
    score = x @ w + len(x) / 2
    y = score.copy()
    history = [y.copy()]
    stable = False

    for _ in range(100):
        s = y - 0.2 * (y.sum() - y)  
        ordered = np.sort(s)
        threshold = (ordered[-1] + ordered[-2]) / 2
        new = np.where(s > threshold, 1.0, -1.0)
        history.append(new.copy())
        if np.array_equal(new, y):
            stable = True
            break
        y = new

    positive = np.where(history[-1] == 1)[0]
    result = int(positive[0]) if stable and len(positive) == 1 else None
    return result, score, w, history, stable


def sample_table():
    rows = [html.Tr([html.Th(v) for v in ("Зображення", "Абсолютні ознаки 4×5", "Нормовані ознаки 4×5")])]
    for path in [p for c in ("0", "1") for p in FILES[c][:8]]:
        absolute, norm = core.extract_features(Image.open(path))
        rows.append(html.Tr([
            html.Td(os.path.basename(path)),
            html.Td(str(absolute.astype(int).tolist())),
            html.Td(str(np.round(norm, 3).tolist()))
        ]))
    return html.Details([
        html.Summary("16 навчальних зображень: абсолютні та нормовані ознаки"),
        html.Div(html.Table(rows, style={"fontSize": "11px", "borderSpacing": "8px"}),
                 style={"overflowX": "auto", "maxHeight": "360px", "overflowY": "auto"})
    ])


perceptron_layout = html.Div([
    html.H2("Перцептрон Розенблата: класи 0 і 1"),
    html.Label("Навчальне або тестове зображення"),
    dcc.Dropdown(options=options(P_SAMPLES), value=P_SAMPLES[0], id="p-file"),
    dcc.Upload(id="p-upload", children=html.Button("Завантажити зображення")),
    dcc.RadioItems(id="p-source", options=[{"label": "Із набору", "value": "sample"}, {"label": "Завантажене", "value": "upload"}], value="sample", inline=True),
    html.Label("Клас, заданий учителем"),
    dcc.Dropdown(id="p-class", options=[{"label": "0 (+1)", "value": 1},
                                         {"label": "1 (-1)", "value": -1}], value=1),
    html.Label("Швидкість навчання"), dcc.Input(id="p-rate", type="number", value=0.2, step=0.05),
    html.Label("Поріг"), dcc.Input(id="p-bias", type="number", value=0.12, step=0.01),
    html.P("Початкові ваги (за бажанням: 20 чисел через кому):"),
    dcc.Input(id="p-start", type="text", style={"width": "100%"}),
    html.Div([html.Button("Скинути ваги", id="p-reset"),
              html.Button("Перевірити", id="p-check"),
              html.Button("Навчити", id="p-teach"),
              html.Button("Навчити на 16 BMP", id="p-auto")], style={"marginTop": "12px"}),
    dcc.Store(id="p-weights", data=START_WEIGHTS),
    sample_table(),
    html.Div(id="p-result")
], style={"maxWidth": "1050px", "margin": "25px auto", "fontFamily": "Arial"})

associative_layout = html.Div([
    html.H2("Мережі Хопфілда та Хеммінга: класи 0, 1 і 2"),
    html.P("Виберіть три еталонні зображення:"),
    *[html.Div([html.Label("Клас " + c), dcc.Dropdown(
        id="h-ref-" + c, options=options(FILES[c]), value=FILES[c][0])])
      for c in ("0", "1", "2")],
    html.Div(id="h-references"),
    html.P("Невідоме зображення:"),
    dcc.Dropdown(id="h-file", options=options(H_SAMPLES), value=H_SAMPLES[1]),
    dcc.Upload(id="h-upload", children=html.Button("Завантажити невідоме зображення")),
    dcc.RadioItems(id="h-source", options=[{"label": "Із набору", "value": "sample"}, {"label": "Завантажене", "value": "upload"}], value="sample", inline=True),
    html.Button("Розпізнати", id="h-run"),
    html.Div(id="h-result")
], style={"maxWidth": "1050px", "margin": "25px auto", "fontFamily": "Arial"})


def reference_card(label, path):
    (absolute, normalized, bipolar), src = features(path)
    return html.Div([
        html.B("Еталон класу " + label), html.Br(),
        html.Img(src=src, style={"height": "90px"}),
        vectors(absolute, normalized),
        html.P("Біполярний вектор: " + str(bipolar.tolist()), style={"fontSize": "11px"})
    ], style={"display": "inline-block", "verticalAlign": "top", "width": "32%",
              "minWidth": "260px", "padding": "5px"})


def steps_table(history, refs, kind):
    names = ["Крок"] + (["Відстань до 0", "Відстань до 1", "Відстань до 2"]
                        if kind == "hop" else ["Клас 0", "Клас 1", "Клас 2"])
    rows = [html.Tr([html.Th(v) for v in names])]
    for i, y in enumerate(history):
        vals = [int(np.count_nonzero(y != ref)) for ref in refs] if kind == "hop" else np.round(y, 3)
        rows.append(html.Tr([html.Td(str(i))] + [html.Td(str(v)) for v in vals]))
    return html.Div(html.Table(rows, style={"borderSpacing": "12px", "fontSize": "12px"}),
                    style={"maxHeight": "300px", "overflowY": "auto"})


def register_callbacks(app):
    @app.callback(Output("p-weights", "data"), Output("p-result", "children"),
                  Input("p-reset", "n_clicks"), Input("p-check", "n_clicks"),
                  Input("p-teach", "n_clicks"), Input("p-auto", "n_clicks"),
                  State("p-file", "value"), State("p-upload", "contents"),
                  State("p-source", "value"), State("p-class", "value"),
                  State("p-rate", "value"), State("p-bias", "value"),
                  State("p-start", "value"), State("p-weights", "data"))
    def run_perceptron(reset, check, teach, auto, file, uploaded, source,
                       teacher, rate, threshold, start, stored):
        w = np.array(stored, dtype=float)
        if rate is None or not 0 < rate < 1:
            return stored, "Швидкість навчання має бути між 0 і 1."
        if ctx.triggered_id == "p-reset":
            try:
                w = np.array([float(v) for v in start.split(",")]) if start else np.array(START_WEIGHTS)
                if len(w) != 20 or not np.all(np.isfinite(w)) or not np.all((w > 0) & (w < 1)):
                    raise ValueError()
            except (ValueError, AttributeError):
                return stored, "Введіть рівно 20 чисел: кожне більше 0 і менше 1."
        before = w.copy()
        history = []
        if ctx.triggered_id == "p-auto":
            cases = [(core.extract_features(Image.open(path))[1], 1 if c == "0" else -1)
                     for c in ("0", "1") for path in FILES[c][:8]]
            for epoch in range(50):
                errors = 0
                for x, answer in cases:
                    y = perceptron(x, w, threshold)
                    if y != answer:
                        errors += 1
                        w += rate * (answer - y) * x
                history.append(errors)
                if errors == 0:
                    break
        (a, x, _), src = features(file, uploaded, source)
        answer_before = perceptron(x, before, threshold)
        if ctx.triggered_id == "p-teach":
            w += rate * (teacher - perceptron(x, w, threshold)) * x
        answer_after = perceptron(x, w, threshold)
        test = [(core.extract_features(Image.open(path))[1], 1 if c == "0" else -1)
                for c in ("0", "1") for path in FILES[c][8:]]
        correct = sum(perceptron(vec, w, threshold) == target for vec, target in test)
        result = [html.Img(src=src, style={"height": "120px"}), vectors(a, x),
                  html.P(f"До: {answer_before:+d} | Учитель: {teacher:+d} | Після: {answer_after:+d}"),
                  html.P("Перевірка вчителем: " + ("правильно" if answer_before == teacher else "неправильно")),
                  html.P("Ваги до корекції: " + str(np.round(before, 3).tolist())),
                  html.P("Ваги після корекції: " + str(np.round(w, 3).tolist())),
                  html.P(f"Перевірка на 4 зображеннях: {correct}/4")]
        if history:
            result += [html.H4("Збіжність навчання"),
                       html.Table([html.Tr([html.Th("Епоха"), html.Th("Помилки")])] +
                                  [html.Tr([html.Td(i + 1), html.Td(v)]) for i, v in enumerate(history)],
                                  style={"borderSpacing": "12px"})]
        return w.tolist(), html.Div(result)

    @app.callback(Output("h-references", "children"),
                  Input("h-ref-0", "value"), Input("h-ref-1", "value"), Input("h-ref-2", "value"))
    def show_references(a, b, c):
        return html.Div([reference_card(k, p) for k, p in zip(("0", "1", "2"), (a, b, c))])

    @app.callback(Output("h-result", "children"), Input("h-run", "n_clicks"),
                  State("h-ref-0", "value"), State("h-ref-1", "value"),
                  State("h-ref-2", "value"), State("h-file", "value"),
                  State("h-upload", "contents"), State("h-source", "value"))
    def run_associative(clicks, ref0, ref1, ref2, file, uploaded, source):
        if not clicks:
            return "Виберіть зображення та натисніть «Розпізнати»."
        refs = [features(p)[0][2] for p in (ref0, ref1, ref2)]
        (absolute, normalized, unknown), src = features(file, uploaded, source)
        restored, hop_w, hop_steps, hop_stable = hopfield(refs, unknown)
        distances = [int(np.count_nonzero(restored != ref)) for ref in refs]
        hop_result = str(distances.index(0)) if hop_stable and 0 in distances else "Немає стабільного точного збігу"
        winner, scores, ham_w, ham_steps, ham_stable = hamming(refs, unknown)
        return html.Div([
            html.H3("Невідоме зображення"), html.Img(src=src, style={"height": "120px"}),
            vectors(absolute, normalized), html.P("Біполярний вектор: " + str(unknown.tolist())),
            html.H3("Мережа Хопфілда"),
            html.P(f"Результат: {hop_result}; Ітерацій: {len(hop_steps)-1}; Стабільність: {'так' if hop_stable else 'ні'}"),
            steps_table(hop_steps, refs, "hop"),
            html.Pre("Матриця ваг (20×20):\n" + np.array2string(hop_w, max_line_width=120),
                     style={"overflowX": "auto", "fontSize": "11px"}),
            html.H3("Мережа Хеммінга"),
            html.P(f"Клас за другим шаром: {winner if winner is not None else 'Не визначено'}; "
                   f"Ітерацій: {len(ham_steps)-1}; Стабільність: {'так' if ham_stable else 'ні'}"),
            html.P("Оцінки першого шару: " + str(scores.tolist())),
            html.P("Кінцевий вихід другого шару: " + str(np.round(ham_steps[-1], 3).tolist())),
            steps_table(ham_steps, refs, "ham"),
            html.Pre("Ваги першого шару (20×3):\n" + np.array2string(ham_w, max_line_width=120),
                     style={"overflowX": "auto", "fontSize": "11px"}),
        ])
