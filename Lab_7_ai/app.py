import getpass
import os
import core
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html

if __name__ == '__main__' and not (core.API_KEY or os.getenv('GEMINI_API_KEY', '')).strip():
    try:
        core.API_KEY = getpass.getpass('Gemini API-ключ (Enter — пропустити): ').strip()
    except (EOFError, KeyboardInterrupt):
        pass

app = Dash(__name__)
app.title = 'Лабораторна №7 — AI-агент'
PAGE = {'fontFamily': 'Arial, sans-serif', 'maxWidth': '1070px', 'margin': '26px auto',
        'padding': '0 16px', 'color': '#253145'}
BOX = {'border': '1px solid #dbe3eb', 'borderRadius': '12px', 'padding': '20px',
       'marginBottom': '18px', 'backgroundColor': '#ffffff'}
BUTTON = {'padding': '10px 15px', 'borderRadius': '6px', 'border': '1px solid #8da4bb',
          'backgroundColor': '#f5f9ff', 'cursor': 'pointer', 'margin': '5px 9px 5px 0', 'fontSize': '14px'}
TEXT = {'whiteSpace': 'pre-wrap', 'overflowWrap': 'anywhere', 'backgroundColor': '#f5f7fb',
        'padding': '12px', 'borderRadius': '8px', 'lineHeight': '1.6'}


def button(label, key):
    return html.Button(label, id=key, style=BUTTON)


def section(number, title, intro, children):
    return html.Div([html.H2(f'Завдання {number}. {title}'), html.P(intro), *children], style=BOX)


def table(columns, rows):
    return dash_table.DataTable(columns=[{'id': c, 'name': c} for c in columns], data=rows,
        style_table={'overflowX': 'auto'}, style_header={'backgroundColor': '#eaf0f6', 'fontWeight': 'bold'},
        style_cell={'padding': '10px', 'textAlign': 'left', 'whiteSpace': 'normal', 'height': 'auto',
                    'minWidth': '65px', 'maxWidth': '340px', 'fontFamily': 'Arial', 'fontSize': '13px'}, page_size=10)


def problem(error):
    message = 'Помилка: ' + str(error)
    if core.is_transient_api_error(error):
        message += ('\nGemini не відповів після повторних спроб. Історія діалогу не очищена. '
                    'Натисни «Виконати запит» повторно, не очищаючи діалог.')
    return html.Pre(message, style={**TEXT, 'color': '#a11d2c'})


def record_view(record):
    return html.Div([
        html.P([html.B('Тип запиту: '), record['type']]),
        html.H4('План агента'), html.Ol([html.Li(step) for step in record['plan']]),
        html.H4('Інструменти та фактичний результат'), html.Pre(core.tool_text(record['tools']), style=TEXT),
        html.H4('Відповідь Gemini'), html.Pre(record['answer'], style=TEXT),
        html.P(f"Попередніх повідомлень у пам’яті: {record['memory_before']}")])


def history_view(history):
    return [html.Div([html.B('Користувач' if item['role'] == 'user' else 'Агент'),
                      html.Pre(item['content'], style=TEXT)]) for item in (history or [])] or [html.P('Історія порожня.')]


def results_view(rows):
    s = core.summary(rows)
    data = []
    for r in rows:
        mark = 'Пройдено' if r['passed'] is True else 'Не пройдено' if r['passed'] is False else 'Не виконано'
        data.append({'№': r['id'], 'Запит': r['query'], 'План агента': '\n'.join(r['plan']),
                     'Інструмент': core.tool_text(r['tools']), 'Результат': r['answer'], 'Оцінка': mark})
    graph = go.Figure(go.Bar(x=['Пройдено', 'Не пройдено', 'Помилка запуску', 'Ще не запущено'],
        y=[s['passed'], s['failed'], s['unavailable'], s['total']-len(rows)], marker_color=['#459a73','#bd6060','#d9a047','#a7b4c5'],
        text=[s['passed'], s['failed'], s['unavailable'], s['total']-len(rows)], textposition='outside'))
    graph.update_layout(template='plotly_white', title='Результати тестування', height=320,
                        margin=dict(l=35,r=25,t=55,b=45), yaxis=dict(range=[0,8], dtick=1, title='Кількість тестів'))
    return [html.P(f"Пройдено {s['passed']}/{s['total']}; викликів Calculator: {s['tools']}."),
            table(['№','Запит','План агента','Інструмент','Результат','Оцінка'], data),
            dcc.Graph(figure=graph), html.Details([html.Summary('Деталі автоматичних перевірок'),
            *[html.P(f"№{r['id']}: " + '; '.join(f'{k}: {"так" if v else "ні"}' for k,v in r['checks'].items())) for r in rows]])]


app.layout = html.Div(style=PAGE, children=[
    dcc.Store(id='memory', storage_type='session', data=[]),
    dcc.Store(id='last-record', storage_type='session'),
    html.H1('Лабораторна робота №7'),
    html.P('Розробка простого AI-агента. Навчальний Q&A-агент з плануванням, Calculator та Memory.'),
    html.P('Gemini: ' + core.LLM_MODEL + ('; API-ключ вказано.' if (core.API_KEY or os.getenv('GEMINI_API_KEY','')).strip() else '; API-ключ не вказано. Локальні результати доступні без ключа.')),
    section(1, 'Визначення задачі агента', 'Варіант 3 — навчальний Q&A-агент.', [
        button('Показати задачу та схему', 'show-task'), html.Div(id='result-1')]),
    section(2, 'Визначення інструментів', 'Calculator виконує арифметику окремо від LLM.', [
        button('Показати інструменти', 'show-tools'), html.Div(id='result-2')]),
    section(3, 'Реалізація агента', 'Введи запит або обери приклад. Для перевірки Memory використовуй один діалог.', [
        dcc.Dropdown(id='example', options=[{'label': f"{c['id']}. {c['query']}", 'value': c['query']} for c in core.TEST_CASES], placeholder='Обрати приклад'),
        dcc.Textarea(id='query', placeholder='Введи завдання...', style={'width':'100%', 'height':'90px', 'marginTop':'10px', 'boxSizing':'border-box'}),
        button('Виконати запит', 'send'), button('Очистити діалог', 'clear'),
        dcc.Loading(html.Div(id='result-3'), type='circle')]),
    section(4, 'Реалізація планування', 'План створюється Gemini до виконання інструмента.', [
        button('Показати останній план', 'show-plan'), html.Div(id='result-4')]),
    section(5, 'Додавання пам’яті (Memory)', 'Історія зберігається в межах сесії браузера; останні 20 повідомлень передаються моделі.', [
        html.P('Для ручної перевірки послідовно надішли приклади №4, №5, №6 після очищення діалогу.'),
        button('Показати історію', 'show-memory'), html.Div(id='result-5')]),
    section(6, 'Тестування агента', '7 різних запитів; №4–6 виконуються послідовно в окремій тестовій історії.', [
        button('Запустити всі тести Gemini', 'run-tests'), button('Показати збережені результати Gemini', 'show-results'),
        button('Показати локальні тести (без API)', 'show-local'), dcc.Loading(html.Div(id='result-6'), type='circle')]),
    section(7, 'Аналіз роботи агента', 'Оцінка планування, вибору інструмента, пам’яті та обмежень.', [
        button('Показати аналіз', 'show-analysis'), html.Div(id='result-7')]),
    html.P('Звіт: results/RESULTS.md; локальна перевірка: results/LOCAL_RESULTS.md.', style={'color':'#59687a'})])


@app.callback(Output('result-1','children'), Input('show-task','n_clicks'), prevent_initial_call=True)
def task1(_):
    return [html.P('Агент визначає тип запиту, планує дії, за потреби викликає Calculator та формує відповідь з урахуванням попередніх повідомлень.'),
            html.Pre('Запит + Memory → Gemini (аналіз і план)\n                    ↓\n           Чи потрібен інструмент?\n             ↓ ні       ↓ так\n             ↓       Calculator\n             ↓           ↓\n             └──────→ результат\n                     ↓\n             Gemini → відповідь → Memory', style=TEXT)]


@app.callback(Output('result-2','children'), Input('show-tools','n_clicks'), prevent_initial_call=True)
def task2(_):
    return table(list(core.TOOLS[0]), core.TOOLS)


@app.callback(Output('query','value'), Input('example','value'), prevent_initial_call=True)
def choose_example(value):
    return value or ''


@app.callback(Output('result-3','children'), Output('memory','data'), Output('last-record','data'),
              Input('send','n_clicks'), Input('clear','n_clicks'), State('query','value'),
              State('memory','data'), State('last-record','data'), prevent_initial_call=True,
              running=[(Output('send','disabled'), True, False), (Output('clear','disabled'), True, False)])
def task3(_, __, query, history, last):
    if ctx.triggered_id == 'clear':
        return html.P('Діалог очищено.'), [], None
    try:
        record, history = core.run_agent(query, history)
        return record_view(record), history, record
    except Exception as error:
        return problem(error), history or [], last


@app.callback(Output('result-4','children'), Input('show-plan','n_clicks'), Input('last-record','data'))
def task4(_, record):
    if not record:
        return html.P('Спочатку виконай запит у завданні 3.')
    return [html.Ol([html.Li(step) for step in record['plan']]), html.Pre(core.tool_text(record['tools']), style=TEXT)]


@app.callback(Output('result-5','children'), Input('show-memory','n_clicks'), Input('memory','data'))
def task5(_, history):
    return history_view(history)


@app.callback(Output('result-6','children'), Input('run-tests','n_clicks'), Input('show-results','n_clicks'),
              Input('show-local','n_clicks'), prevent_initial_call=True,
              running=[(Output('run-tests','disabled'),True,False),(Output('show-results','disabled'),True,False),(Output('show-local','disabled'),True,False)])
def task6(_, __, ___):
    try:
        if ctx.triggered_id == 'show-local':
            import json
            rows = json.loads((core.RESULTS/'local_experiments.json').read_text(encoding='utf-8'))
            return [html.P('Локальна перевірка з тестовою заміною LLM. Це НЕ результати Gemini.'), *results_view(rows)]
        if ctx.triggered_id == 'run-tests':
            if not (core.API_KEY or os.getenv('GEMINI_API_KEY','')).strip():
                raise ValueError('Спочатку введи Gemini API-ключ і перезапусти програму.')
            rows = core.run_suite()
        else:
            rows = core.load_results()
        return [html.P('Фактичні результати Gemini. Автоматична оцінка не замінює ручну перевірку пояснень.'), *results_view(rows)]
    except Exception as error:
        return problem(error)


@app.callback(Output('result-7','children'), Input('show-analysis','n_clicks'), prevent_initial_call=True)
def task7(_):
    rows = core.load_results()
    s = core.summary(rows)
    return [html.P(f"Gemini: пройдено {s['passed']} із {s['total']}; помилки запуску: {s['unavailable']}." if rows else 'Фактичний запуск Gemini ще не виконано.'),
            html.P('Просте питання — без Calculator. Арифметика — через Calculator; план і результати інструмента показані окремо.'),
            html.P('Тести №4–6 перевіряють пам’ять на трьох послідовних запитах; автоматична оцінка використовує очікувані значення 135 хв і 2,25 год.'),
            html.P('Приклад помилки: ділення 10 / 0. Calculator повертає повідомлення про ділення на нуль, а не вигадане число.'),
            html.P('Обмеження: API, останні 20 повідомлень, можливий неправильний план LLM, відсутність веб-пошуку. Якість пояснень потрібно оцінювати вручну.')]


if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=8050)
