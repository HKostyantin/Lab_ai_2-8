import getpass
import os
import threading
from copy import deepcopy
import core
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

if __name__ == '__main__' and not (core.API_KEY or os.getenv('GEMINI_API_KEY','')).strip():
    try:
        core.API_KEY = getpass.getpass('Gemini API-ключ (Enter — пропустити): ').strip()
    except (EOFError, KeyboardInterrupt):
        pass

app = Dash(__name__)
app.title = 'Лабораторна №8 - MultiAgent + MCP'
PAGE = {'fontFamily':'Arial, sans-serif','maxWidth':'1070px','margin':'26px auto','padding':'0 16px','color':'#253145'}
BOX = {'border':'1px solid #dbe3eb','borderRadius':'12px','padding':'20px','marginBottom':'18px','backgroundColor':'#fff'}
BUTTON = {'padding':'10px 15px','borderRadius':'6px','border':'1px solid #8da4bb','backgroundColor':'#f5f9ff','cursor':'pointer','margin':'5px 9px 5px 0','fontSize':'14px'}
TEXT = {'whiteSpace':'pre-wrap','overflowWrap':'anywhere','backgroundColor':'#f5f7fb','padding':'12px','borderRadius':'8px','lineHeight':'1.6'}
AREA = {'width':'100%','height':'105px','marginTop':'10px','boxSizing':'border-box','fontFamily':'Arial'}


def button(label,key):
    return html.Button(label,id=key,style=BUTTON)


def section(n,title,intro,children):
    return html.Div([html.H2(f'Завдання {n}. {title}'),html.P(intro),*children],style=BOX)


def table(rows):
    if not rows: return html.P('Даних ще немає.')
    return dash_table.DataTable(columns=[{'id':c,'name':c} for c in rows[0]],data=rows,
        style_table={'overflowX':'auto'},style_header={'backgroundColor':'#eaf0f6','fontWeight':'bold'},
        style_cell={'padding':'10px','textAlign':'left','whiteSpace':'pre-wrap','height':'auto','minWidth':'70px','maxWidth':'340px','fontFamily':'Arial','fontSize':'13px'},page_size=10)


def pre(value): return html.Pre(value,style=TEXT)


def err(message): return html.P(message,style={'color':'#a11d2c','whiteSpace':'pre-wrap'})


def agent_view(row):
    if not row: return html.P('Виконай запит у завданні 4.')
    return html.Div([html.H4('Планувальник — план / підзадачі'),html.Ol([html.Li(x) for x in row['plan']]),
        html.H4('Виконавець — чернетка'),pre(core.final_text(row['draft'])),html.H4('Перевіряльник'),pre(core.review_text(row)),
        html.H4('Фінальний результат'),pre(core.final_text(row['final'])),
        html.P(f"Спроб виклику LLM: {row['calls']}; час: {row['seconds']} с."),
        *([err(row['error'])] if row['error'] else [])])


def tests_view(rows,label='Фактичні результати Gemini'):
    rows = rows or []
    passed=sum(r['assessment']['passed'] and not r['error'] for r in rows)
    failed=sum(not r['assessment']['passed'] and not r['error'] for r in rows)
    errors=sum(bool(r['error']) for r in rows)
    y=[passed,failed,errors,max(0,3-len(rows))]
    fig=go.Figure(go.Bar(x=['Пройдено','Потребує перевірки','Помилка','Не запущено'],y=y,text=y,textposition='outside',marker_color=['#459a73','#d9a047','#bd6060','#a7b4c5']))
    fig.update_layout(template='plotly_white',title='Результати тестування',height=300,yaxis=dict(range=[0,4],dtick=1),margin=dict(l=30,r=20,t=55,b=45))
    return [html.P(label),html.P(f'Пройдено {passed}/3; записано {len(rows)}/3. Оцінка за структурою та ключовими поняттями; потрібна ручна перевірка точності.'),table(core.test_table(rows)),dcc.Graph(figure=fig)]


def comparison_view(data):
    if not data: return html.P('Порівняння ще не виконано.')
    single,multi=data['single'],data['multi']
    fig=go.Figure(go.Bar(x=['Один агент','Три агенти'],y=[single['seconds'],multi['seconds']],text=[single['seconds'],multi['seconds']],textposition='outside',marker_color=['#7899bd','#459a73']))
    fig.update_layout(template='plotly_white',title='Фактичний час виконання, с',height=300,margin=dict(l=40,r=20,t=55,b=40),yaxis=dict(rangemode='tozero'))
    return [html.P('Однаковий текст та однакова модель Gemini.'),pre(data['query']),table(core.comparison_table(data)),
        html.H4('Фінальна відповідь одного агента'),pre(core.final_text(single['final'])),html.H4('Фінальна відповідь мультиагентної системи'),pre(core.final_text(multi['final'])),
        dcc.Graph(figure=fig),html.P('Декілька агентів не завжди доцільні. Автоматичне покриття понять не гарантує точності; якість обох відповідей потрібно порівняти вручну.')]


def mcp_view(row):
    if not row: return html.P('Демонстрацію ще не виконано.')
    return [html.P(row['mode']),html.H4('Tools (tools/list)'),pre(core.jd(row['tools'])),html.H4('Resources (resources/list та resources/read)'),pre(core.jd(row['resource'])),
        html.H4('Виклик (tools/call)'),pre(core.jd(row['call'])),html.H4('Фактичний результат MCP Server'),pre(core.jd(row['result'])),
        html.H4('Відповідь Gemini'),dcc.Markdown(row['answer'] or 'LLM не використовувалася або не завершила відповідь.'),
        html.P(f"Спроб LLM: {row['calls']}; час: {row['seconds']} с."),*([err(row['error'])] if row['error'] else []),
        html.Details([html.Summary('Реальні JSON-RPC повідомлення (Client ↔ Server)'),pre(core.jd(row['trace']))])]


LOCK=threading.Lock()
STATE={'busy':False,'stage':'Готово до запуску','error':None,'manual':None,'tests':[], 'comparison':None,'mcp':None,'revision':0}


def change(**updates):
    with LOCK:
        STATE.update(updates)
        STATE['revision']+=1


def snapshot():
    with LOCK: return deepcopy(STATE)


def worker(kind,query=None,expression=None):
    try:
        if kind=='run-agent':
            row=core.run_multi(query,progress=lambda s:change(stage='Завдання 4 — '+s))
            core.save_json('gemini_manual.json',row); change(manual=row)
        elif kind=='run-tests':
            rows=[]; change(tests=[])
            for case in core.TEST_CASES:
                row=core.run_case(case,progress=lambda s:change(stage=f"Завдання 5 — тест {case['id']}/3: {s}"))
                rows.append(row); core.save_json('gemini_tests.json',rows); change(tests=deepcopy(rows)); core.write_report()
        elif kind=='run-compare':
            data=core.compare(progress=lambda s:change(stage='Завдання 6 — '+s))
            core.save_json('gemini_comparison.json',data); change(comparison=data)
        elif kind in ('run-mcp','run-local-mcp'):
            local=kind=='run-local-mcp'
            row=core.run_mcp(expression if local else query,tool_only=local,progress=lambda s:change(stage='Завдання 8 — '+s))
            core.save_json('local_mcp.json' if local else 'gemini_mcp.json',row); change(mcp=row)
        core.write_report()
        change(stage='Виконання завершено. Перевір результати нижче.')
    except Exception as e:
        change(error=str(e),stage='Виконання перервано.')
    finally:
        change(busy=False)


app.layout=html.Div(style=PAGE,children=[
    dcc.Interval(id='poll',interval=800,n_intervals=0),dcc.Store(id='revision',data=-1),
    html.H1('Лабораторна робота №8'),html.P('Мультиагентні системи та протокол MCP. Аналіз навчального тексту.'),
    html.P('Gemini: '+core.LLM_MODEL+('; API-ключ вказано.' if (core.API_KEY or os.getenv('GEMINI_API_KEY','')).strip() else '; API-ключ не вказано. MCP без LLM доступний.')),
    html.Div(id='progress',style={'position':'sticky','top':'0','zIndex':5,'background':'#eaf0f6','padding':'12px','borderRadius':'8px','marginBottom':'12px'}),
    section(1,'Вибір задачі','Варіант 3 — аналіз тексту.',[button('Показати задачу','show-task'),html.Div(id='result-1')]),
    section(2,'Проєктування мультиагентної системи','Планувальник, виконавець, перевіряльник.',[button('Показати ролі','show-roles'),html.Div(id='result-2')]),
    section(3,'Побудова схеми взаємодії','Передавання даних між трьома агентами.',[button('Показати схему','show-scheme'),html.Div(id='result-3')]),
    section(4,'Реалізація взаємодії агентів','Введи текст або вибери приклад. Три послідовні запити до Gemini.',[
        dcc.Dropdown(id='example',options=[{'label':c['title'],'value':c['query']} for c in core.TEST_CASES],value=core.TEST_CASES[0]['query']),
        dcc.Textarea(id='query',value=core.TEST_CASES[0]['query'],style=AREA),button('Виконати запит','run-agent'),html.Div(id='result-4')]),
    section(5,'Тестування мультиагентної системи','Три різні навчальні тексти. Кожний результат зберігається одразу.',[
        button('Запустити всі тести Gemini','run-tests'),button('Показати збережені результати','show-tests'),button('Показати локальні тести (без API)','show-local-tests'),html.Div(id='result-5')]),
    section(6,'Порівняння одного та декількох агентів','Однакова задача Python для обох підходів; вимірюється фактичний час.',[
        button('Запустити порівняння','run-compare'),button('Показати збережене порівняння','show-compare'),html.Div(id='result-6')]),
    section(7,'Ознайомлення з MCP','Model Context Protocol — стандартизований доступ до зовнішніх можливостей.',[
        button('Показати архітектуру MCP','show-mcp-info'),html.Div(id='result-7')]),
    section(8,'Демонстрація MCP','Реальний обмін JSON-RPC через stdio з окремим локальним сервером; навчальна підмножина MCP 2025-03-26.',[
        dcc.Textarea(id='mcp-query',value=core.DEFAULT_MCP,style=AREA),button('Запустити Gemini + MCP','run-mcp'),
        html.P('Окремо можна перевірити MCP без API-ключа (це не тест Gemini).'),dcc.Input(id='expression',value='avg(12,18,25,30)',style={'width':'100%','padding':'9px','boxSizing':'border-box'}),
        button('Перевірити MCP без LLM','run-local-mcp'),button('Показати збережений Gemini + MCP','show-mcp'),html.Div(id='result-8')]),
    section(9,'Аналіз','Переваги, недоліки, складність і висновки.',[button('Показати аналіз','show-analysis'),html.Div(id='result-9')]),
    html.P('Звіт: results/RESULTS.md; код: results/CODE.md; локальна перевірка: results/LOCAL_RESULTS.md.',style={'color':'#59687a'})])


@app.callback(Output('result-1','children'),Input('show-task','n_clicks'),prevent_initial_call=True)
def task1(_):
    return html.Ol([html.Li(x) for x in ['Визначити тему тексту','Виділити ключові ідеї','Сформувати короткий висновок','Перевірити результат та виправити неточності']])


@app.callback(Output('result-2','children'),Input('show-roles','n_clicks'),prevent_initial_call=True)
def task2(_): return table(core.ROLES)


@app.callback(Output('result-3','children'),Input('show-scheme','n_clicks'),prevent_initial_call=True)
def task3(_):
    return pre('Користувач (текст)\n        ↓\nПланувальник → план підзадач\n        ↓ текст + план\nВиконавець → чернетка: тема, ідеї, висновок\n        ↓ текст + план + чернетка\nПеревіряльник → оцінка + виправлений аналіз\n        ↓\nФінальний результат користувачу')


@app.callback(Output('query','value'),Input('example','value'),prevent_initial_call=True)
def example(value): return value or ''


JOBS=['run-agent','run-tests','run-compare','run-mcp','run-local-mcp']
SHOWS=['show-tests','show-local-tests','show-compare','show-mcp']


@app.callback(Output('revision','data'),Output('progress','children'),*[Output(k,'disabled') for k in JOBS+SHOWS],
    Output('result-4','children'),Output('result-5','children'),Output('result-6','children'),Output('result-8','children'),
    Input('poll','n_intervals'),*[Input(k,'n_clicks') for k in JOBS+SHOWS],
    State('query','value'),State('mcp-query','value'),State('expression','value'),State('revision','data'))
def control(*args):
    query,mcp_query,expression,revision=args[-4:]
    trigger=ctx.triggered_id
    if trigger in JOBS:
        with LOCK:
            if not STATE['busy']:
                STATE.update(busy=True,stage='Запуск...',error=None,revision=STATE['revision']+1)
                q=mcp_query if trigger=='run-mcp' else query
                threading.Thread(target=worker,args=(trigger,q,expression),daemon=True).start()
    elif trigger in SHOWS and not snapshot()['busy']:
        try:
            if trigger=='show-tests': change(tests=core.load_json('gemini_tests.json',[]),stage='Збережені фактичні тести Gemini')
            elif trigger=='show-local-tests':
                s=snapshot(); return [s['revision'],s['stage'],*[False]*len(JOBS+SHOWS),no_update,tests_view(core.load_json('local_tests.json',[]),'Локальні сценарії з тестовою заміною LLM — НЕ фактичні відповіді Gemini'),no_update,no_update]
            elif trigger=='show-compare': change(comparison=core.load_json('gemini_comparison.json'),stage='Збережене порівняння')
            elif trigger=='show-mcp': change(mcp=core.load_json('gemini_mcp.json'),stage='Збережена демонстрація Gemini + MCP')
        except Exception as e: change(error=str(e))
    s=snapshot()
    if revision==s['revision'] and trigger=='poll': return [no_update]*(2+len(JOBS+SHOWS)+4)
    status=html.Div([html.B(s['stage']),*([err(s['error'])] if s['error'] else [])])
    return [s['revision'],status,*[s['busy']]*len(JOBS+SHOWS),agent_view(s['manual']),tests_view(s['tests']),comparison_view(s['comparison']),mcp_view(s['mcp'])]


@app.callback(Output('result-7','children'),Input('show-mcp-info','n_clicks'),prevent_initial_call=True)
def task7(_):
    return [pre('AI-модель ↔ Host / MCP Client ↔ MCP Server ↔ Calculator\n                                         ↕\n                                Resource: довідка'),table([
        {'Поняття':'MCP','Опис':'Протокол стандартизованої взаємодії з інструментами та ресурсами.'},
        {'Поняття':'MCP Client','Опис':'Підключається до сервера, отримує схеми і надсилає запити.'},
        {'Поняття':'MCP Server','Опис':'Окремий процес, який надає tools та resources.'},
        {'Поняття':'Tool','Опис':'Виконувана функція calculate(expression), повертає число або помилку.'},
        {'Поняття':'Resource','Опис':'Дані для читання: lab8://calculator/help.'}]),html.P('Host передає схему tool моделі, викликає обраний tool через client і повертає фактичний результат моделі. Реалізовано підмножину протоколу 2025-03-26, а не весь стандарт.')]


@app.callback(Output('result-9','children'),Input('show-analysis','n_clicks'),prevent_initial_call=True)
def task9(_):
    rows=core.load_json('gemini_tests.json',[]); comparison=core.load_json('gemini_comparison.json'); mcp=core.load_json('gemini_mcp.json')
    passed=sum(r['assessment']['passed'] and not r['error'] for r in rows)
    return [table(core.APPROACHES),html.P(f'Фактичні тести Gemini: {passed}/3 пройдено; {len(rows)}/3 записано.'),
        html.P('Порівняння: '+('збережено' if comparison else 'не виконано')+'; Gemini + MCP: '+('збережено' if mcp else 'не виконано')+'.'),
        html.P('Обмеження: API, час трьох викликів, можливі помилки планувальника або перевіряльника, обмежені можливості калькулятора. Автоматична оцінка не замінює ручну перевірку.'),
        html.P('Висновок: кілька агентів доцільні для декомпозиції та контролю, але для простих задач дешевший один агент. MCP доповнює обидва підходи стандартним доступом до зовнішніх інструментів.')]


if __name__=='__main__':
    core.write_report()
    app.run(host='127.0.0.1',port=int(os.getenv('LAB8_PORT','8050')),debug=False)
