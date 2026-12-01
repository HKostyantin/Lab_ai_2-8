import json
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core
from mcp_client import MCPClient

FIXTURES = [
    {'topic':'Списки й кортежі Python','ideas':['Список змінюваний: можна додавати та видаляти елементи.','Кортеж незмінюваний, підходить для сталого набору.'],'conclusion':'Вибір залежить від потреби змінювати дані.'},
    {'topic':'RAG','ideas':['Пошук релевантних фрагментів у документах.','Фрагменти передаються LLM як контекст.','Якщо інформації немає, не можна вигадувати факти.'],'conclusion':'RAG поєднує пошук і генерацію.'},
    {'topic':'TCP і UDP','ideas':['TCP забезпечує надійну доставку й відновлює втрачені пакети.','UDP не гарантує доставку, має менші витрати й використовується для голосового зв’язку.'],'conclusion':'Вибір залежить від надійності або швидкості.'}]
PLAN=['Визначити тему тексту','Виділити ключові ідеї','Сформувати висновок']


def fixture_llm(case, captured=None):
    final=FIXTURES[case['id']-1]
    def llm(prompt,role):
        if captured is not None: captured.append((role,prompt))
        if role=='planner': return json.dumps({'plan':PLAN},ensure_ascii=False)
        if role in ('executor','single'): return json.dumps(final,ensure_ascii=False)
        if role=='reviewer': return json.dumps({'verdict':'коректно','issues':[],'final':final},ensure_ascii=False)
        if role=='mcp_choose': return '{"name":"calculate","arguments":{"expression":"avg(12,18,25,30)"}}'
        if role=='mcp_answer': return 'Середнє арифметичне: 21.25.'
        raise AssertionError(role)
    return llm


class CoreTests(unittest.TestCase):
    def test_three_cases(self):
        for case in core.TEST_CASES:
            with self.subTest(case=case['id']):
                r=core.run_case(case,fixture_llm(case)); self.assertIsNone(r['error']); self.assertTrue(r['assessment']['passed']); self.assertEqual(r['calls'],3)
    def test_data_flow(self):
        captured=[]; case=core.TEST_CASES[0]
        r=core.run_multi(case['query'],fixture_llm(case,captured))
        self.assertEqual([a for a,b in captured],['planner','executor','reviewer']); self.assertIn(PLAN[0],captured[1][1]); self.assertIn(r['draft']['topic'],captured[2][1]); self.assertIn(case['query'],captured[2][1])
    def test_review_corrects(self):
        case=core.TEST_CASES[0]; normal=fixture_llm(case)
        def llm(prompt,role):
            if role=='executor': return json.dumps({'topic':'Помилкова тема','ideas':['Ідея 1','Ідея 2'],'conclusion':'Неточний висновок'},ensure_ascii=False)
            if role=='reviewer': return json.dumps({'verdict':'виправлено','issues':['Тема не відповідає тексту'],'final':FIXTURES[0]},ensure_ascii=False)
            return normal(prompt,role)
        r=core.run_multi(case['query'],llm); self.assertEqual(r['review']['verdict'],'виправлено'); self.assertNotEqual(r['draft'],r['final'])
    def test_api_error_preserves_plan(self):
        case=core.TEST_CASES[0]; normal=fixture_llm(case)
        def llm(prompt,role):
            if role=='executor': raise TimeoutError('504 DEADLINE_EXCEEDED')
            return normal(prompt,role)
        r=core.run_multi(case['query'],llm); self.assertIn('Виконавець',r['error']); self.assertEqual(r['plan'],PLAN); self.assertIsNone(r['final']); self.assertEqual(r['calls'],2)
    def test_invalid_json(self):
        r=core.run_multi('Текст',lambda prompt,role:'не JSON'); self.assertIn('Планувальник',r['error']); self.assertEqual(r['calls'],1)
    def test_fenced_json(self): self.assertEqual(core.parse_json('```json\n{"x":1}\n```'),{'x':1})
    def test_empty_input(self):
        with self.assertRaises(ValueError): core.run_multi('')
    def test_compare(self):
        d=core.compare(fixture_llm(core.TEST_CASES[0])); self.assertEqual(d['single']['calls'],1); self.assertEqual(d['multi']['calls'],3); self.assertTrue(d['single']['assessment']['passed']); self.assertEqual(d['single']['query'],d['multi']['query'])
    def test_mcp_real_process(self):
        with MCPClient() as client:
            self.assertEqual(client.tools()[0]['name'],'calculate'); self.assertIn('Ділення',client.read(client.resources()[0]['uri'])['contents'][0]['text']); self.assertEqual(client.call('calculate',{'expression':'avg(12,18,25,30)'})['content'][0]['text'],'21.25')
            self.assertTrue(client.call('calculate',{'expression':'10/0'})['isError']); self.assertTrue(client.call('calculate',{'expression':'__import__("os")'})['isError']); self.assertGreater(len(client.trace),10)
    def test_mcp_local(self):
        r=core.run_mcp('3*45',tool_only=True); self.assertIsNone(r['error']); self.assertEqual(r['result']['content'][0]['text'],'135'); self.assertEqual(r['calls'],0)
    def test_mcp_with_fixture_llm(self):
        captured=[]; r=core.run_mcp(llm=fixture_llm(core.TEST_CASES[0],captured)); self.assertIsNone(r['error']); self.assertEqual(r['result']['content'][0]['text'],'21.25'); self.assertEqual(r['calls'],2); self.assertIn('21.25',captured[-1][1]); self.assertIn('inputSchema',captured[0][1])
    def test_mcp_unavailable_tool(self):
        r=core.run_mcp('Що таке TCP?',llm=lambda p,r:'{"name":"none","reason":"не арифметика"}'); self.assertIn('Інструмент не обрано',r['error']); self.assertIsNone(r['result'])
    def test_assess_missing_ideas(self):
        r=core.assess({'topic':'Python','ideas':['Ідея 1','Ідея 2'],'conclusion':'Немає'},core.TEST_CASES[0]); self.assertFalse(r['passed'])

if __name__=='__main__': unittest.main(verbosity=2)
