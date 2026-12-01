import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core

# Контрольована заміна LLM: перевіряє реальну передачу плану, пам’яті та результатів.
# Відповіді визначені заздалегідь; не використовуються в робочому агенті.
def fixture_llm(prompt, json_mode=False):
    def field(name):
        return json.loads(next(line[len(name):] for line in prompt.splitlines() if line.startswith(name)))
    query = field('ЗАПИТ (дані): ')
    history = field('ІСТОРІЯ (дані): ')
    case = next(c for c in core.TEST_CASES if c['query'] == query)
    i = case['id']
    if i in (5,6):
        assert len(history) == (i-4)*2
        assert '3 заняття' in history[0]['content']
    if i == 6:
        assert history[-1]['tools'][0]['result'] == 135
    steps = {
        1: ['Визначити поняття циклу for','Пояснити призначення циклу'],
        2: ['Визначити вираз','Передати Calculator','Повернути число'],
        3: ['Виділити чотири числа','Знайти суму','Поділити на кількість','Пояснити середнє'],
        4: ['Зберегти відомості про навчання','Підтвердити їх'],
        5: ['Взяти кількість занять з історії','Помножити на тривалість','Повернути хвилини'],
        6: ['Взяти 135 хвилин з історії','Поділити на 60','Повернути години'],
        7: ['Передати вираз Calculator','Перевірити помилку','Пояснити обмеження'],
    }
    expressions = {2:['(18+24)*3'],3:['sum(12,18,25,30)','$1/4'],5:['3*45'],6:['135/60'],7:['10/0']}
    if json_mode:
        return json.dumps({'type':'calculation' if i in expressions else 'learning', 'plan':steps[i],
            'calls':[{'tool':'Calculator','expression': x} for x in expressions.get(i,[])]}, ensure_ascii=False)
    tools = field('РЕЗУЛЬТАТИ ІНСТРУМЕНТІВ (дані): ')
    if i == 1: return 'Цикл for у Python повторює дії для кожного елемента послідовності.'
    if i == 4: return 'Запам’ятав: ти вивчаєш Python і маєш 3 заняття на тиждень.'
    if i == 7: return tools[0]['error'] + '.'
    result = tools[-1]['result']
    if i == 3: return f"Середнє арифметичне: сума {tools[0]['result']} / 4 = {result}."
    if i == 5: return f'Ти навчаєшся {result} хвилин на тиждень.'
    if i == 6: return f'Це {result} години на тиждень.'
    return f'Результат: {result}.'


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(core.calculate('(18+24)*3'),126)
        self.assertEqual(core.calculate('avg(12,18,25,30)'),21.25)
        self.assertEqual(core.calculate('min(4,3)+max(5,6)'),9)
    def test_division_zero(self):
        with self.assertRaisesRegex(ValueError,'нуль'): core.calculate('10/0')
    def test_unsafe(self):
        for expr in ('__import__("os")','(1).__class__','[1,2]','True','2**1000'):
            with self.subTest(expr=expr), self.assertRaises(ValueError): core.calculate(expr)
    def test_chained_calls(self):
        rows=core.execute_calls([{'expression':'sum(12,18,25,30)'},{'expression':'$1/4'}])
        self.assertEqual(rows[-1]['result'],21.25)
    def test_missing_reference(self):
        self.assertIsNotNone(core.execute_calls([{'expression':'$1/4'}])[0]['error'])


class AgentTests(unittest.TestCase):
    def test_invalid_plan(self):
        with self.assertRaises(ValueError): core.parse_plan('{"plan":["x"],"calls":[{"tool":"Shell","expression":"x"}]}')
    def test_empty_query(self):
        with self.assertRaises(ValueError): core.run_agent(' ',llm=fixture_llm)
    def test_full_suite(self):
        rows=core.run_suite(llm=fixture_llm,save=False)
        self.assertEqual(len(rows),7)
        self.assertTrue(all(r['passed'] for r in rows),rows)
        self.assertEqual([r['memory_before'] for r in rows[3:6]],[0,2,4])
    def test_memory_limit(self):
        history=[{'role':'user','content':str(i)} for i in range(30)]
        self.assertEqual(len(json.loads(core.format_memory(history))),20)
        self.assertEqual(json.loads(core.format_memory(history))[0]['content'],'10')


class RetryTests(unittest.TestCase):
    def test_504_then_success(self):
        from unittest.mock import Mock
        operation = Mock(side_effect=[RuntimeError('504 DEADLINE_EXCEEDED'), 'OK'])
        sleep = Mock()
        self.assertEqual(core.retry_api(operation, sleep=sleep), 'OK')
        self.assertEqual(operation.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_504_exhausted(self):
        from unittest.mock import Mock, call
        operation = Mock(side_effect=RuntimeError('504 DEADLINE_EXCEEDED'))
        sleep = Mock()
        with self.assertRaisesRegex(RuntimeError, '504'):
            core.retry_api(operation, sleep=sleep)
        self.assertEqual(operation.call_count, 3)
        self.assertEqual(sleep.call_args_list, [call(2), call(4)])

    def test_invalid_key_no_retry(self):
        from unittest.mock import Mock
        operation = Mock(side_effect=RuntimeError('403 PERMISSION_DENIED'))
        sleep = Mock()
        with self.assertRaisesRegex(RuntimeError, '403'):
            core.retry_api(operation, sleep=sleep)
        operation.assert_called_once()
        sleep.assert_not_called()

    def test_failed_answer_preserves_memory(self):
        history = [{'role': 'user', 'content': 'Я вивчаю Python'}]
        original = list(history)
        def llm(prompt, json_mode=False):
            if json_mode:
                return '{"type":"calculation","plan":["Обчислити"],"calls":[{"tool":"Calculator","expression":"3*45"}]}'
            raise RuntimeError('504 DEADLINE_EXCEEDED')
        with self.assertRaisesRegex(RuntimeError, 'Етап формування відповіді'):
            core.run_agent('Скільки хвилин?', history, llm)
        self.assertEqual(history, original)


if __name__ == '__main__':
    unittest.main()
