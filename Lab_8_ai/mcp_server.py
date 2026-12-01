import json
import sys
from calculator import calculate

VERSION = '2025-03-26'
TOOL = {'name': 'calculate', 'description': 'Безпечно обчислює арифметичний вираз: + - * / **, avg, sum, min, max.',
        'inputSchema': {'type': 'object', 'properties': {'expression': {'type': 'string'}},
                        'required': ['expression'], 'additionalProperties': False}}
RESOURCE = {'uri': 'lab8://calculator/help', 'name': 'Calculator help', 'mimeType': 'text/plain',
            'description': 'Довідка з використання Calculator'}
HELP = 'Calculator: +, -, *, /, **, %, //; avg(1,2), sum(1,2), min(1,2), max(1,2). Ділення на нуль заборонено.'


def handle(request):
    method = request.get('method')
    params = request.get('params', {})
    if method == 'initialize':
        return {'protocolVersion': VERSION, 'capabilities': {'tools': {}, 'resources': {}},
                'serverInfo': {'name': 'Lab8 Calculator', 'version': '1.0.0'}}
    if method == 'ping':
        return {}
    if method == 'tools/list':
        return {'tools': [TOOL]}
    if method == 'resources/list':
        return {'resources': [RESOURCE]}
    if method == 'resources/read':
        if params.get('uri') != RESOURCE['uri']:
            raise ValueError('Невідомий ресурс')
        return {'contents': [{'uri': RESOURCE['uri'], 'mimeType': 'text/plain', 'text': HELP}]}
    if method == 'tools/call':
        if params.get('name') != TOOL['name']:
            raise ValueError('Невідомий інструмент')
        try:
            arguments = params.get('arguments', {})
            if set(arguments) != {'expression'}:
                raise ValueError('Потрібен тільки параметр expression')
            value = calculate(arguments['expression'])
            return {'content': [{'type': 'text', 'text': str(value)}], 'isError': False}
        except (ValueError, SyntaxError, TypeError, OverflowError) as error:
            return {'content': [{'type': 'text', 'text': str(error)}], 'isError': True}
    raise LookupError('Method not found')


def serve():
    initialized = False
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or request.get('jsonrpc') != '2.0':
                raise ValueError('Invalid JSON-RPC request')
            request_id = request.get('id')
            if 'id' not in request:
                if request.get('method') == 'notifications/initialized':
                    initialized = True
                continue
            if not initialized and request.get('method') not in ('initialize', 'ping'):
                raise ValueError('Initialize first')
            result = handle(request)
            response = {'jsonrpc': '2.0', 'id': request_id, 'result': result}
        except (ValueError, TypeError, AttributeError, LookupError) as error:
            response = {'jsonrpc': '2.0', 'id': request_id, 'error': {
                'code': -32601 if isinstance(error, LookupError) else -32602, 'message': str(error)}}
        print(json.dumps(response, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    serve()
