import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

VERSION = '2025-03-26'


class MCPClient:
    def __init__(self):
        self.process = None
        self.messages = queue.Queue()
        self.trace = []
        self.next_id = 0

    def __enter__(self):
        env = {k: v for k, v in os.environ.items() if k.upper() not in ('GEMINI_API_KEY', 'GOOGLE_API_KEY')}
        self.process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).with_name('mcp_server.py'))],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        text=True, encoding='utf-8', env=env)
        def reader():
            for line in self.process.stdout:
                self.messages.put(line)
            self.messages.put(None)
        threading.Thread(target=reader, daemon=True).start()
        try:
            info = self.request('initialize', {'protocolVersion': VERSION, 'capabilities': {},
                                                'clientInfo': {'name': 'Lab8', 'version': '1.0.0'}})
            if info['protocolVersion'] != VERSION:
                raise RuntimeError('Несумісна версія MCP')
            self.notify('notifications/initialized')
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.process:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=2)
            except (subprocess.TimeoutExpired, OSError):
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()

    def send(self, message):
        self.trace.append({'direction': 'Client → Server', 'message': message})
        self.process.stdin.write(json.dumps(message, ensure_ascii=True) + '\n')
        self.process.stdin.flush()

    def notify(self, method):
        self.send({'jsonrpc': '2.0', 'method': method})

    def request(self, method, params=None):
        self.next_id += 1
        self.send({'jsonrpc': '2.0', 'id': self.next_id, 'method': method, 'params': params or {}})
        try:
            line = self.messages.get(timeout=10)
        except queue.Empty as error:
            raise TimeoutError('MCP Server не відповів за 10 секунд') from error
        if line is None:
            raise RuntimeError('MCP Server завершив роботу')
        response = json.loads(line)
        self.trace.append({'direction': 'Server → Client', 'message': response})
        if response.get('id') != self.next_id or response.get('jsonrpc') != '2.0':
            raise RuntimeError('Некоректна відповідь MCP')
        if 'error' in response:
            raise RuntimeError(response['error']['message'])
        return response['result']

    def tools(self):
        return self.request('tools/list')['tools']

    def resources(self):
        return self.request('resources/list')['resources']

    def read(self, uri):
        return self.request('resources/read', {'uri': uri})

    def call(self, name, arguments):
        return self.request('tools/call', {'name': name, 'arguments': arguments})
