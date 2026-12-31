"""Minimal newline-delimited JSON-RPC client for `photocraft-cli mcp` (stdio)."""
import json, subprocess
CLI = r'D:\apps\art\PhotoCraft\photocraft-cli.exe'


class Mcp:
    def __init__(self, read_root, write_root, extra=('--headless', '--no-gpu')):   # --headless is REQUIRED since 0.24.x: when the PhotoCraft window is open and the person allowed agents, `mcp` talks to that window and ignores our roots (2026-12-09: every call failed with NotFound)
        self.p = subprocess.Popen([CLI, 'mcp', '--automation-read-root', read_root, '--automation-write-root', write_root, *extra], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8', bufsize=1)
        self.i = 0
        self.rpc('initialize', dict(protocolVersion='2025-06-18', capabilities={}, clientInfo=dict(name='t12b', version='0')))
        self.p.stdin.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n'); self.p.stdin.flush()

    def rpc(self, method, params):
        self.i += 1; self.p.stdin.write(json.dumps(dict(jsonrpc='2.0', id=self.i, method=method, params=params)) + '\n'); self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line: raise RuntimeError('mcp closed')
            o = json.loads(line)
            if o.get('id') == self.i: return o

    def tool(self, name, args=None):
        r = self.rpc('tools/call', dict(name=name, arguments=args or {}))
        if 'error' in r: return False, json.dumps(r['error'])
        res = r['result']; txt = '\n'.join(c.get('text', '') for c in res.get('content', []) if c.get('type') == 'text')
        return not res.get('isError'), txt

    def close(self):
        try: self.p.stdin.close(); self.p.wait(5)
        except Exception: self.p.kill()
