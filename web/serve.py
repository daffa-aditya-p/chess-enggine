from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import json, os, sys, threading, time
from stockfish_bridge import StockfishEngine
os.chdir(Path(__file__).resolve().parent)
stockfish = StockfishEngine()
HISTORY_FILE = Path('benchmark_history.json')
HISTORY_LOCK = threading.Lock()
def load_bench_history():
    with HISTORY_LOCK:
        if not HISTORY_FILE.is_file():
            return []
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding='utf-8'))
            return data if isinstance(data, list) else []
        except Exception:
            return []
def save_bench_entry(entry):
    with HISTORY_LOCK:
        items = []
        if HISTORY_FILE.is_file():
            try:
                data = json.loads(HISTORY_FILE.read_text(encoding='utf-8'))
                if isinstance(data, list):
                    items = data
            except Exception:
                items = []
        rec = dict(entry) if isinstance(entry, dict) else {}
        rec.setdefault('id', f'{int(time.time() * 1000)}-{len(items) + 1}')
        rec.setdefault('timestamp', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        items.insert(0, rec)
        items = items[:500]
        tmp = HISTORY_FILE.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(tmp, HISTORY_FILE)
        return rec, len(items)
def clear_bench_history():
    with HISTORY_LOCK:
        tmp = HISTORY_FILE.with_suffix('.json.tmp')
        tmp.write_text('[]', encoding='utf-8')
        os.replace(tmp, HISTORY_FILE)
class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        if '--isolated' in sys.argv or ('--no-isolation' not in sys.argv and Path('vendor/ort.wasm.min.js').is_file()):
            self.send_header('Cross-Origin-Opener-Policy','same-origin')
            self.send_header('Cross-Origin-Embedder-Policy','require-corp')
        p = urlparse(self.path).path
        if p in ('/', '/index.html', '/app.js', '/engine-worker.js', '/style.css', '/sw.js', '/engine.wasm'):
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
            self.send_header('Pragma', 'no-cache')
        elif p.endswith('.bin') or p.endswith('.json'):
            self.send_header('Cache-Control', 'no-cache, must-revalidate')
        super().end_headers()
    def _send_json(self, code, data):
        body = json.dumps(data).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def _read_json(self):
        n = int(self.headers.get('Content-Length', '0') or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode('utf-8'))
    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/api/stockfish/status':
            return self._send_json(200, stockfish.status())
        if path == '/api/benchmark/history':
            items = load_bench_history()
            return self._send_json(200, {'ok': True, 'items': items, 'total': len(items)})
        return super().do_GET()
    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == '/api/benchmark/history':
                payload = self._read_json()
                item, total = save_bench_entry(payload)
                return self._send_json(200, {'ok': True, 'item': item, 'total': total})
            if path == '/api/benchmark/history/clear':
                clear_bench_history()
                return self._send_json(200, {'ok': True, 'total': 0})
            if path == '/api/stockfish/newgame':
                return self._send_json(200, stockfish.new_game())
            if path == '/api/stockfish/stop':
                return self._send_json(200, stockfish.stop())
            if path == '/api/stockfish/move':
                payload = self._read_json()
                res = stockfish.best_move(
                    fen=payload.get('fen'),
                    moves=payload.get('moves'),
                    start_fen=payload.get('startFen'),
                    elo=payload.get('elo', 1500),
                    limit_strength=payload.get('limitStrength', True),
                    movetime_ms=payload.get('movetime', 500),
                    threads=payload.get('threads', 1),
                )
                return self._send_json(200, res)
            return self._send_json(404, {'ok': False, 'error': 'Endpoint tidak ditemukan'})
        except Exception as err:
            return self._send_json(500, {'ok': False, 'error': str(err)})
if __name__=='__main__':
    print('Open http://localhost:8000 (Ctrl+C to stop)',flush=True)
    ThreadingHTTPServer(('127.0.0.1',8000),Handler).serve_forever()
