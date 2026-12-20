import atexit
import os
import re
import shutil
import subprocess
import threading
import time

MOVE_RE = re.compile(r'^[a-h][1-8][a-h][1-8][nbrq]?$')
DEFAULT_START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'


def find_stockfish():
    candidates = [
        os.environ.get('STOCKFISH_PATH', '').strip(),
        shutil.which('stockfish') or '',
        '/data/data/com.termux/files/usr/bin/stockfish',
        '/usr/games/stockfish',
        '/usr/bin/stockfish',
        '/usr/local/bin/stockfish',
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


class StockfishEngine:
    def __init__(self):
        self.path = find_stockfish()
        self.engine_name = 'Stockfish'
        self.min_elo = 1320
        self.max_elo = 3190
        self.proc = None
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._searching = False
        self._last_limit_strength = None
        self._last_elo = None
        self._last_threads = None
        atexit.register(self.close)

    def _write(self, cmd):
        with self._io_lock:
            if self.proc and self.proc.poll() is None and self.proc.stdin:
                self.proc.stdin.write(cmd + '\n')
                self.proc.stdin.flush()

    def _ensure_started(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.path = find_stockfish()
        if not self.path:
            raise RuntimeError('Binary stockfish tidak ditemukan. Pastikan sudah install via pkg install stockfish.')
        self.proc = subprocess.Popen(
            [self.path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._last_limit_strength = None
        self._last_elo = None
        self._last_threads = None
        self._write('uci')
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError('Stockfish berhenti saat inisialisasi UCI.')
            s = line.strip()
            if s.startswith('id name '):
                self.engine_name = s[8:].strip()
            elif s.startswith('option name UCI_Elo '):
                m_min = re.search(r'\bmin\s+(\d+)', s)
                m_max = re.search(r'\bmax\s+(\d+)', s)
                if m_min:
                    self.min_elo = int(m_min.group(1))
                if m_max:
                    self.max_elo = int(m_max.group(1))
            elif s == 'uciok':
                break
        self._wait_ready()

    def _wait_ready(self):
        self._write('isready')
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError('Stockfish berhenti saat menunggu readyok.')
            if line.strip() == 'readyok':
                return

    def status(self):
        with self._lock:
            self.path = find_stockfish()
            if not self.path:
                return {
                    'available': False,
                    'engine_name': None,
                    'path': None,
                    'min_elo': self.min_elo,
                    'max_elo': self.max_elo,
                    'error': 'Stockfish tidak ditemukan di PATH.',
                }
            try:
                self._ensure_started()
                return {
                    'available': True,
                    'engine_name': self.engine_name,
                    'path': self.path,
                    'min_elo': self.min_elo,
                    'max_elo': self.max_elo,
                }
            except Exception as err:
                self._kill_locked()
                return {
                    'available': False,
                    'engine_name': None,
                    'path': self.path,
                    'min_elo': self.min_elo,
                    'max_elo': self.max_elo,
                    'error': str(err),
                }

    def new_game(self):
        with self._lock:
            self._ensure_started()
            self._write('ucinewgame')
            self._wait_ready()
            return {'ok': True, 'engine_name': self.engine_name}

    def stop(self):
        if self._searching:
            try:
                self._write('stop')
            except Exception:
                pass
        return {'ok': True}

    def best_move(self, fen=None, moves=None, start_fen=None, elo=1500, limit_strength=True, movetime_ms=500, threads=1):
        with self._lock:
            self._ensure_started()
            limit = bool(limit_strength)
            clamped_elo = max(self.min_elo, min(self.max_elo, int(elo)))
            clamped_ms = max(50, min(30000, int(movetime_ms)))
            clamped_threads = max(1, min(4, int(threads)))

            if self._last_threads != clamped_threads:
                self._write(f'setoption name Threads value {clamped_threads}')
                self._last_threads = clamped_threads

            if self._last_limit_strength != limit:
                self._write(f'setoption name UCI_LimitStrength value {"true" if limit else "false"}')
                if not limit:
                    self._write('setoption name Skill Level value 20')
                self._last_limit_strength = limit
                self._last_elo = None

            if limit and self._last_elo != clamped_elo:
                self._write(f'setoption name UCI_Elo value {clamped_elo}')
                self._last_elo = clamped_elo

            self._wait_ready()

            clean_moves = []
            if isinstance(moves, list):
                for m in moves:
                    if isinstance(m, str) and MOVE_RE.match(m.strip()):
                        clean_moves.append(m.strip())

            sfen = (start_fen or '').strip()
            if clean_moves and (not sfen or sfen == DEFAULT_START_FEN):
                pos_cmd = 'position startpos moves ' + ' '.join(clean_moves)
            elif clean_moves and sfen:
                pos_cmd = f'position fen {sfen} moves ' + ' '.join(clean_moves)
            elif fen and isinstance(fen, str) and fen.strip():
                pos_cmd = f'position fen {fen.strip()}'
            else:
                pos_cmd = 'position startpos'

            self._write(pos_cmd)

            t0 = time.monotonic()
            self._searching = True
            info = {
                'depth': 0,
                'seldepth': 0,
                'score_cp': None,
                'score_mate': None,
                'nodes': 0,
                'nps': 0,
                'time_ms': 0,
                'pv': '',
            }
            best = None
            ponder = None
            try:
                self._write(f'go movetime {clamped_ms}')
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        raise RuntimeError('Stockfish berhenti saat mencari langkah.')
                    s = line.strip()
                    if s.startswith('info '):
                        self._parse_info(s, info)
                    elif s.startswith('bestmove '):
                        parts = s.split()
                        if len(parts) >= 2 and parts[1] != '(none)' and parts[1] != '0000':
                            best = parts[1]
                        if len(parts) >= 4 and parts[2] == 'ponder':
                            ponder = parts[3]
                        break
            except Exception:
                self._kill_locked()
                raise
            finally:
                self._searching = False

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if not info['time_ms']:
                info['time_ms'] = elapsed_ms

            return {
                'ok': True,
                'bestmove': best,
                'ponder': ponder,
                'engine_name': self.engine_name,
                'limit_strength': limit,
                'elo': clamped_elo if limit else None,
                **info,
            }

    @staticmethod
    def _parse_info(line, info):
        tokens = line.split()
        i = 1
        n = len(tokens)
        while i < n:
            tok = tokens[i]
            if tok == 'depth' and i + 1 < n:
                try:
                    info['depth'] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == 'seldepth' and i + 1 < n:
                try:
                    info['seldepth'] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == 'score' and i + 2 < n:
                kind = tokens[i + 1]
                try:
                    val = int(tokens[i + 2])
                    if kind == 'cp':
                        info['score_cp'] = val
                        info['score_mate'] = None
                    elif kind == 'mate':
                        info['score_mate'] = val
                        info['score_cp'] = None
                except ValueError:
                    pass
                i += 3
            elif tok == 'nodes' and i + 1 < n:
                try:
                    info['nodes'] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == 'nps' and i + 1 < n:
                try:
                    info['nps'] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == 'time' and i + 1 < n:
                try:
                    info['time_ms'] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == 'pv':
                info['pv'] = ' '.join(tokens[i + 1:i + 9])
                break
            else:
                i += 1

    def _kill_locked(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
            self.proc = None

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self._write('quit')
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
