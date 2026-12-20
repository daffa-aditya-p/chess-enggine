#!/data/data/com.termux/files/usr/bin/env python3
"""Parallel 100-game match: Stockfish Full Strength (250ms) vs Knight-NNUE v2.0 (250ms)."""
import argparse
import concurrent.futures
import json
import math
import queue
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

BASE = Path("/data/data/com.termux/files/home/knight-nnue")
SF_BIN = "/data/data/com.termux/files/usr/bin/stockfish"
KNIGHT_BIN = str(BASE / "knight-uci")
EVAL_FILE = str(BASE / "results" / "knight-nnue-v2.bin")
OUT_JSONL = BASE / "results" / "match_sf_full_vs_knight_v2_250ms_100g.jsonl"
OUT_SUMMARY = BASE / "results" / "match_sf_full_vs_knight_v2_250ms_100g_summary.json"

MOVETIME_MS = 250
MAX_PLIES = 220
WORKERS = 6

# 50 balanced, diverse opening lines (each played twice swapping colors => 100 games)
OPENINGS = [
    ("Italian Game", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5"),
    ("Two Knights", "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"),
    ("Ruy Lopez Morphy", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6"),
    ("Ruy Lopez Berlin", "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6"),
    ("Ruy Lopez Closed", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6"),
    ("Scotch Game", "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4"),
    ("Petrov Defense", "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6"),
    ("Four Knights", "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6"),
    ("Vienna Game", "e2e4 e7e5 b1c3 g8f6 f1c4 f8c5"),
    ("King's Gambit Declined", "e2e4 e7e5 f2f4 f8c5 g1f3 d7d6"),
    ("Philidor Defense", "e2e4 e7e5 g1f3 d7d6 d2d4 g8f6"),
    ("Sicilian Najdorf", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6"),
    ("Sicilian Dragon", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g7g6"),
    ("Sicilian Classical", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 b8c6"),
    ("Sicilian Sveshnikov", "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6"),
    ("Sicilian Taimanov", "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6"),
    ("Sicilian Kan", "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6"),
    ("Sicilian Alapin", "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5"),
    ("Sicilian Rossolimo", "e2e4 c7c5 g1f3 b8c6 f1b5 g7g6"),
    ("Sicilian Moscow", "e2e4 c7c5 g1f3 d7d6 f1b5 c8d7"),
    ("French Advance", "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5"),
    ("French Classical", "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6"),
    ("French Winawer", "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4"),
    ("French Tarrasch", "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6"),
    ("Caro-Kann Classical", "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4"),
    ("Caro-Kann Advance", "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5"),
    ("Caro-Kann Exchange", "e2e4 c7c6 d2d4 d7d5 e4d5 c6d5"),
    ("Scandinavian", "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5"),
    ("Pirc Defense", "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6"),
    ("Alekhine Defense", "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6"),
    ("QGD Orthodox", "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6"),
    ("QGD Tartakower", "d2d4 d7d5 c2c4 e7e6 g1f3 g8f6 b1c3 f8e7"),
    ("QGD Exchange", "d2d4 d7d5 c2c4 e7e6 c4d5 e6d5 b1c3 g8f6"),
    ("QGA", "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6"),
    ("Slav Defense", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6"),
    ("Semi-Slav", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6"),
    ("Nimzo-Indian", "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4"),
    ("Queen's Indian", "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6"),
    ("Bogo-Indian", "d2d4 g8f6 c2c4 e7e6 g1f3 f8b4"),
    ("King's Indian", "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7"),
    ("Grunfeld Defense", "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5"),
    ("Benoni Modern", "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6"),
    ("Dutch Defense", "d2d4 f7f5 c2c4 g8f6 g1f3 e7e6"),
    ("London System", "d2d4 d7d5 c1f4 g8f6 e2e3 c7c5"),
    ("Catalan", "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5"),
    ("English Four Knights", "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6"),
    ("English Symmetrical", "c2c4 c7c5 b1c3 b8c6 g1f3 g8f6"),
    ("Reti Opening", "g1f3 d7d5 c2c4 e7e6 g2g3 g8f6"),
    ("Bird Opening", "f2f4 d7d5 g1f3 g8f6 e2e3 g7g6"),
    ("Torre Attack", "d2d4 g8f6 g1f3 e7e6 c1g5 d7d5"),
]


class UCIEngine:
    def __init__(self, cmd, options=None):
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.wait_for("uciok")
        for k, v in (options or {}).items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.wait_for("readyok")

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def readline(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Engine process exited unexpectedly")
        return line.strip()

    def wait_for(self, token):
        lines = []
        while True:
            ln = self.readline()
            lines.append(ln)
            if ln == token:
                return lines

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        self.wait_for("readyok")

    def board_info(self, moves):
        if moves:
            self.send("position startpos moves " + " ".join(moves))
        else:
            self.send("position startpos")
        self.send("d")
        key = None
        halfmove = 0
        checkers = ""
        fen = ""
        while True:
            ln = self.readline()
            if ln.startswith("Fen:"):
                fen = ln[4:].strip()
                parts = fen.split()
                if len(parts) >= 5:
                    try:
                        halfmove = int(parts[4])
                    except ValueError:
                        halfmove = 0
            elif ln.startswith("Key:"):
                key = ln[4:].strip()
            elif ln.startswith("Checkers:"):
                checkers = ln[9:].strip()
                break
        return fen, key, halfmove, checkers

    def go_movetime(self, moves, movetime_ms):
        if moves:
            self.send("position startpos moves " + " ".join(moves))
        else:
            self.send("position startpos")
        self.send(f"go movetime {movetime_ms}")
        depth = 0
        score_cp = None
        score_mate = None
        while True:
            ln = self.readline()
            if ln.startswith("info "):
                m_d = re.search(r"\bdepth (\d+)", ln)
                if m_d:
                    depth = int(m_d.group(1))
                m_cp = re.search(r"\bscore cp (-?\d+)", ln)
                if m_cp:
                    score_cp = int(m_cp.group(1))
                    score_mate = None
                m_m = re.search(r"\bscore mate (-?\d+)", ln)
                if m_m:
                    score_mate = int(m_m.group(1))
                    score_cp = None
            elif ln.startswith("bestmove "):
                mv = ln.split()[1]
                return mv, depth, score_cp, score_mate

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def elo_diff(score):
    if score <= 0.0:
        return None
    if score >= 1.0:
        return None
    return round(-400.0 * math.log10(1.0 / score - 1.0), 1)


def play_one(sf, kn, game_idx, opening_name, opening_moves, knight_color, kn_ms=MOVETIME_MS, sf_ms=MOVETIME_MS):
    sf.new_game()
    kn.new_game()
    moves = opening_moves.split()
    keys = Counter()
    depths_kn = []
    depths_sf = []

    t0 = time.monotonic()
    fen, key, halfmove, checkers = sf.board_info(moves)
    if key:
        keys[key] += 1

    outcome = "draw"  # from Knight's perspective: win / draw / loss
    reason = "ply_cap"
    opening_plies = len(moves)

    while len(moves) - opening_plies < MAX_PLIES:
        side_to_move = "w" if (len(moves) % 2 == 0) else "b"
        is_knight = side_to_move == knight_color
        eng = kn if is_knight else sf
        mt = kn_ms if is_knight else sf_ms
        mv, depth, cp, mate = eng.go_movetime(moves, mt)
        if depth > 0:
            (depths_kn if is_knight else depths_sf).append(depth)

        if mv in ("(none)", "0000", "null"):
            fen, key, halfmove, checkers = sf.board_info(moves)
            if checkers:
                outcome = "loss" if is_knight else "win"
                reason = "checkmate"
            else:
                outcome = "draw"
                reason = "stalemate"
            break

        moves.append(mv)
        fen, key, halfmove, checkers = sf.board_info(moves)
        if key:
            keys[key] += 1
            if keys[key] >= 3:
                outcome = "draw"
                reason = "threefold"
                break
        if halfmove >= 100:
            outcome = "draw"
            reason = "fifty_move"
            break
    else:
        # Check if last position is actually mate/stalemate just in case
        fen, key, halfmove, checkers = sf.board_info(moves)
        outcome = "draw"
        reason = "ply_cap"

    dt = round(time.monotonic() - t0, 2)
    return {
        "game": game_idx,
        "opening": opening_name,
        "knight_color": knight_color,
        "outcome_knight": outcome,
        "reason": reason,
        "plies_total": len(moves),
        "plies_played": len(moves) - opening_plies,
        "avg_depth_knight": round(sum(depths_kn) / len(depths_kn), 2) if depths_kn else 0.0,
        "avg_depth_sf": round(sum(depths_sf) / len(depths_sf), 2) if depths_sf else 0.0,
        "duration_s": dt,
        "final_fen": fen,
        "moves": moves,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn-ms", type=int, default=MOVETIME_MS)
    ap.add_argument("--sf-ms", type=int, default=MOVETIME_MS)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    kn_ms = args.kn_ms
    sf_ms = args.sf_ms
    workers = args.workers
    hash_mb = str(args.hash)
    if args.tag:
        out_jsonl = BASE / "results" / f"{args.tag}.jsonl"
        out_summary = BASE / "results" / f"{args.tag}_summary.json"
    elif kn_ms == MOVETIME_MS and sf_ms == MOVETIME_MS:
        out_jsonl = OUT_JSONL
        out_summary = OUT_SUMMARY
    else:
        tag = f"match_sf_full_{sf_ms}ms_vs_knight_v2_{kn_ms}ms_100g"
        out_jsonl = BASE / "results" / f"{tag}.jsonl"
        out_summary = BASE / "results" / f"{tag}_summary.json"

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tasks = []
    idx = 1
    for name, line in OPENINGS:
        tasks.append((idx, name, line, "w"))
        idx += 1
        tasks.append((idx, name, line, "b"))
        idx += 1
    assert len(tasks) == 100

    # Resume support: skip already completed game indices
    done = {}
    if out_jsonl.is_file():
        for raw in out_jsonl.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                try:
                    rec = json.loads(raw)
                    done[rec["game"]] = rec
                except Exception:
                    pass

    pending = [t for t in tasks if t[0] not in done]
    print(
        f"Match: SF19 Full Strength ({sf_ms}ms) vs Knight-NNUE v2.0 ({kn_ms}ms) | "
        f"total={len(tasks)} done={len(done)} pending={len(pending)} workers={workers} hash={hash_mb}MB",
        flush=True,
    )

    if pending:
        task_q = queue.Queue()
        for t in pending:
            task_q.put(t)
        lock = threading.Lock()
        t_start = time.monotonic()

        def worker(wid):
            sf = UCIEngine(
                [SF_BIN],
                {"Threads": "1", "Hash": hash_mb, "UCI_LimitStrength": "false"},
            )
            kn = UCIEngine(
                [KNIGHT_BIN],
                {"Hash": hash_mb, "EvalFile": EVAL_FILE, "UCI_LimitStrength": "false"},
            )
            try:
                while True:
                    try:
                        game_idx, name, line, kcol = task_q.get_nowait()
                    except queue.Empty:
                        break
                    rec = play_one(sf, kn, game_idx, name, line, kcol, kn_ms=kn_ms, sf_ms=sf_ms)
                    with lock:
                        done[game_idx] = rec
                        with open(out_jsonl, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            f.flush()
                        n = len(done)
                        if n % 10 == 0 or n == len(tasks) or n == 1:
                            w = sum(1 for r in done.values() if r["outcome_knight"] == "win")
                            d = sum(1 for r in done.values() if r["outcome_knight"] == "draw")
                            l = sum(1 for r in done.values() if r["outcome_knight"] == "loss")
                            elapsed = time.monotonic() - t_start
                            print(
                                f"[{n:3d}/100] W={w} D={d} L={l} | last=G{game_idx}({kcol}) "
                                f"{rec['opening']}: {rec['outcome_knight']} ({rec['reason']}, "
                                f"{rec['plies_played']}p, dKn={rec['avg_depth_knight']}, dSF={rec['avg_depth_sf']}) "
                                f"| elapsed={elapsed:.0f}s",
                                flush=True,
                            )
            finally:
                sf.close()
                kn.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(worker, i) for i in range(workers)]
            for fut in futs:
                fut.result()

    results = [done[i] for i in sorted(done)]
    total = len(results)
    w = sum(1 for r in results if r["outcome_knight"] == "win")
    d = sum(1 for r in results if r["outcome_knight"] == "draw")
    l = sum(1 for r in results if r["outcome_knight"] == "loss")
    w_white = sum(1 for r in results if r["knight_color"] == "w" and r["outcome_knight"] == "win")
    d_white = sum(1 for r in results if r["knight_color"] == "w" and r["outcome_knight"] == "draw")
    l_white = sum(1 for r in results if r["knight_color"] == "w" and r["outcome_knight"] == "loss")
    w_black = sum(1 for r in results if r["knight_color"] == "b" and r["outcome_knight"] == "win")
    d_black = sum(1 for r in results if r["knight_color"] == "b" and r["outcome_knight"] == "draw")
    l_black = sum(1 for r in results if r["knight_color"] == "b" and r["outcome_knight"] == "loss")
    score = (w + 0.5 * d) / total if total else 0.0
    reasons = Counter(r["reason"] for r in results)

    summary = {
        "match": f"Stockfish 19 Full Strength ({sf_ms}ms) vs Knight-NNUE v2.0 ({kn_ms}ms)",
        "sf_movetime_ms": sf_ms,
        "knight_movetime_ms": kn_ms,
        "workers": workers,
        "games": total,
        "knight_wins": w,
        "draws": d,
        "knight_losses": l,
        "knight_score_pct": round(score * 100.0, 2),
        "knight_as_white": {"W": w_white, "D": d_white, "L": l_white},
        "knight_as_black": {"W": w_black, "D": d_black, "L": l_black},
        "estimated_elo_diff_vs_sf": elo_diff(score),
        "avg_depth_knight": round(sum(r["avg_depth_knight"] for r in results) / total, 2),
        "avg_depth_sf": round(sum(r["avg_depth_sf"] for r in results) / total, 2),
        "avg_plies_played": round(sum(r["plies_played"] for r in results) / total, 2),
        "reasons": dict(reasons),
        "total_game_time_s": round(sum(r["duration_s"] for r in results), 1),
    }
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
