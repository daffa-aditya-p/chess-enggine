#!/usr/bin/env node
// Pawn Turbo Sentinel — Identical CLI Edition
// Runs the exact same engine-worker.js + engine.wasm + pawn.onnx + move_map.json as the web UI.

import fs from 'node:fs';
import vm from 'node:vm';
import readline from 'node:readline';
import { spawn } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import * as ortRaw from 'onnxruntime-web';

const BASE = new URL('./', import.meta.url);
const DEFAULT_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const HISTORY_PATH = new URL('./benchmark_history.json', BASE);

const LEVELS = {
  cepat:   { label: 'Cepat',         nodes: 128,   ms: 3000 },
  seimbang:{ label: 'Seimbang',      nodes: 512,   ms: 10000 },
  kuat:    { label: 'Kuat',          nodes: 1600,  ms: 25000 },
  expert:  { label: 'Expert',        nodes: 3200,  ms: 60000 },
  boost5:  { label: 'Maximum Boost', nodes: 10000, ms: 5000 },
  boost10: { label: 'Maximum Boost', nodes: 10000, ms: 10000 },
  long:    { label: 'Maximum Long',  nodes: 10000, ms: 180000 },
};

// === 1. Identical Pawn 1.0 Engine Bridge (loads engine-worker.js verbatim) ===
class PawnEngine {
  constructor() {
    this.state = { fen: DEFAULT_FEN, legal: [], status: 0 };
    this.provider = '—';
    this.lastBest = null;
    this.lastUci = [];
    this.onNotice = null;
    this.onInfo = null;
    this.onUci = null;
    this._ctx = null;
  }

  async init() {
    const modelBytes = fs.readFileSync(new URL('./pawn.onnx', BASE));
    const wasmBytes = fs.readFileSync(new URL('./engine.wasm', BASE));
    const nnuePath = new URL('./knight-nnue.bin', BASE);
    const nnueBytes = fs.existsSync(nnuePath) ? fs.readFileSync(nnuePath) : null;
    const moveMapObj = JSON.parse(fs.readFileSync(new URL('./move_map.json', BASE), 'utf8'));

    ortRaw.env.wasm.numThreads = 1;
    ortRaw.env.wasm.proxy = false;

    const ort = {
      env: ortRaw.env,
      Tensor: ortRaw.Tensor,
      InferenceSession: {
        create: async (src, opts) => {
          ortRaw.env.wasm.wasmPaths = undefined;
          const input = (typeof src === 'string' && src.includes('pawn.onnx')) ? modelBytes : src;
          return ortRaw.InferenceSession.create(input, opts);
        },
      },
    };

    const ctx = vm.createContext({
      console,
      performance,
      URL,
      WebAssembly,
      TextEncoder,
      TextDecoder,
      Float32Array,
      Int32Array,
      Uint8Array,
      Number,
      Math,
      Map,
      Set,
      Promise,
      setTimeout,
      clearTimeout,
      ort,
      navigator: { hardwareConcurrency: 2 },
      importScripts: () => {},
      postMessage: (m) => this._handleMessage(m),
      fetch: async (url) => {
        const name = String(url).split('/').at(-1);
        if (name === 'ort.wasm.min.js') {
          return { ok: true, headers: { get: () => 'application/javascript' } };
        }
        if (name === 'engine.wasm') {
          return {
            ok: true,
            arrayBuffer: async () => wasmBytes.buffer.slice(wasmBytes.byteOffset, wasmBytes.byteOffset + wasmBytes.byteLength),
          };
        }
        if (name === 'move_map.json') {
          return { ok: true, json: async () => moveMapObj };
        }
        if (name === 'knight-nnue.bin') {
          if (!nnueBytes) return { ok: false, status: 404 };
          return {
            ok: true,
            arrayBuffer: async () => nnueBytes.buffer.slice(nnueBytes.byteOffset, nnueBytes.byteOffset + nnueBytes.byteLength),
          };
        }
        throw Error('Unexpected fetch in CLI: ' + url);
      },
    });
    ctx.self = ctx;
    ctx.location = { href: 'http://localhost/engine-worker.js' };
    ctx.crossOriginIsolated = false;

    vm.runInContext(fs.readFileSync(new URL('./engine-worker.js', BASE), 'utf8'), ctx);
    this._ctx = ctx;
    await this.send({ type: 'init', prefer: 'wasm' });
    return this;
  }

  _handleMessage(m) {
    if (m.type === 'notice' && this.onNotice) this.onNotice(m.message);
    else if (m.type === 'ready') this.provider = m.provider;
    else if (m.type === 'state') this.state = { fen: m.fen, legal: m.legal, status: m.status };
    else if (m.type === 'info' && this.onInfo) this.onInfo(m);
    else if (m.type === 'best') this.lastBest = m;
    else if (m.type === 'uci') {
      this.lastUci.push(m.line);
      if (this.onUci) this.onUci(m.line);
    } else if (m.type === 'error') {
      throw Error(m.message);
    }
  }

  async send(msg) {
    this._ctx.onmessage({ data: msg });
    await vm.runInContext('queue', this._ctx);
    return this.state;
  }

  async newGame() { return this.send({ type: 'new' }); }
  async setFen(fen) { return this.send({ type: 'fen', fen }); }
  async move(m) { return this.send({ type: 'move', move: m }); }
  async undo(count = 1) { return this.send({ type: 'undo', count }); }
  async search(opts) {
    this.lastBest = null;
    await this.send({ type: 'search', ...opts });
    return this.lastBest;
  }
  async uci(line) {
    this.lastUci = [];
    await this.send({ type: 'uci', line });
    return this.lastUci;
  }
}

// === 2. Stockfish UCI Bridge for CLI ===
class StockfishCli {
  constructor() {
    this.proc = null;
    this.engineName = 'Stockfish';
    this.minElo = 1320;
    this.maxElo = 3190;
    this._lines = [];
    this._waiters = [];
  }

  async start() {
    const candidates = [
      process.env.STOCKFISH_PATH,
      '/data/data/com.termux/files/usr/bin/stockfish',
      '/usr/games/stockfish',
      '/usr/bin/stockfish',
      'stockfish',
    ].filter(Boolean);
    const bin = candidates.find((p) => p === 'stockfish' || fs.existsSync(p));
    this.proc = spawn(bin, [], { stdio: ['pipe', 'pipe', 'ignore'] });
    const rl = readline.createInterface({ input: this.proc.stdout });
    rl.on('line', (line) => {
      const s = line.trim();
      if (this._waiters.length) {
        const w = this._waiters[0];
        w.lines.push(s);
        if (w.predicate(s)) {
          this._waiters.shift();
          w.resolve(w.lines);
        }
      }
    });
    this._write('uci');
    const uciLines = await this._waitFor((s) => s === 'uciok');
    for (const s of uciLines) {
      if (s.startsWith('id name ')) this.engineName = s.slice(8).trim();
      if (s.startsWith('option name UCI_Elo ')) {
        const mn = s.match(/\bmin\s+(\d+)/);
        const mx = s.match(/\bmax\s+(\d+)/);
        if (mn) this.minElo = Number(mn[1]);
        if (mx) this.maxElo = Number(mx[1]);
      }
    }
    this._write('isready');
    await this._waitFor((s) => s === 'readyok');
    return this;
  }

  _write(cmd) {
    this.proc.stdin.write(cmd + '\n');
  }

  _waitFor(predicate) {
    return new Promise((resolve) => {
      this._waiters.push({ predicate, resolve, lines: [] });
    });
  }

  async newGame() {
    this._write('ucinewgame');
    this._write('isready');
    await this._waitFor((s) => s === 'readyok');
  }

  async bestMove({ moves = [], fen = DEFAULT_FEN, elo = 1500, limitStrength = true, movetime = 500 }) {
    this._write('setoption name Threads value 1');
    if (limitStrength) {
      const clamped = Math.max(this.minElo, Math.min(this.maxElo, Number(elo) || 1500));
      this._write('setoption name UCI_LimitStrength value true');
      this._write(`setoption name UCI_Elo value ${clamped}`);
    } else {
      this._write('setoption name UCI_LimitStrength value false');
      this._write('setoption name Skill Level value 20');
    }
    this._write('isready');
    await this._waitFor((s) => s === 'readyok');
    if (moves.length) this._write('position startpos moves ' + moves.join(' '));
    else this._write('position fen ' + fen);
    this._write(`go movetime ${Math.max(50, Number(movetime) || 500)}`);
    const lines = await this._waitFor((s) => s.startsWith('bestmove '));
    const bmLine = lines.at(-1) || '';
    const bestmove = bmLine.split(/\s+/)[1] || null;
    return { bestmove: bestmove === '(none)' || bestmove === '0000' ? null : bestmove };
  }

  close() {
    if (this.proc) {
      try { this._write('quit'); } catch {}
      try { this.proc.kill(); } catch {}
      this.proc = null;
    }
  }
}

// === 3. Board Rendering & History Saving ===
function printBoard(fen, lastMove = null) {
  const rows = fen.split(' ')[0].split('/');
  const pieceChar = { p:'p', n:'n', b:'b', r:'r', q:'q', k:'k', P:'P', N:'N', B:'B', R:'R', Q:'Q', K:'K' };
  console.log('\n   +---+---+---+---+---+---+---+---+');
  for (let y = 0; y < 8; y++) {
    let line = ` ${8 - y} |`;
    let x = 0;
    for (const ch of rows[y]) {
      if (/\d/.test(ch)) {
        for (let k = 0; k < Number(ch); k++) {
          const sq = 'abcdefgh'[x++] + (8 - y);
          const mark = lastMove && (lastMove.slice(0, 2) === sq || lastMove.slice(2, 4) === sq);
          line += mark ? ' * |' : '   |';
        }
      } else {
        const sq = 'abcdefgh'[x++] + (8 - y);
        const mark = lastMove && (lastMove.slice(0, 2) === sq || lastMove.slice(2, 4) === sq);
        line += mark ? `[${pieceChar[ch]}]|` : ` ${pieceChar[ch]} |`;
      }
    }
    console.log(line);
    console.log('   +---+---+---+---+---+---+---+---+');
  }
  console.log('     a   b   c   d   e   f   g   h');
  const side = fen.split(' ')[1] === 'b' ? 'Hitam' : 'Putih';
  console.log(`Giliran: ${side} | FEN: ${fen}\n`);
}

function saveBenchHistory(entry) {
  let items = [];
  if (fs.existsSync(HISTORY_PATH)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(HISTORY_PATH, 'utf8'));
      if (Array.isArray(parsed)) items = parsed;
    } catch {}
  }
  items.unshift({
    id: `${Date.now()}-${items.length + 1}`,
    timestamp: new Date().toISOString(),
    ...entry,
  });
  fs.writeFileSync(HISTORY_PATH, JSON.stringify(items.slice(0, 500), null, 2), 'utf8');
}

// === 4. Benchmark Runner (Stockfish OR Pawn A vs Pawn B) ===
async function runBenchmark(engine, opts) {
  const { opponent = 'stockfish', levelKey = 'seimbang', hybrid = true, oppLevelKey = 'cepat', oppHybrid = true, elo = 1500, limitStrength = true, sfTime = 500, games = 2 } = opts;
  const lvlA = LEVELS[levelKey] || LEVELS.seimbang;
  const lvlB = LEVELS[oppLevelKey] || LEVELS.cepat;
  let sf = null;
  if (opponent === 'stockfish') {
    sf = await new StockfishCli().start();
    console.log(`\n[BENCHMARK] Pawn 1.0 (${lvlA.label}) vs ${sf.engineName} (${limitStrength ? 'Elo ' + elo : 'Max'}, ${sfTime}ms) · ${games} game`);
  } else {
    console.log(`\n[BENCHMARK] Pawn A (${lvlA.label}) vs Pawn B (${lvlB.label}) · ${games} game`);
  }

  let wins = 0, draws = 0, losses = 0;
  try {
    for (let g = 1; g <= games; g++) {
      const pawnColor = g % 2 === 1 ? 'w' : 'b';
      await engine.newGame();
      if (sf) await sf.newGame();
      const moves = [];
      console.log(`\n--- Game ${g}/${games} | Pawn A: ${pawnColor === 'w' ? 'Putih' : 'Hitam'} ---`);

      while (engine.state.status === 0 && moves.length < 300) {
        const side = engine.state.fen.split(' ')[1];
        let move = null;
        if (side === pawnColor) {
          const r = await engine.search({ nodes: lvlA.nodes, ms: lvlA.ms, batch: 'auto', hybrid });
          move = r?.best;
          process.stdout.write(`  ${moves.length + 1}. Pawn A: ${move} (${r.sims} sims, ${(r.ms / 1000).toFixed(1)}s, ${(r.score * 100).toFixed(0)}%)\n`);
        } else if (opponent === 'pawn') {
          const r = await engine.search({ nodes: lvlB.nodes, ms: lvlB.ms, batch: 'auto', hybrid: oppHybrid });
          move = r?.best;
          process.stdout.write(`  ${moves.length + 1}. Pawn B: ${move} (${r.sims} sims, ${(r.ms / 1000).toFixed(1)}s, ${(r.score * 100).toFixed(0)}%)\n`);
        } else {
          const r = await sf.bestMove({ moves, fen: engine.state.fen, elo, limitStrength, movetime: sfTime });
          move = r?.bestmove;
          process.stdout.write(`  ${moves.length + 1}. Stockfish: ${move}\n`);
        }
        if (!move || !engine.state.legal.includes(move)) break;
        moves.push(move);
        await engine.move(move);
      }

      let outcome = 'draw', tag = 'SERI (½-½)', reason = 'Remis / Stalemate';
      if (engine.state.status === -1) {
        const winner = engine.state.fen.split(' ')[1] === 'w' ? 'b' : 'w';
        reason = 'Skakmat';
        if (winner === pawnColor) { outcome = 'win'; tag = 'MENANG (1-0)'; wins++; }
        else { outcome = 'loss'; tag = 'KALAH (0-1)'; losses++; }
      } else {
        if (moves.length >= 300) reason = 'Batas 300 ply';
        draws++;
      }

      const oppLabel = opponent === 'pawn' ? `Pawn B (${lvlB.label})` : `${sf.engineName} (${limitStrength ? 'Elo ' + elo : 'Max'})`;
      const summary = `G${g} · Pawn A (${pawnColor === 'w' ? 'Putih' : 'Hitam'}, ${lvlA.label}) vs ${oppLabel} · ${tag} · ${moves.length} ply · ${reason}`;
      console.log(`==> ${summary}`);
      printBoard(engine.state.fen, moves.at(-1));
      saveBenchHistory({
        game: g, opponentType: opponent, oppLabel, oppMode: opponent === 'pawn' ? lvlB.label : null,
        oppHybrid: opponent === 'pawn' ? oppHybrid : null, pawnMode: lvlA.label, pawnColor, hybrid,
        sfEngine: opponent === 'pawn' ? 'Pawn 1.0' : sf.engineName,
        sfElo: opponent === 'pawn' ? null : (limitStrength ? elo : null),
        sfLimitStrength: opponent === 'pawn' ? false : limitStrength,
        sfMovetime: opponent === 'pawn' ? null : sfTime,
        outcome, tag, reason, plies: moves.length, moves, finalFen: engine.state.fen, summary,
      });
    }
  } finally {
    if (sf) sf.close();
  }

  const total = wins + draws + losses;
  const pct = total ? (((wins + 0.5 * draws) / total) * 100).toFixed(1) : '0.0';
  console.log(`\n[HASIL AKHIR] ${wins}M - ${draws}S - ${losses}K (${pct}%) | Tersimpan di benchmark_history.json\n`);
}

// === 5. Main Entrypoint (UCI / One-Shot Benchmark / Interactive CLI) ===
async function main() {
  const args = process.argv.slice(2);
  const flag = (name, def) => {
    const i = args.indexOf(name);
    return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
  };
  const isUciMode = args.includes('--uci');

  const engine = new PawnEngine();
  if (!isUciMode) {
    console.log('Pawn Turbo Sentinel — CLI Edition (engine.wasm + pawn.onnx identik)');
    engine.onNotice = (m) => console.log('[engine]', m);
  }
  await engine.init();

  // Pure UCI mode (for CuteChess / Arena / scripts)
  if (isUciMode) {
    engine.onUci = (line) => console.log(line);
    const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
    for await (const line of rl) {
      const cmd = line.trim();
      if (!cmd) continue;
      if (cmd === 'quit') { process.exit(0); }
      await engine.uci(cmd);
    }
    return;
  }

  // One-shot benchmark flags
  if (args.includes('--bench-sf')) {
    const eloArg = flag('--elo', '1500');
    const limitStrength = eloArg.toLowerCase() !== 'max';
    await runBenchmark(engine, {
      opponent: 'stockfish',
      levelKey: flag('--level', 'seimbang'),
      hybrid: !args.includes('--no-hybrid'),
      elo: limitStrength ? Number(eloArg) : 1500,
      limitStrength,
      sfTime: Number(flag('--sf-time', '500')),
      games: Number(flag('--games', '2')),
    });
    return;
  }
  if (args.includes('--bench-pawn')) {
    await runBenchmark(engine, {
      opponent: 'pawn',
      levelKey: flag('--level', 'kuat'),
      hybrid: !args.includes('--no-hybrid'),
      oppLevelKey: flag('--opp-level', 'cepat'),
      oppHybrid: !args.includes('--opp-no-hybrid'),
      games: Number(flag('--games', '2')),
    });
    return;
  }

  // Interactive CLI REPL
  let levelKey = 'seimbang';
  let hybrid = true;
  let humanColor = 'w';
  let history = [];

  console.log(`Siap! Backend: ${engine.provider} | Mode: ${LEVELS[levelKey].label} | Sentinel: ON`);
  console.log('Ketik langkah (misal: e2e4) atau ketik "help" untuk daftar perintah.');
  printBoard(engine.state.fen);

  const rl = readline.createInterface({ input: process.stdin, output: process.stdout, prompt: 'pawn> ' });
  rl.prompt();

  rl.on('line', async (raw) => {
    const line = raw.trim();
    const parts = line.split(/\s+/);
    const cmd = (parts[0] || '').toLowerCase();
    try {
      if (!cmd) {
        rl.prompt();
        return;
      }
      if (cmd === 'quit' || cmd === 'exit') {
        rl.close();
        process.exit(0);
      } else if (cmd === 'help') {
        console.log([
          'Perintah:',
          '  <e2e4>                             Mainkan langkah UCI',
          '  white | black                      Mulai game baru sebagai Putih / Hitam',
          '  level <cepat|seimbang|kuat|expert|boost5|boost10|long>',
          '  hybrid <on|off>                    Aktif/nonaktif Sentinel anti-blunder',
          '  go | analyse                       Analisis posisi saat ini',
          '  undo                               Undo langkah terakhir',
          '  fen [FEN]                          Tampilkan atau muat posisi FEN',
          '  moves                              Lihat riwayat langkah',
          '  bench sf [elo|max] [games] [ms]    Benchmark vs Stockfish (misal: bench sf 1500 2 500)',
          '  bench pawn [modeB] [games]         Benchmark Pawn A vs Pawn B (misal: bench pawn cepat 2)',
          '  quit                               Keluar',
        ].join('\n'));
      } else if (cmd === 'white' || cmd === 'black') {
        humanColor = cmd === 'white' ? 'w' : 'b';
        history = [];
        await engine.newGame();
        printBoard(engine.state.fen);
        if (humanColor === 'b') {
          const lvl = LEVELS[levelKey];
          console.log(`Pawn 1.0 (${lvl.label}) berpikir…`);
          const r = await engine.search({ nodes: lvl.nodes, ms: lvl.ms, batch: 'auto', hybrid });
          if (r?.best) {
            history.push(r.best);
            await engine.move(r.best);
            console.log(`Pawn 1.0 main: ${r.best} (${r.sims} sims, ${(r.ms / 1000).toFixed(1)}s, skor ${(r.score * 100).toFixed(1)}%)`);
            printBoard(engine.state.fen, r.best);
          }
        }
      } else if (cmd === 'level' && LEVELS[parts[1]]) {
        levelKey = parts[1];
        console.log(`Mode diubah ke: ${LEVELS[levelKey].label} (${LEVELS[levelKey].nodes} sims / ${LEVELS[levelKey].ms / 1000}s)`);
      } else if (cmd === 'hybrid') {
        hybrid = parts[1] !== 'off';
        console.log(`Sentinel anti-blunder: ${hybrid ? 'ON' : 'OFF'}`);
      } else if (cmd === 'go' || cmd === 'analyse') {
        const lvl = LEVELS[levelKey];
        console.log(`Menganalisis (${lvl.label}, Sentinel ${hybrid ? 'ON' : 'OFF'})…`);
        const r = await engine.search({ nodes: lvl.nodes, ms: lvl.ms, batch: 'auto', hybrid });
        console.log(`Best: ${r.best} | Sims: ${r.sims} | NPS: ${r.nps} | Depth: ${r.depth} | Skor: ${(r.score * 100).toFixed(1)}% | Waktu: ${(r.ms / 1000).toFixed(1)}s`);
        if (r.rows?.length) {
          console.log('Kandidat:', r.rows.slice(0, 5).map((x) => `${x.move}(${x.visits}v,${(x.score * 100).toFixed(0)}%)`).join('  '));
        }
      } else if (cmd === 'undo') {
        const n = Math.min(history.length, 2);
        if (n) { history.splice(-n); await engine.undo(n); printBoard(engine.state.fen, history.at(-1)); }
        else console.log('Tidak ada langkah untuk di-undo.');
      } else if (cmd === 'fen') {
        if (parts.length > 1) {
          await engine.setFen(parts.slice(1).join(' '));
          history = [];
          printBoard(engine.state.fen);
        } else {
          console.log(engine.state.fen);
        }
      } else if (cmd === 'moves') {
        console.log(history.map((m, i) => (i % 2 ? '' : `${i / 2 + 1}. `) + m).join(' ') || '—');
      } else if (cmd === 'bench' && parts[1] === 'sf') {
        const eloArg = parts[2] || '1500';
        const limitStrength = eloArg.toLowerCase() !== 'max';
        await runBenchmark(engine, {
          opponent: 'stockfish',
          levelKey,
          hybrid,
          elo: limitStrength ? Number(eloArg) : 1500,
          limitStrength,
          games: Number(parts[3]) || 2,
          sfTime: Number(parts[4]) || 500,
        });
      } else if (cmd === 'bench' && parts[1] === 'pawn') {
        await runBenchmark(engine, {
          opponent: 'pawn',
          levelKey,
          hybrid,
          oppLevelKey: parts[2] || 'cepat',
          oppHybrid: true,
          games: Number(parts[3]) || 2,
        });
      } else if (engine.state.legal.includes(cmd)) {
        history.push(cmd);
        await engine.move(cmd);
        printBoard(engine.state.fen, cmd);
        if (engine.state.status === -1) console.log('Skakmat!');
        else if (engine.state.status === 2) console.log('Seri!');
        else {
          const lvl = LEVELS[levelKey];
          console.log(`Pawn 1.0 (${lvl.label}) berpikir…`);
          const r = await engine.search({ nodes: lvl.nodes, ms: lvl.ms, batch: 'auto', hybrid });
          if (r?.best) {
            history.push(r.best);
            await engine.move(r.best);
            console.log(`Pawn 1.0 main: ${r.best} (${r.sims} sims, ${(r.ms / 1000).toFixed(1)}s, skor ${(r.score * 100).toFixed(1)}%)`);
            printBoard(engine.state.fen, r.best);
            if (engine.state.status === -1) console.log('Skakmat!');
            else if (engine.state.status === 2) console.log('Seri!');
          }
        }
      } else {
        console.log(`Perintah/langkah tidak dikenal: "${line}". Ketik "help" untuk bantuan.`);
      }
    } catch (err) {
      console.error('Error:', err.message);
    }
    rl.prompt();
  });
}

main().catch((err) => {
  console.error('Fatal:', err);
  process.exit(1);
});
