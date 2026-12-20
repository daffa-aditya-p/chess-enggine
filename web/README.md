# Pawn Turbo Sentinel 1.2 — Mobile neural chess

Uses the original uploaded `pawn.onnx` and `move_map.json`. Core rules, bitboards, legal moves, terminal handling, feature encoding, PUCT tree, virtual-loss reservations, bounded material quiescence and mate detection are implemented in C++20 and compiled to wasm32 SIMD. JavaScript is the asynchronous worker/UI/ONNX glue. No Stockfish dependency, no substitute model. The original model is unchanged.

## Android / Termux (no compile required)

1. Extract this ZIP to a folder. If it is in Android Downloads, Termux may require `termux-setup-storage` once to access it.
2. `cd` to the extracted `pawn-turbo-sentinel` directory.
3. `python serve.py` (Python 3). Open **http://localhost:8000** in Chrome on the same phone.
4. Wait until the backend badge is ready. Internet is required initially to load ONNX Runtime Web from jsDelivr unless you bundle it locally. Model weights are already included. Do not open index.html via file://.
5. Select `Maximum Boost · 5 dtk` or `10 dtk` and `Auto` batch. The engine measures inference latency on this device and adapts between 1, 4, 8, 16; fixed batch remains available if memory is constrained. Maximum Long retains the original 180-second budget. All Maximum modes have a 10,000 simulation cap, not a minimum. Time limits are approximate: an in-flight inference batch cannot be interrupted. Stop takes effect between batches.

Chrome/Android WebGPU support depends on OS, browser, and hardware. Auto first tries WebGPU with WASM fallback, then retries WASM-only if initialization/probe fails. WebGPU is not guaranteed faster. The default server enables isolation automatically when local vendor assets are installed; otherwise WASM uses one thread. For multithreading and offline assets, use the optional local runtime below.

## Local runtime / PWA / HTTPS deployment

On a computer with Node.js and network (or Termux with sufficient storage):

```
npm install
npm run vendor
```

This copies ONNX Runtime Web 1.20.1 distribution files to `vendor/`. The web worker prefers those local files. Run `python serve.py --isolated` to enable COOP/COEP and up to 4 ORT WASM threads on supporting browsers. The default `python serve.py` is suitable when using CDN runtime. Copy the directory to a static HTTPS host (Vercel or similar); if using local vendor assets, optionally replace `vercel.json` with `vercel.isolated.json`. The PWA service worker caches same-origin files after use; full offline mode requires all runtime files to be available locally/cached. First launch still needs the assets. No backend server computes chess.

## Search details

- Scalar head: softmax of 64 bins, expected score sum(p_i * i/63), mapped to [-1,1]. Parent Q = negative child mean in this signed representation; backup flips sign per ply. Legal masking before policy softmax using exact canonical move mapping.
- Batched leaf evaluation (1,4,8,16), virtual loss with pending leaf reservations, FPU, slight uniform prior floor, tree reuse after moves, bounded feature-keyed neural LRU cache (4096 entries). The tree itself is not a graph search; cached neural evaluations do not merge path-dependent statistics.
- Precomputed bitboard rays and O(1) root exclusion lookup. Exact terminal handling and immediate mate detection, bounded mate-in-2 proof (checking candidates, or all candidates in sparse positions), optional avoid-opponent-mate-in-one root guard, and optional bounded material capture quiescence mixed at 12% with neural score. This is an experimental hybrid, not a measured strength improvement. Turn off checkbox for pure neural search (mate detection and rule handling remain). Settings apply to new searches; changing hybrid settings resets the tree.
- Engine treats claimable 50-move / threefold draws automatically. Loaded FEN has no prior repetition history, which starts fresh. No opening book, endgame tablebase, or clock adjudication. Chess960 not supported.
- Limits: 500k allocated tree nodes (~32 MB WASM initial memory); reset when necessary. Search visit count may exceed selected budget slightly when terminal nodes resolve inside batch preparation. Score is an estimate, not calibrated human win probability or Elo.

## Worker web bridge

`new Worker('./engine-worker.js')`, `postMessage({type:'init',prefer:'auto'})`, wait for `ready`. Supported messages: `new`, `fen` with fen, `move` with UCI move, `undo` with count, `search` with nodes/ms/batch/hybrid, `stop`, `perft` with depth, `uci` with line. Results are `state`, `info`, `best`, `error`, `uci`. UCI commands: `uci`, `isready`, `ucinewgame`, `position startpos|fen ... moves ...`, `go nodes N|movetime MS|wtime ... btime ...`, `stop`, `quit`. This is a browser worker protocol, **not** a native stdin/stdout engine ready for Fastchess. A native adapter would be needed for tournament tools. UCI `go` does not apply the best move automatically.

## Rebuild and verify

`./build.sh` needs clang++ and wasm-ld with wasm32 target. No Emscripten/sysroot required. `node test.mjs` tests actual compiled WASM against known perft counts on five positions, encoding, repetition, undo, synthetic MCTS and mate. `node test-worker.mjs` tests actual worker glue + WASM using synthetic uniform neural output; not real inference. Mock runtime is not shipped in the app. `node test-boost.mjs` verifies a forced mate-in-2 against every defense. `node bench-core.mjs` measures search core with synthetic uniform outputs (not neural inference). `node --check app.js` and `node --check engine-worker.js` check JS syntax.

Actual ONNX Runtime Web inference, full browser UI interaction, real mobile speed and Elo are **not verified in this environment**. External network/DNS was unavailable; Chromium blocked localhost navigation. The app probes input/output shape, finite outputs and dynamic batch sizes 1 and 2 at startup and reports errors rather than claiming success. Test against Stockfish at fixed time and paired colors before drawing strength conclusions. Model card: https://huggingface.co/Daffaadityp/pawn-1.0-checkpoints .

## Boost changes

Worker yields to the event loop periodically instead of after every batch, learns batch throughput on-device, and avoids launching expensive auto batches near the time budget when measured latency allows. No guarantee that 10,000 simulations fit in five or ten seconds; actual model speed and playing strength must be measured on target hardware. One active batch or bounded root tactical search can overrun the deadline. Model FP32 weights unchanged.

## Sentinel 1.2: independent pre-move verification

- With hybrid enabled (default), the worker reserves up to 25% of the requested move time for a tactical preflight. It evaluates **all legal root candidates**, not just the top policy moves, with independent C++ negamax/alpha-beta and capture/promotion quiescence. The quiescence search also expands legal check evasions, using bounded per-candidate work and a 14-ply global cap. Move ordering prioritizes captures and promotions (MVV-LVA; not a full SEE implementation). Evaluation uses material, modest square bonuses and bishop pair; it is not Stockfish or a learned NNUE.
- Iterative rounds cover the root move plus 0–3 full-width reply plies, followed by bounded quiescence. Only a fully completed equal-depth round replaces the previous scores; interrupted or node-limited rounds do not contaminate comparisons. Individual calls are bounded, but elapsed time may exceed the deadline during a WASM call or active ONNX inference. The preflight may finish at a shallower depth or not complete a round on slow devices.
- Root PUCT receives a bounded soft penalty for moves that are tactically inferior by the completed round's tolerance. Immediately before returning `best` / UCI `bestmove`, a separate veto compares the proposed move with the verified alternatives. It replaces candidates outside the tolerance (220/160/120 centipawns at verification levels 0/1/2+) with a better tactical candidate, prioritizing MCTS support among near-best alternatives. It preserves an existing proven win, root-proven draw, and the immediate mate solver. Thresholds and time allocation are engineering defaults, not Elo-optimized parameters. Classical scores are heuristic, not Stockfish centipawns. A bounded search cannot guarantee zero blunders, spot every winning tactic, or preserve every sound sacrifice.
- The original board is not mutated during verification. Only the final accepted move is sent back to the UI. The live Sentinel panel reports proposed vs accepted move, estimated score gap, completed depth, and tactical node count. If no complete round exists, the UI explicitly reports that fact; the existing MCTS/mate checks remain available. Disabling hybrid disables Sentinel for A/B testing.
- `npm test` runs the real compiled WASM, perft suite, mate proofs, worker integration with synthetic ONNX outputs and Sentinel regression fixtures. `test-sentinel.mjs` forces intentionally bad policy choices (hanging queen, rook, missed capture), checks black perspective, verifies incomplete rounds cannot overwrite good scores, verifies disabled mode and replays the supplied game at 48.Rd7. Worker integration verifies the actual `best` event carries the replacement move.
- This version upgrades the mobile web harness; the earlier Colab notebook's embedded native core is unchanged. Real ONNX/browser performance and Elo remain unmeasured here. No Stockfish, tablebase, true SEE or full positional evaluator is bundled. The original model SHA-256 is `c568fc3b6be5f6e28075eb04b1609cf7dceeed7038599b8bff8ec8a78cddabb7`.
