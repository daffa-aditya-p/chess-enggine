# chess-enggine

Kumpulan engine catur neural **Pawn 1.0** dan **Knight-NNUE (v1.0 & v2.0 + Search v3.0)** beserta bobot model dan Web UI arena adu engine.

## Isi Repositori

| Path | Deskripsi |
|---|---|
| `web/` | **Pawn Turbo Sentinel** Web UI + WASM engine (`engine.wasm` `53 KB`), siap jalan untuk bermain 1v1 atau adu **Pawn 1.0**, **Knight-NNUE v1.0**, **Knight-NNUE v2.0**, dan **Stockfish**. |
| `web/pawn.onnx` | Bobot **Pawn 1.0** (Chess Transformer + Smolgen, `~4.95M` param, `~19 MB`). |
| `web/knight-nnue-v1.bin` | Bobot **Knight-NNUE v1.0** (`KNNUE001` int16, dilatih ~15M posisi Lichess Eval, `~6.0 MB`). |
| `web/knight-nnue-v2.bin` | Bobot **Knight-NNUE v2.0** (`KNNUE001` int16, dilatih ~25.7M posisi + Stage 2 self-play, `~6.0 MB`). |
| `knight-nnue/knight_uci_v3.cpp` | Engine native UCI **Knight-NNUE 3.0** (C++20, mailbox, incremental Zobrist, pseudo-legal movegen, lazy NNUE, ARM NEON SIMD, RFP/LMP/Razoring/SEE/LMR). |
| `knight-nnue/knight_uci.cpp` | Engine native UCI versi sebelumnya (v2.0) untuk pembanding. |
| `knight-nnue/results/` | Bobot `.bin`, `knight-nnue.onnx`, metrik evaluasi, dan ringkasan benchmark. |
| `knight-nnue/match_sf_vs_knight.py` | Script benchmark paralel UCI (50 pembukaan berpasangan × 2 warna = 100 game). |

## Cara Menjalankan Web UI

```bash
git clone https://github.com/daffa-aditya-p/chess-enggine.git
cd chess-enggine/web
python3 serve.py
```

Lalu buka `http://localhost:8000` di browser.

> Opsional: install Stockfish (`pkg install stockfish` di Termux atau `sudo apt install stockfish` di Linux) agar opsi lawan **Stockfish (UCI)** di panel **Adu Engine** aktif.

## Cara Compile Engine Native (`knight-uci`)

```bash
cd chess-enggine/knight-nnue
clang++ -std=c++20 -O3 -march=native -DNDEBUG -o knight-uci knight_uci_v3.cpp
./knight-uci results/knight-nnue-v2.bin
```

Contoh perintah UCI:

```text
uci
isready
setoption name Hash value 64
setoption name UCI_LimitStrength value false
position startpos
go movetime 1000
```

## Ringkasan Benchmark (Termux Android)

### Knight-NNUE Search `v3.0` vs `v2.0` (bobot `knight-nnue-v2.bin` identik)
- **A/B 20 game (`250 ms/move`):** **`16W – 4D – 0L (90.0%)`**, rata-rata depth **`13.04` ply** vs `8.28` ply (**`+4.76` ply**).
- **1 thread `1000 ms`:** `startpos` `d=13` (`271k NPS`), `middlegame` `d=14` (`363k NPS`), `endgame` `d=14` (`380k NPS`), `tactical` `d=12` (`270k NPS`).

### Match vs Stockfish 19
| Match | Skor Knight | `avgD` Knight | `avgD` SF |
|---|---|---|---|
| `v2 (250ms)` vs SF Full `250ms` (100g) | `0W – 0D – 100L` | `7.32` | `23.80` |
| `v2 (2000ms)` vs SF Full `200ms` (100g) | `0W – 0D – 100L` | `10.72` | `22.62` |
| `v3 (2000ms)` vs SF Full `200ms` (10g) | `0W – 0D – 10L` | `14.71` | `20.88` |
| `v3 (2000ms)` vs SF `2800 Elo` `250ms` (10g) | `0W – 1D – 9L` | `16.50` | `16.75` |
