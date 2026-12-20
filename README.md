# chess-enggine

Kumpulan engine catur neural **Pawn 1.0** dan **Knight-NNUE (v1.0 & v2.0 + Search v4.0)** beserta bobot model dan Web UI arena adu engine.

## Isi Repositori

| Path | Deskripsi |
|---|---|
| `web/` | **Pawn Turbo Sentinel** Web UI + WASM engine (`engine.wasm` `54 KB`, sudah termasuk Correction History & fix pruning v4.0), siap jalan untuk 1v1 atau adu **Pawn 1.0**, **Knight-NNUE v1.0**, **Knight-NNUE v2.0**, dan **Stockfish**. |
| `web/pawn.onnx` | Bobot **Pawn 1.0** (Chess Transformer + Smolgen, `~4.95M` param, `~19 MB`). |
| `web/knight-nnue-v1.bin` | Bobot **Knight-NNUE v1.0** (`KNNUE001` int16, dilatih ~15M posisi Lichess Eval, `~6.0 MB`). |
| `web/knight-nnue-v2.bin` | Bobot **Knight-NNUE v2.0** (`KNNUE001` int16, dilatih ~25.7M posisi + Stage 2 self-play, `~6.0 MB`). |
| `knight-nnue/knight_uci_v4.cpp` | Engine native UCI **Knight-NNUE 4.0** (C++20, ARM NEON, strict NNUE load, exact repetition, lazy NNUE, Finny Tables, Correction History, Continuation History 1/2-ply, Capture History, Singular Extensions). |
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
clang++ -std=c++20 -O3 -march=native -DNDEBUG -o knight-uci knight_uci_v4.cpp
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

## Ringkasan Benchmark (Termux Android, bobot `knight-nnue-v2.bin` identik)

### Progres Search Engine
| Adu A/B (20 game, 10 pembukaan × 2 warna) | Skor | Rata-rata Depth | Catatan |
|---|---|---|---|
| **Search v3.0 vs v2.0** (`250 ms/move`) | **`16W – 4D – 0L (90.0%)`** | `13.04` vs `8.28` | Lompatan NPS & pruning |
| **Search v4.0 vs v3.0** (`50k nodes/move`) | **`6W – 13D – 1L (62.5%)`** | `11.08` vs `11.99` | Kualitas per node naik walau depth nominal turun |
| **Search v4.0 vs v3.0** (`250 ms/move`) | **`7W – 12D – 1L (65.0%)`** | `11.70` vs `12.85` | Perbaikan correctness + CorrHist + ContHist + SE |

### Match vs Stockfish 19
| Match | Skor Knight | `avgD` Knight | `avgD` SF |
|---|---|---|---|
| `v2 (250ms)` vs SF Full `250ms` (100g) | `0W – 0D – 100L` | `7.32` | `23.80` |
| `v2 (2000ms)` vs SF Full `200ms` (100g) | `0W – 0D – 100L` | `10.72` | `22.62` |
| `v3 (2000ms)` vs SF Full `200ms` (10g) | `0W – 0D – 10L` | `14.71` | `20.88` |
| `v3 (2000ms)` vs SF `2800 Elo` `250ms` (10g) | `0W – 1D – 9L` | `16.50` | `16.75` |
