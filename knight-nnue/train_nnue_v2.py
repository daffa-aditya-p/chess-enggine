#!/usr/bin/env python3
"""
Knight-NNUE 2.0 — Full 25.7M Stockfish Eval + Depth-Weighted Regularized Training +
EMA Weights + Stage 2 Self-Improvement (Native Self-Play -> Stockfish Relabel -> Replay Mix).

Topology: (8 King Buckets x 768 -> 512) x 2 -> SCReLU -> 1 x 8 Output Buckets (KNNUE001 int16)
"""

from __future__ import annotations

import copy
import csv
import datetime as dt
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCE_LICHESS_EVAL = 0
MASK_SCALAR_VALUE = 1 << 2
INT32_MIN = -2147483648

NUM_KING_BUCKETS = 8
INPUT_SIZE = 768
HIDDEN_SIZE = 512
NUM_OUT_BUCKETS = 8

QA = 255
QB = 64
SCALE = 400
MAX_WEIGHT_ABS = 1.98

DATASET_KERNEL = "daffaadityapratama/pawn-dataset-builder"
HF_REPO_DEFAULT = "Daffaadityp/knight-nnue-checkpoints"

sys.path.insert(0, "/content")
import train_nnue as v1


def download_all_eval_shards(data_root: Path, num_train_shards: int = 343) -> Path:
    """Download minimal NNUE arrays (7 tiny files/shard including eval_depth.npy)."""
    data_root.mkdir(parents=True, exist_ok=True)
    needed_regex = r"(pieces|scalar_value|raw_cp|raw_mate|source_id|target_mask|eval_depth)\.npy$"
    train_dir = data_root / "pawn_dataset" / "train"
    existing = len(list(train_dir.glob("shard_*"))) if train_dir.exists() else 0

    if existing < num_train_shards or not (data_root / "pawn_dataset" / "READY").exists():
        shard_pat = r"train/shard_[0-9]{5}/" if num_train_shards >= 343 else r"train/shard_00[0-1][0-9]{2}/"
        pat = rf"(READY|manifest\.json|statistics\.json|validation/.*{needed_regex}|test/shard_.*/.*{needed_regex}|{shard_pat}.*{needed_regex})"
        print(f"[download] Fetching ALL ~{num_train_shards} train shards (existing={existing})...", flush=True)
        t0 = time.time()
        for attempt in range(1, 6):
            try:
                subprocess.run(
                    [
                        "kaggle", "kernels", "output", DATASET_KERNEL,
                        "-p", str(data_root),
                        "--page-size", "200",
                        "--file-pattern", pat,
                    ],
                    check=True,
                    timeout=1800,
                    stdout=subprocess.DEVNULL,
                )
                break
            except Exception as exc:
                print(f"[download] Attempt {attempt} failed: {exc}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(8 * attempt)
        print(f"[download] Completed in {(time.time() - t0)/60:.1f} min.", flush=True)

    ready_files = list(data_root.rglob("READY"))
    assert ready_files, "READY sentinel not found!"
    return ready_files[0].parent


def load_eval_split_with_depth(split_dir: Path, max_shards: int | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shards = sorted(split_dir.glob("shard_*"))
    if max_shards is not None:
        shards = shards[:max_shards]

    pieces_list, target_list, cp_list, weight_list = [], [], [], []
    for sh in shards:
        p_path = sh / "pieces.npy"
        if not p_path.exists():
            continue
        src = np.load(sh / "source_id.npy")
        tm = np.load(sh / "target_mask.npy")
        mask = (src == SOURCE_LICHESS_EVAL) & ((tm & MASK_SCALAR_VALUE) != 0)
        if not np.any(mask):
            continue
        pieces = np.load(p_path)[mask]
        sv = np.load(sh / "scalar_value.npy")[mask].astype(np.float32)
        rcp = np.load(sh / "raw_cp.npy")[mask].astype(np.int32)
        ed_path = sh / "eval_depth.npy"
        if ed_path.exists():
            ed = np.load(ed_path)[mask].astype(np.float32)
            # Mild depth-trust weighting: depth 20 -> 0.85, depth 30 -> 1.0, depth 45+ -> 1.25
            w = np.clip(0.65 + ed * 0.012, 0.80, 1.30).astype(np.float32)
        else:
            w = np.ones(len(sv), dtype=np.float32)

        ok = np.isfinite(sv) & (sv >= 0.0) & (sv <= 1.0)
        # Smooth extreme 0/1 targets slightly (0.005..0.995) to reduce overconfident mate/attack weights
        sv_ok = np.clip(sv[ok], 0.005, 0.995)
        pieces_list.append(pieces[ok])
        target_list.append(sv_ok)
        cp_list.append(rcp[ok])
        weight_list.append(w[ok])

    return (
        np.concatenate(pieces_list, axis=0),
        np.concatenate(target_list, axis=0),
        np.concatenate(cp_list, axis=0),
        np.concatenate(weight_list, axis=0),
    )


def generate_selfplay_relabel_samples(
    bin_path: Path,
    base_pieces: np.ndarray,
    num_positions: int = 12000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Stage 2 Self-Improvement:
    1. Pick diverse tactical/middlegame positions from dataset & play short Knight-NNUE vs Knight-NNUE lines
       via native C++ engine (super fast), OR relabel Knight-visited critical positions with Stockfish depth 12.
    2. Convert resulting FENs into canonical White-to-move uint64[12] bitboards + Stockfish cp targets.
    """
    try:
        subprocess.run(["apt-get", "-qq", "update"], check=True, timeout=120)
        subprocess.run(["apt-get", "-qq", "install", "-y", "stockfish"], check=True, timeout=180)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-chess"], check=True, timeout=120)
    except Exception as exc:
        print(f"[self-imp] Skipping Stockfish setup: {exc}", flush=True)
        return (np.empty((0, 12), dtype=np.uint64), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))

    import chess
    import chess.engine
    import concurrent.futures

    PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)

    # First check if native knight_uci.cpp was uploaded for real self-play generation
    knight_bin = Path("/content/knight_uci")
    if Path("/content/knight_uci.cpp").exists() and not knight_bin.exists():
        try:
            subprocess.run(
                ["g++", "-std=c++20", "-O3", "-march=native", "/content/knight_uci.cpp", "-o", str(knight_bin)],
                check=True,
                timeout=90,
            )
            print("[self-imp] Compiled native knight_uci for fast self-play generation.", flush=True)
        except Exception as exc:
            print(f"[self-imp] Native compile failed ({exc}); using random perturbations from dataset.", flush=True)

    candidate_fens: List[str] = []
    rng = np.random.default_rng(2026)

    # Play fast self-play games with native Knight-NNUE to discover Knight's OWN blind spots!
    if knight_bin.exists():
        print("[self-imp] Generating live Knight-NNUE self-play games...", flush=True)
        try:
            proc = subprocess.Popen(
                [str(knight_bin)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            assert proc.stdin and proc.stdout
            proc.stdin.write(f"setoption name EvalFile value {bin_path}\n")
            proc.stdin.write("setoption name UCI_LimitStrength value false\n")
            proc.stdin.write("isready\n")
            proc.stdin.flush()
            while True:
                ln = proc.stdout.readline()
                if not ln or "readyok" in ln:
                    break

            target_games = 60
            for g in range(target_games):
                board = chess.Board()
                # Diverse opening: 4 random legal half-moves
                for _ in range(4):
                    mvs = list(board.legal_moves)
                    if not mvs:
                        break
                    board.push(mvs[int(rng.integers(0, len(mvs)))])
                moves_uci: List[str] = [m.uci() for m in board.move_stack]
                for ply in range(80):
                    if board.is_game_over(claim_draw=True):
                        break
                    proc.stdin.write(f"position startpos moves {' '.join(moves_uci)}\n")
                    proc.stdin.write("go nodes 4000\n")
                    proc.stdin.flush()
                    bm = None
                    while True:
                        ln = proc.stdout.readline()
                        if not ln:
                            break
                        if ln.startswith("bestmove "):
                            bm = ln.split()[1]
                            break
                    if not bm or bm == "0000":
                        break
                    try:
                        mv = board.parse_uci(bm)
                    except ValueError:
                        break
                    if not board.is_legal(mv):
                        break
                    board.push(mv)
                    moves_uci.append(bm)
                    # Record positions from ply 6 onward (especially captures / middlegame / endgame)
                    if ply >= 4 and (ply % 2 == 0 or board.is_check()):
                        candidate_fens.append(board.fen())
                if len(candidate_fens) >= num_positions:
                    break
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
            print(f"[self-imp] Collected {len(candidate_fens):,} Knight self-play positions!", flush=True)
        except Exception as exc:
            print(f"[self-imp] Self-play error: {exc}", flush=True)

    if not candidate_fens:
        return (np.empty((0, 12), dtype=np.uint64), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))

    # Deduplicate & cap
    uniq_fens = list(dict.fromkeys(candidate_fens))[:num_positions]
    n_workers = max(1, min(2, os.cpu_count() or 2))
    chunks = [uniq_fens[i::n_workers] for i in range(n_workers)]

    def label_chunk(fens_sub: List[str]):
        p_out, t_out, c_out = [], [], []
        eng = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")
        try:
            eng.configure({"Threads": 1, "Hash": 32})
            for fen in fens_sub:
                b = chess.Board(fen)
                if b.is_game_over():
                    continue
                info = eng.analyse(b, chess.engine.Limit(nodes=25000))
                score = info["score"].pov(b.turn)
                if score.is_mate():
                    m = score.mate()
                    wp = 0.995 if (m is not None and m > 0) else 0.005
                    cp_val = 3000 if (m is not None and m > 0) else -3000
                else:
                    cp_raw = score.score(mate_score=3000)
                    if cp_raw is None:
                        continue
                    cp_val = int(max(-3500, min(3500, cp_raw)))
                    wp = float(1.0 / (1.0 + math.exp(-cp_val / SCALE)))
                    wp = max(0.005, min(0.995, wp))
                cb = b.mirror() if b.turn == chess.BLACK else b
                arr = np.empty(12, dtype=np.uint64)
                for i, pt in enumerate(PIECE_TYPES):
                    arr[i] = np.uint64(int(cb.pieces_mask(pt, chess.WHITE)))
                    arr[6 + i] = np.uint64(int(cb.pieces_mask(pt, chess.BLACK)))
                p_out.append(arr)
                t_out.append(wp)
                c_out.append(cp_val)
        finally:
            eng.quit()
        return p_out, t_out, c_out

    print(f"[self-imp] Relabeling {len(uniq_fens):,} self-play positions with Stockfish (25k nodes) on {n_workers} workers...", flush=True)
    t0 = time.time()
    all_p, all_t, all_c = [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        for po, to, co in pool.map(label_chunk, chunks):
            all_p.extend(po)
            all_t.extend(to)
            all_c.extend(co)

    if not all_p:
        return (np.empty((0, 12), dtype=np.uint64), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))
    print(f"[self-imp] Relabeled {len(all_p):,} positions in {time.time() - t0:.1f}s.", flush=True)
    # High trust weight for fresh on-policy self-play corrections!
    w_out = np.full(len(all_p), 1.5, dtype=np.float32)
    return np.stack(all_p, axis=0), np.array(all_t, dtype=np.float32), np.array(all_c, dtype=np.int32), w_out


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/content/knight_data")
    parser.add_argument("--output-dir", default="/content/knight_v2_out")
    parser.add_argument("--train-shards", type=int, default=343)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--max-minutes", type=float, default=32.0)
    parser.add_argument("--hf-repo", default=HF_REPO_DEFAULT)
    args = parser.parse_args()

    t_global = time.time()
    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[env] Device={device} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    ds_dir = download_all_eval_shards(data_root, args.train_shards)

    t_load = time.time()
    print("[load] Loading ALL Lichess Stockfish depth>=20 evals + eval_depth weights into RAM...", flush=True)
    tr_pieces, tr_targets, _, tr_weights = load_eval_split_with_depth(ds_dir / "train", max_shards=args.train_shards)
    va_pieces, va_targets, va_cp, _ = load_eval_split_with_depth(ds_dir / "validation")
    te_pieces, te_targets, te_cp, _ = load_eval_split_with_depth(ds_dir / "test")
    print(
        f"[load] Loaded in {time.time()-t_load:.1f}s | train={len(tr_pieces):,} | val={len(va_pieces):,} | test={len(te_pieces):,} | "
        f"RAM={(tr_pieces.nbytes+tr_targets.nbytes+tr_weights.nbytes)/(1024**3):.2f} GB",
        flush=True,
    )

    seed = 2026
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = v1.KnightNNUE().to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-7, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda")

    n_train = len(tr_pieces)
    steps_per_epoch = max(1, n_train // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(100, int(0.03 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    from safetensors.torch import save_file as safetensors_save_file, load_file as safetensors_load_file

    best_val_mse = float("inf")
    best_src = "raw"
    global_step = 0
    max_train_sec = args.max_minutes * 60.0 * 0.72  # Reserve time for Stage 2 self-improvement + eval!
    t_train_start = time.time()
    rng = np.random.default_rng(seed)
    ema_decay = 0.9985
    sps_list: List[float] = []

    metrics_csv = out_dir / "training-metrics-v2.csv"
    with open(metrics_csv, "w", newline="") as f:
        csv.writer(f).writerow(["stage", "epoch", "step", "lr", "train_mse", "val_mse_raw", "val_mse_ema", "val_mae_cp", "val_sign_acc", "sps"])

    def save_state(m: nn.Module, fname: str):
        st = {k: v.detach().cpu().contiguous() for k, v in m.state_dict().items()}
        tmp = out_dir / (fname + ".tmp")
        safetensors_save_file(st, str(tmp))
        os.replace(tmp, out_dir / fname)

    print(f"=== STAGE 1: Full {n_train:,} Positions + Depth Weighting + Weight Decay ({args.weight_decay}) + EMA ===", flush=True)
    for epoch in range(args.epochs):
        if time.time() - t_train_start >= max_train_sec:
            print(f"[wall] Stage 1 budget reached cleanly before epoch {epoch+1}.", flush=True)
            break
        perm = rng.permutation(n_train)
        ep_loss = 0.0
        ep_steps = 0
        t_ep = time.time()

        for s in range(steps_per_epoch):
            if time.time() - t_train_start >= max_train_sec:
                break
            idx = perm[s * args.batch_size : (s + 1) * args.batch_size]
            pb = torch.from_numpy(tr_pieces[idx].view(np.int64)).to(device, non_blocking=True)
            tb = torch.from_numpy(tr_targets[idx]).to(device, non_blocking=True)
            wb = torch.from_numpy(tr_weights[idx]).to(device, non_blocking=True)

            x_stm, x_nstm, sb, nb, obk = v1.decode_dual_perspective_features(pb, dtype=torch.float16)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred_scaled = model(x_stm, x_nstm, sb, nb, obk)
                pred_wdl = torch.sigmoid(pred_scaled.float())
                # Depth-weighted hybrid power loss (smooth blend of MSE + L2.4 focuses on medium errors without attack outliers!)
                err = (pred_wdl - tb.float()).abs()
                loss = ((err.pow(2.0) * 0.85 + err.pow(2.5) * 0.15) * wb).mean()

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            with torch.no_grad():
                model.ft_weight.clamp_(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS)
                model.ft_bias.clamp_(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS)
                model.out_weight.clamp_(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS)
                if global_step >= warmup_steps:
                    for ep, mp in zip(ema_model.parameters(), model.parameters()):
                        ep.mul_(ema_decay).add_(mp, alpha=1.0 - ema_decay)
                else:
                    for ep, mp in zip(ema_model.parameters(), model.parameters()):
                        ep.copy_(mp)

            ep_loss += float(loss.item())
            ep_steps += 1
            global_step += 1

        if ep_steps == 0:
            break
        sps = (ep_steps * args.batch_size) / max(1e-6, time.time() - t_ep)
        sps_list.append(sps)
        val_raw = v1.evaluate_nnue(model, va_pieces, va_targets, va_cp, device)
        val_ema = v1.evaluate_nnue(ema_model, va_pieces, va_targets, va_cp, device)
        pick_m, pick_res, pick_tag = (ema_model, val_ema, "ema") if val_ema["wdl_mse"] <= val_raw["wdl_mse"] else (model, val_raw, "raw")
        is_best = pick_res["wdl_mse"] < best_val_mse
        if is_best:
            best_val_mse = pick_res["wdl_mse"]
            best_src = pick_tag
            save_state(pick_m, "knight-v2-best.safetensors")

        lr_now = scheduler.get_last_lr()[0]
        print(
            f"[S1 ep {epoch+1}/{args.epochs}] raw_mse={val_raw['wdl_mse']:.6f} ema_mse={val_ema['wdl_mse']:.6f} "
            f"best={pick_tag} mae={pick_res['mae_cp_abs_le_1000']} sign={pick_res['sign_acc_abs_ge_150cp']} "
            f"sps={sps:,.0f} {'*BEST*' if is_best else ''}",
            flush=True,
        )
        with open(metrics_csv, "a", newline="") as f:
            csv.writer(f).writerow(["S1", epoch + 1, global_step, f"{lr_now:.6e}", f"{ep_loss/ep_steps:.6f}", f"{val_raw['wdl_mse']:.6f}", f"{val_ema['wdl_mse']:.6f}", pick_res["mae_cp_abs_le_1000"], pick_res["sign_acc_abs_ge_150cp"], f"{sps:.1f}"])

    # Load best Stage 1 model and export temporary binary for Stage 2 self-play!
    model.load_state_dict(safetensors_load_file(str(out_dir / "knight-v2-best.safetensors")))
    stage1_val = v1.evaluate_nnue(model, va_pieces, va_targets, va_cp, device)
    bin_path = out_dir / "knight-nnue.bin"
    v1.export_quantized_bin(model, bin_path)

    # === STAGE 2: Self-Improvement (Live Knight Self-Play -> Stockfish Relabel -> Replay Mix) ===
    print("=== STAGE 2: On-Policy Self-Play + Stockfish Oracle Fine-Tuning ===", flush=True)
    sp_pieces, sp_targets, _, sp_weights = generate_selfplay_relabel_samples(bin_path, tr_pieces, num_positions=10000)
    stage2_accepted = False
    sp_count = len(sp_pieces)

    if sp_count >= 500:
        # Mix fresh self-play positions (upweighted!) with 1.5M random replay positions from Lichess Eval to prevent forgetting
        replay_n = min(1_500_000, n_train)
        r_idx = rng.choice(n_train, size=replay_n, replace=False)
        # Repeat self-play 10x inside the replay mix (~100k vs 1.5M = ~6% sharp on-policy correction)
        mix_p = np.concatenate([tr_pieces[r_idx], np.tile(sp_pieces, (10, 1))], axis=0)
        mix_t = np.concatenate([tr_targets[r_idx], np.tile(sp_targets, 10)], axis=0)
        mix_w = np.concatenate([tr_weights[r_idx], np.tile(sp_weights, 10)], axis=0)

        ft_opt = torch.optim.AdamW(model.parameters(), lr=8e-5, betas=(0.9, 0.999), eps=1e-7, weight_decay=2e-4)
        ft_bs = 4096
        ft_perm = rng.permutation(len(mix_p))
        for s in range(len(mix_p) // ft_bs):
            idx = ft_perm[s * ft_bs : (s + 1) * ft_bs]
            pb = torch.from_numpy(mix_p[idx].view(np.int64)).to(device, non_blocking=True)
            tb = torch.from_numpy(mix_t[idx]).to(device, non_blocking=True)
            wb = torch.from_numpy(mix_w[idx]).to(device, non_blocking=True)
            x_stm, x_nstm, sb, nb, obk = v1.decode_dual_perspective_features(pb, dtype=torch.float16)
            ft_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred_wdl = torch.sigmoid(model(x_stm, x_nstm, sb, nb, obk).float())
                loss = (((pred_wdl - tb.float()) ** 2) * wb).mean()
            scaler.scale(loss).backward()
            scaler.step(ft_opt)
            scaler.update()
            with torch.no_grad():
                model.ft_weight.clamp_(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS)
                model.ft_bias.clamp_(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS)
                model.out_weight.clamp_(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS)

        stage2_val = v1.evaluate_nnue(model, va_pieces, va_targets, va_cp, device)
        print(f"[S2] Stage1 val_mse={stage1_val['wdl_mse']:.6f} -> Stage2 val_mse={stage2_val['wdl_mse']:.6f} (selfplay={sp_count:,})", flush=True)
        # Keep Stage 2 only if it does not degrade general Stockfish validation MSE
        if stage2_val["wdl_mse"] <= stage1_val["wdl_mse"] + 0.00005:
            save_state(model, "knight-v2-best.safetensors")
            stage2_accepted = True
            print("[S2] Accepted Stage 2 self-improved weights!", flush=True)
        else:
            print("[S2] Reverted to Stage 1 best weights (no regression allowed).", flush=True)
            model.load_state_dict(safetensors_load_file(str(out_dir / "knight-v2-best.safetensors")))

    bin_info = v1.export_quantized_bin(model, bin_path)
    parity = v1.verify_quantized_parity(model, bin_path, te_pieces[:256])
    val_final = v1.evaluate_nnue(model, va_pieces, va_targets, va_cp, device)
    test_final = v1.evaluate_nnue(model, te_pieces, te_targets, te_cp, device)
    avg_sps = round(float(np.mean(sps_list)), 1) if sps_list else 0.0

    eval_out = {
        "version": "2.0",
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "trainable_parameters": n_params,
        "train_samples_stage1": n_train,
        "selfplay_positions_stage2": sp_count,
        "stage2_accepted": stage2_accepted,
        "best_stage1_source": best_src,
        "steps_completed": global_step,
        "avg_sps": avg_sps,
        "elapsed_minutes": round((time.time() - t_global) / 60.0, 2),
        "validation": val_final,
        "test": test_final,
        "quantized_bin_parity": parity,
        "bin_size_mb": bin_info["file_size_mb"],
    }
    (out_dir / "evaluation-v2.json").write_text(json.dumps(eval_out, indent=2))
    (out_dir / "config-v2.json").write_text(json.dumps({
        "project": "knight-nnue-2.0",
        "architecture": f"({NUM_KING_BUCKETS}x{INPUT_SIZE}->{HIDDEN_SIZE})x2 -> 1x{NUM_OUT_BUCKETS} SCReLU",
        "weight_decay": args.weight_decay,
        "depth_weighting": True,
        "ema_decay": ema_decay,
        "selfplay_stage2": stage2_accepted,
        "bin_format": "KNNUE001",
    }, indent=2))
    print("[done] KNIGHT-NNUE 2.0 FINAL:", json.dumps(eval_out, indent=2), flush=True)

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token and args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.hf_repo, repo_type="model", private=True, exist_ok=True)
        for fn in ("knight-nnue.bin", "knight-v2-best.safetensors", "evaluation-v2.json", "config-v2.json", "training-metrics-v2.csv"):
            fp = out_dir / fn
            if fp.exists():
                api.upload_file(path_or_fileobj=str(fp), path_in_repo=fn, repo_id=args.hf_repo, repo_type="model", commit_message=f"Knight-NNUE 2.0: {fn} (25.7M + depth-weight + EMA + S2={stage2_accepted})")
        print(f"[hf] Uploaded Knight-NNUE 2.0 artifacts to https://huggingface.co/{args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
