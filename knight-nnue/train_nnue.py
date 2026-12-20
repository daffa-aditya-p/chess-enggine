#!/usr/bin/env python3
"""
Knight-NNUE 1.0 — Stockfish-style Perspective NNUE Trainer (Colab T4)
Architecture: (8 King Buckets x 768 -> 512) x 2 -> 1 x 8 Output Buckets (SCReLU)
Quantization: int16 Feature Transformer (QA=255), int16 Output Layer (QB=64), SCALE=400

Trains on Lichess Stockfish depth>=20 evaluations from daffaadityapratama/pawn-dataset-builder.
Never downloads heavy datasets to Termux; runs entirely inside remote Colab T4 VM.
"""

from __future__ import annotations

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

# ---------------------------------------------------------------------------
# 1. Constants matching Pawn 1.0 Dataset Schema v1.0.0
# ---------------------------------------------------------------------------

SOURCE_LICHESS_EVAL = 0
MASK_SCALAR_VALUE = 1 << 2
INT32_MIN = -2147483648

NUM_KING_BUCKETS = 8
INPUT_SIZE = 768  # 12 piece planes x 64 squares
HIDDEN_SIZE = 512
NUM_OUT_BUCKETS = 8

QA = 255
QB = 64
SCALE = 400
MAX_WEIGHT_ABS = 1.98  # Guarantees int16 accumulator safety: 32 * 1.98 * 255 = 16156 < 32767

DATASET_KERNEL = "daffaadityapratama/pawn-dataset-builder"
HF_REPO_DEFAULT = "Daffaadityp/knight-nnue-checkpoints"


# ---------------------------------------------------------------------------
# 2. Vectorized GPU Feature Extraction (8 Horizontal-Mirrored King Buckets)
# ---------------------------------------------------------------------------

_BIT_SHIFTS_CACHE: Dict[torch.device, torch.Tensor] = {}
_SQ_IDX_CACHE: Dict[torch.device, torch.Tensor] = {}
_MIRROR_MAP_CACHE: Dict[torch.device, torch.Tensor] = {}
_FLIP_PIECE_CACHE: Dict[torch.device, torch.Tensor] = {}
_BUCKET_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_luts(device: torch.device):
    if device not in _BIT_SHIFTS_CACHE:
        _BIT_SHIFTS_CACHE[device] = torch.arange(64, device=device, dtype=torch.int64)
        _SQ_IDX_CACHE[device] = torch.arange(64, device=device, dtype=torch.int64)
        # Mirror horizontally across files (sq ^ 7)
        _MIRROR_MAP_CACHE[device] = torch.arange(64, device=device, dtype=torch.int64) ^ 7
        # Swap own (0..5) <-> opp (6..11)
        _FLIP_PIECE_CACHE[device] = torch.tensor(
            [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5], device=device, dtype=torch.int64
        )
        # Symmetric 8 king buckets: (rank // 2) * 2 + (min(file, 7 - file) // 2)
        lut = []
        for sq in range(64):
            r, f = divmod(sq, 8)
            mf = min(f, 7 - f)
            bucket = (r // 2) * 2 + (mf // 2)
            lut.append(bucket)
        _BUCKET_LUT_CACHE[device] = torch.tensor(lut, device=device, dtype=torch.int64)
    return (
        _BIT_SHIFTS_CACHE[device],
        _SQ_IDX_CACHE[device],
        _MIRROR_MAP_CACHE[device],
        _FLIP_PIECE_CACHE[device],
        _BUCKET_LUT_CACHE[device],
    )


def decode_dual_perspective_features(
    pieces_i64: torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    From canonical White-to-move bitboards pieces_i64 (B, 12):
    Returns:
      x_stm:       (B, 768) float tensor (horizontally mirrored if own king file >= 4)
      x_nstm:      (B, 768) float tensor (vertically flipped, colors swapped, mirrored if opp king file >= 4)
      stm_bucket:  (B,) long in [0, 7]
      nstm_bucket: (B,) long in [0, 7]
      out_bucket:  (B,) long in [0, 7] based on total piece count
    """
    bsz = pieces_i64.shape[0]
    dev = pieces_i64.device
    bit_shifts, sq_idx, mirror_map, flip_piece, bucket_lut = _get_luts(dev)

    # Unpack bitboards: (B, 12, 64)
    occ = ((pieces_i64.unsqueeze(-1) >> bit_shifts.view(1, 1, 64)) & 1)  # int64 0/1

    # Total piece count -> material output bucket [0..7]
    piece_cnt = occ.sum(dim=(1, 2))
    out_bucket = ((piece_cnt - 2) // 4).clamp(0, NUM_OUT_BUCKETS - 1)

    # Own king (plane 5) & opponent king (plane 11) in canonical White-to-move coords
    # argmax finds the single set bit (0..63)
    stm_king_sq = occ[:, 5, :].argmax(dim=-1)          # (B,)
    opp_king_sq_raw = occ[:, 11, :].argmax(dim=-1)     # (B,)
    nstm_king_sq = opp_king_sq_raw ^ 56                # vertically flipped for opponent perspective

    stm_bucket = bucket_lut[stm_king_sq]
    nstm_bucket = bucket_lut[nstm_king_sq]

    # Horizontal mirroring flags (flip files if king file >= 4)
    stm_mirror = (stm_king_sq & 7) >= 4                # (B,) bool
    nstm_mirror = (nstm_king_sq & 7) >= 4              # (B,) bool

    # Side-to-move view: (B, 12, 64) -> optionally mirror files (sq ^ 7)
    occ_stm = occ.to(dtype)
    if torch.any(stm_mirror):
        occ_stm_m = occ_stm[:, :, mirror_map]
        occ_stm = torch.where(stm_mirror.view(bsz, 1, 1), occ_stm_m, occ_stm)
    x_stm = occ_stm.reshape(bsz, INPUT_SIZE)

    # Non-side-to-move view: swap colors & flip ranks (sq ^ 56), then optionally mirror files
    vflip_map = sq_idx ^ 56
    occ_nstm = occ[:, flip_piece, :][:, :, vflip_map].to(dtype)
    if torch.any(nstm_mirror):
        occ_nstm_m = occ_nstm[:, :, mirror_map]
        occ_nstm = torch.where(nstm_mirror.view(bsz, 1, 1), occ_nstm_m, occ_nstm)
    x_nstm = occ_nstm.reshape(bsz, INPUT_SIZE)

    return x_stm, x_nstm, stm_bucket, nstm_bucket, out_bucket


# ---------------------------------------------------------------------------
# 3. Knight-NNUE Model Definition
# ---------------------------------------------------------------------------

class KnightNNUE(nn.Module):
    """
    Stockfish-style perspective NNUE:
      (8 king buckets x 768 -> 512) x 2 -> SCReLU -> (1024 -> 1 x 8 material buckets)
    Uses grouped Tensor Core matmuls per king bucket during training for maximum T4 speed.
    """

    def __init__(
        self,
        num_king_buckets: int = NUM_KING_BUCKETS,
        input_size: int = INPUT_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        num_out_buckets: int = NUM_OUT_BUCKETS,
    ):
        super().__init__()
        self.num_king_buckets = num_king_buckets
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_out_buckets = num_out_buckets

        # Shared feature transformer across both perspectives
        self.ft_weight = nn.Parameter(torch.empty(num_king_buckets, input_size, hidden_size))
        self.ft_bias = nn.Parameter(torch.zeros(hidden_size))
        nn.init.normal_(self.ft_weight, mean=0.0, std=1.0 / math.sqrt(input_size))

        # Output weights indexed by material bucket [0..7]
        self.out_weight = nn.Parameter(torch.empty(num_out_buckets, hidden_size * 2))
        self.out_bias = nn.Parameter(torch.zeros(num_out_buckets))
        nn.init.normal_(self.out_weight, mean=0.0, std=1.0 / math.sqrt(hidden_size * 2))

    def _ft_forward_bucketed(self, x: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], self.hidden_size), device=x.device, dtype=x.dtype)
        for k in range(self.num_king_buckets):
            mask = buckets == k
            if torch.any(mask):
                out[mask] = x[mask] @ self.ft_weight[k].to(x.dtype)
        return out + self.ft_bias.to(x.dtype)

    def forward(
        self,
        x_stm: torch.Tensor,
        x_nstm: torch.Tensor,
        stm_bucket: torch.Tensor,
        nstm_bucket: torch.Tensor,
        out_bucket: torch.Tensor,
    ) -> torch.Tensor:
        acc_stm = self._ft_forward_bucketed(x_stm, stm_bucket)
        acc_nstm = self._ft_forward_bucketed(x_nstm, nstm_bucket)

        # SCReLU activation in [0, 1]
        a_stm = torch.clamp(acc_stm, 0.0, 1.0)
        a_nstm = torch.clamp(acc_nstm, 0.0, 1.0)
        s = torch.cat([a_stm * a_stm, a_nstm * a_nstm], dim=-1)  # (B, 1024)

        w_out = self.out_weight[out_bucket].to(s.dtype)
        b_out = self.out_bias[out_bucket].to(s.dtype)
        eval_scaled = (s * w_out).sum(dim=-1) + b_out
        return eval_scaled  # cp = eval_scaled * SCALE


# ---------------------------------------------------------------------------
# 4. Quantized int16 Exporter & Exact Parity Verifier
# ---------------------------------------------------------------------------

def export_quantized_bin(model: KnightNNUE, dst: Path) -> Dict[str, float]:
    """
    Export KnightNNUE to compact little-endian int16 binary format (KNNUE001).
    Layout:
      Header (40 bytes):
        magic[8] = b"KNNUE001"
        uint32: num_king_buckets, input_size, hidden_size, num_out_buckets, qa, qb, scale, reserved
      Weights:
        ft_weight:  int16[num_king_buckets, input_size, hidden_size] (scale = QA)
        ft_bias:    int16[hidden_size]                               (scale = QA)
        out_weight: int16[num_out_buckets, hidden_size * 2]          (scale = QB)
        out_bias:   int32[num_out_buckets]                           (scale = QA * QA * QB)
    Inference note:
      Use int64 accumulation:
        acc = sum_features(ft_weight[bucket, feat]) + ft_bias
        a_q = clamp(acc, 0, QA)
        raw = sum(a_q * a_q * out_weight[out_bucket]) + out_bias[out_bucket]
        cp  = raw * SCALE / (QA * QA * QB)
    """
    with torch.no_grad():
        ft_w_q = torch.clamp(model.ft_weight.float(), -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).mul(QA).round().to(torch.int16).cpu().numpy()
        ft_b_q = torch.clamp(model.ft_bias.float(), -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).mul(QA).round().to(torch.int16).cpu().numpy()
        out_w_q = torch.clamp(model.out_weight.float(), -MAX_WEIGHT_ABS, MAX_WEIGHT_ABS).mul(QB).round().to(torch.int16).cpu().numpy()
        out_b_q = model.out_bias.float().mul(QA * QA * QB).round().to(torch.int32).cpu().numpy()

    tmp = dst.with_suffix(".bin.tmp")
    with open(tmp, "wb") as f:
        f.write(b"KNNUE001")
        f.write(
            struct.pack(
                "<8I",
                model.num_king_buckets,
                model.input_size,
                model.hidden_size,
                model.num_out_buckets,
                QA,
                QB,
                SCALE,
                0,
            )
        )
        f.write(ft_w_q.tobytes())
        f.write(ft_b_q.tobytes())
        f.write(out_w_q.tobytes())
        f.write(out_b_q.tobytes())
    os.replace(tmp, dst)

    size_mb = dst.stat().st_size / (1024 ** 2)
    return {"file_size_mb": round(size_mb, 3)}


def verify_quantized_parity(model: KnightNNUE, bin_path: Path, pieces_sample: np.ndarray) -> Dict[str, float]:
    """Compare FP32 PyTorch output vs exact integer int16/int32/int64 NNUE binary inference."""
    raw_bytes = bin_path.read_bytes()
    assert raw_bytes[:8] == b"KNNUE001"
    kb, inp, hid, ob, qa, qb, scale, _ = struct.unpack("<8I", raw_bytes[8:40])
    offset = 40

    n_ftw = kb * inp * hid
    ft_w_q = np.frombuffer(raw_bytes, dtype=np.int16, count=n_ftw, offset=offset).reshape(kb, inp, hid)
    offset += n_ftw * 2

    ft_b_q = np.frombuffer(raw_bytes, dtype=np.int16, count=hid, offset=offset)
    offset += hid * 2

    n_ow = ob * hid * 2
    out_w_q = np.frombuffer(raw_bytes, dtype=np.int16, count=n_ow, offset=offset).reshape(ob, hid * 2)
    offset += n_ow * 2

    out_b_q = np.frombuffer(raw_bytes, dtype=np.int32, count=ob, offset=offset)
    offset += ob * 4
    assert offset == len(raw_bytes), f"Unexpected trailing bytes: {len(raw_bytes) - offset}"

    device = next(model.parameters()).device
    pieces_t = torch.from_numpy(pieces_sample.view(np.int64)).to(device)
    x_stm, x_nstm, sb, nb, obk = decode_dual_perspective_features(pieces_t, dtype=torch.float32)
    with torch.no_grad():
        fp_cp = (model(x_stm, x_nstm, sb, nb, obk) * scale).cpu().numpy()

    xs_np = x_stm.cpu().numpy().astype(np.int32)
    xn_np = x_nstm.cpu().numpy().astype(np.int32)
    sb_np = sb.cpu().numpy()
    nb_np = nb.cpu().numpy()
    obk_np = obk.cpu().numpy()

    q_cp = np.empty(len(pieces_sample), dtype=np.float64)
    denom = float(qa * qa * qb)
    for i in range(len(pieces_sample)):
        # Exact int16 accumulator sum via sparse indices (matches C++/Rust incremental accumulator)
        f_stm = np.nonzero(xs_np[i])[0]
        f_nstm = np.nonzero(xn_np[i])[0]
        acc_s = ft_b_q.astype(np.int32) + ft_w_q[sb_np[i], f_stm].astype(np.int32).sum(axis=0)
        acc_n = ft_b_q.astype(np.int32) + ft_w_q[nb_np[i], f_nstm].astype(np.int32).sum(axis=0)
        assert np.all(acc_s >= -32768) and np.all(acc_s <= 32767), "int16 overflow in stm accumulator!"
        assert np.all(acc_n >= -32768) and np.all(acc_n <= 32767), "int16 overflow in nstm accumulator!"

        a_s = np.clip(acc_s, 0, qa).astype(np.int64)
        a_n = np.clip(acc_n, 0, qa).astype(np.int64)
        s_q = np.concatenate([a_s * a_s, a_n * a_n])
        raw_out = int(np.dot(s_q, out_w_q[obk_np[i]].astype(np.int64))) + int(out_b_q[obk_np[i]])
        q_cp[i] = raw_out * scale / denom

    diff = np.abs(fp_cp - q_cp)
    corr = float(np.corrcoef(fp_cp, q_cp)[0, 1]) if len(fp_cp) > 1 else 1.0
    return {
        "parity_samples": int(len(pieces_sample)),
        "mae_cp": round(float(diff.mean()), 3),
        "max_err_cp": round(float(diff.max()), 3),
        "correlation": round(corr, 6),
    }


# ---------------------------------------------------------------------------
# 5. Fast Minimal Dataset Download & In-RAM Loading
# ---------------------------------------------------------------------------

def download_nnue_shards(data_root: Path, num_train_shards: int) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    needed_regex = r"(pieces|scalar_value|raw_cp|raw_mate|source_id|target_mask)\.npy$"
    train_dir = data_root / "pawn_dataset" / "train"
    existing = len(list(train_dir.glob("shard_*"))) if train_dir.exists() else 0

    if existing < num_train_shards or not (data_root / "pawn_dataset" / "READY").exists():
        # Match shard_00000..shard_{num_train_shards-1} + validation/ + test/ (excluding test/tactical)
        if num_train_shards >= 343:
            shard_pat = r"train/shard_[0-9]{5}/"
        elif num_train_shards == 200:
            shard_pat = r"train/shard_00[0-1][0-9]{2}/"
        elif num_train_shards == 150:
            shard_pat = r"train/shard_00(0[0-9]{2}|1[0-4][0-9])/"
        else:
            shard_pat = r"train/(" + "|".join(f"shard_{i:05d}" for i in range(num_train_shards)) + r")/"

        pat = rf"(READY|manifest\.json|statistics\.json|validation/.*{needed_regex}|test/shard_.*/.*{needed_regex}|{shard_pat}.*{needed_regex})"
        print(f"[download] Fetching minimal NNUE arrays (~{num_train_shards} train shards, existing={existing})...", flush=True)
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
                    timeout=1200,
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


def load_eval_split_ram(split_dir: Path, max_shards: int | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load only Lichess Stockfish depth>=20 evaluation samples into contiguous RAM arrays."""
    shards = sorted(split_dir.glob("shard_*"))
    if max_shards is not None:
        shards = shards[:max_shards]

    pieces_list = []
    target_list = []
    cp_list = []
    total = 0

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
        # Keep finite targets only
        ok = np.isfinite(sv) & (sv >= 0.0) & (sv <= 1.0)
        pieces_list.append(pieces[ok])
        target_list.append(sv[ok])
        cp_list.append(rcp[ok])
        total += int(ok.sum())

    assert total > 0, f"No valid Lichess eval positions found in {split_dir}"
    return (
        np.concatenate(pieces_list, axis=0),
        np.concatenate(target_list, axis=0),
        np.concatenate(cp_list, axis=0),
    )


# ---------------------------------------------------------------------------
# 6. Training & Evaluation Loop
# ---------------------------------------------------------------------------

def evaluate_nnue(
    model: KnightNNUE,
    pieces_np: np.ndarray,
    targets_np: np.ndarray,
    raw_cp_np: np.ndarray,
    device: torch.device,
    batch_size: int = 16384,
) -> Dict[str, float]:
    model.eval()
    n = len(pieces_np)
    wdl_mse_sum = 0.0
    cp_ae_sum = 0.0
    cp_cnt = 0
    correct_sign = 0
    sign_cnt = 0

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            pb = torch.from_numpy(pieces_np[start:end].view(np.int64)).to(device, non_blocking=True)
            tb = torch.from_numpy(targets_np[start:end]).to(device, non_blocking=True)
            x_stm, x_nstm, sb, nb, obk = decode_dual_perspective_features(pb, dtype=torch.float16)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred_scaled = model(x_stm, x_nstm, sb, nb, obk).float()
            pred_wdl = torch.sigmoid(pred_scaled)
            wdl_mse_sum += float(((pred_wdl - tb) ** 2).sum().item())

            rcp = raw_cp_np[start:end]
            valid_cp = (rcp != INT32_MIN) & (np.abs(rcp) <= 1000)
            if np.any(valid_cp):
                p_cp = pred_scaled.cpu().numpy()[valid_cp] * SCALE
                t_cp = rcp[valid_cp].astype(np.float32)
                cp_ae_sum += float(np.abs(p_cp - t_cp).sum())
                cp_cnt += int(valid_cp.sum())

            decisive = (rcp != INT32_MIN) & (np.abs(rcp) >= 150)
            if np.any(decisive):
                p_cp_d = pred_scaled.cpu().numpy()[decisive]
                t_cp_d = rcp[decisive]
                correct_sign += int(np.sum((p_cp_d > 0) == (t_cp_d > 0)))
                sign_cnt += int(decisive.sum())

    model.train()
    return {
        "samples": int(n),
        "wdl_mse": round(wdl_mse_sum / max(1, n), 6),
        "mae_cp_abs_le_1000": round(cp_ae_sum / max(1, cp_cnt), 2) if cp_cnt else None,
        "sign_acc_abs_ge_150cp": round(correct_sign / max(1, sign_cnt), 5) if sign_cnt else None,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/content/knight_data")
    parser.add_argument("--output-dir", default="/content/knight_out")
    parser.add_argument("--train-shards", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-3)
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

    ds_dir = download_nnue_shards(data_root, args.train_shards)

    t_load = time.time()
    print("[load] Loading Lichess Stockfish depth>=20 evaluations into RAM...", flush=True)
    tr_pieces, tr_targets, _ = load_eval_split_ram(ds_dir / "train", max_shards=args.train_shards)
    va_pieces, va_targets, va_cp = load_eval_split_ram(ds_dir / "validation")
    te_pieces, te_targets, te_cp = load_eval_split_ram(ds_dir / "test")
    print(
        f"[load] Loaded in {time.time() - t_load:.1f}s | train={len(tr_pieces):,} | "
        f"val={len(va_pieces):,} | test={len(te_pieces):,} | "
        f"train_RAM={(tr_pieces.nbytes + tr_targets.nbytes)/(1024**3):.2f} GB",
        flush=True,
    )

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = KnightNNUE().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] Knight-NNUE ({NUM_KING_BUCKETS}x{INPUT_SIZE}->{HIDDEN_SIZE})x2 -> 1x{NUM_OUT_BUCKETS} | params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-7, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")

    n_train = len(tr_pieces)
    steps_per_epoch = max(1, n_train // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(50, int(0.03 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return 0.01 + 0.99 * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    metrics_csv = out_dir / "training-metrics.csv"
    with open(metrics_csv, "w", newline="") as f:
        csv.writer(f).writerow(["timestamp", "epoch", "step", "lr", "train_wdl_mse", "val_wdl_mse", "val_mae_cp", "val_sign_acc", "sps"])

    best_val_mse = float("inf")
    global_step = 0
    max_train_sec = args.max_minutes * 60.0
    t_train_start = time.time()
    rng = np.random.default_rng(seed)
    measured_sps_list: List[float] = []

    from safetensors.torch import save_file as safetensors_save_file

    def save_best():
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        tmp = out_dir / "knight-best.safetensors.tmp"
        safetensors_save_file(state, str(tmp))
        os.replace(tmp, out_dir / "knight-best.safetensors")

    for epoch in range(args.epochs):
        if time.time() - t_train_start >= max_train_sec:
            print(f"[wall] Time budget ({args.max_minutes} min) reached cleanly before epoch {epoch}.", flush=True)
            break
        perm = rng.permutation(n_train)
        ep_loss_sum = 0.0
        ep_steps = 0
        t_ep = time.time()

        for s in range(steps_per_epoch):
            if time.time() - t_train_start >= max_train_sec:
                print(f"[wall] Time budget reached cleanly at epoch {epoch}, step {global_step}.", flush=True)
                break
            idx = perm[s * args.batch_size : (s + 1) * args.batch_size]
            pb = torch.from_numpy(tr_pieces[idx].view(np.int64)).to(device, non_blocking=True)
            tb = torch.from_numpy(tr_targets[idx]).to(device, non_blocking=True)

            x_stm, x_nstm, sb, nb, obk = decode_dual_perspective_features(pb, dtype=torch.float16)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred_scaled = model(x_stm, x_nstm, sb, nb, obk)
                pred_wdl = torch.sigmoid(pred_scaled.float())
                loss = F.mse_loss(pred_wdl, tb.float())

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            # Clamp weights safely for int16 accumulator parity
            with torch.no_grad():
                model.ft_weight.clamp_(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS)
                model.ft_bias.clamp_(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS)
                model.out_weight.clamp_(-MAX_WEIGHT_ABS, MAX_WEIGHT_ABS)

            ep_loss_sum += float(loss.item())
            ep_steps += 1
            global_step += 1

        if ep_steps == 0:
            break
        dt_ep = max(1e-6, time.time() - t_ep)
        sps = (ep_steps * args.batch_size) / dt_ep
        measured_sps_list.append(sps)
        train_mse = ep_loss_sum / ep_steps
        val_res = evaluate_nnue(model, va_pieces, va_targets, va_cp, device)
        lr_now = scheduler.get_last_lr()[0]

        is_best = val_res["wdl_mse"] < best_val_mse
        if is_best:
            best_val_mse = val_res["wdl_mse"]
            save_best()

        print(
            f"[epoch {epoch+1}/{args.epochs}] step={global_step:,} lr={lr_now:.2e} "
            f"train_mse={train_mse:.6f} val_mse={val_res['wdl_mse']:.6f} "
            f"val_mae_cp={val_res['mae_cp_abs_le_1000']} val_sign={val_res['sign_acc_abs_ge_150cp']} "
            f"sps={sps:,.0f} {'*BEST*' if is_best else ''}",
            flush=True,
        )
        with open(metrics_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                dt.datetime.now(dt.timezone.utc).isoformat(),
                epoch + 1,
                global_step,
                f"{lr_now:.6e}",
                f"{train_mse:.6f}",
                f"{val_res['wdl_mse']:.6f}",
                val_res["mae_cp_abs_le_1000"],
                val_res["sign_acc_abs_ge_150cp"],
                f"{sps:.1f}",
            ])

    # Load best weights for final export & verification
    from safetensors.torch import load_file as safetensors_load_file
    if (out_dir / "knight-best.safetensors").exists():
        model.load_state_dict(safetensors_load_file(str(out_dir / "knight-best.safetensors")))

    final_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save_file(final_state, str(out_dir / "knight-final.safetensors"))

    bin_path = out_dir / "knight-nnue.bin"
    bin_info = export_quantized_bin(model, bin_path)
    parity = verify_quantized_parity(model, bin_path, te_pieces[:256])

    val_final = evaluate_nnue(model, va_pieces, va_targets, va_cp, device)
    test_final = evaluate_nnue(model, te_pieces, te_targets, te_cp, device)

    avg_sps = round(float(np.mean(measured_sps_list)), 1) if measured_sps_list else 0.0
    cfg_out = {
        "project": "knight-nnue-1.0",
        "architecture": f"({NUM_KING_BUCKETS}x{INPUT_SIZE}->{HIDDEN_SIZE})x2 -> 1x{NUM_OUT_BUCKETS} SCReLU",
        "trainable_parameters": n_params,
        "quantization": {"qa": QA, "qb": QB, "scale": SCALE, "max_weight_abs": MAX_WEIGHT_ABS},
        "train_samples": n_train,
        "train_shards": args.train_shards,
        "batch_size": args.batch_size,
        "steps_completed": global_step,
        "avg_sps": avg_sps,
        "elapsed_minutes": round((time.time() - t_global) / 60.0, 2),
        "bin_format": "KNNUE001",
        "bin_size_mb": bin_info["file_size_mb"],
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2))

    eval_out = {
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "trainable_parameters": n_params,
        "train_samples": n_train,
        "steps_completed": global_step,
        "avg_sps": avg_sps,
        "validation": val_final,
        "test": test_final,
        "quantized_bin_parity": parity,
        "bin_size_mb": bin_info["file_size_mb"],
    }
    (out_dir / "evaluation.json").write_text(json.dumps(eval_out, indent=2))

    readme = f"""---
library_name: pytorch
tags:
- chess
- nnue
- stockfish-distillation
- int16-quantized
---

# Knight-NNUE 1.0

Stockfish-style **Perspective NNUE** trained on `{n_train:,}` unique Lichess Stockfish evaluations (`depth >= 20`) from `daffaadityapratama/pawn-dataset-builder`.

## Architecture
- **Topology:** `({NUM_KING_BUCKETS} King Buckets × {INPUT_SIZE} → {HIDDEN_SIZE}) × 2 → SCReLU → 1 × {NUM_OUT_BUCKETS} Output Buckets`
- **Parameters:** `{n_params:,}`
- **Horizontal Mirroring:** If a perspective's king is on files `e..h`, files are mirrored (`sq ^ 7`).
- **King Bucket Formula:** `(rank // 2) * 2 + (min(file, 7 - file) // 2)` (`0..7`).
- **Material Output Bucket:** `clamp((total_pieces - 2) // 4, 0, 7)`.
- **Quantization:** `int16` Feature Transformer (`QA={QA}`), `int16` Output Weights (`QB={QB}`), `int32` Output Bias (`QA²·QB`), `SCALE={SCALE}` (`knight-nnue.bin` size: **{bin_info['file_size_mb']} MB**).

## Offline Evaluation
| Split | Samples | WDL MSE | MAE cp (`|cp|<=1000`) | Sign Acc (`|cp|>=150`) |
| --- | ---: | ---: | ---: | ---: |
| `validation` | {val_final['samples']:,} | {val_final['wdl_mse']:.6f} | {val_final['mae_cp_abs_le_1000']} cp | {val_final['sign_acc_abs_ge_150cp']*100:.2f}% |
| `test` | {test_final['samples']:,} | {test_final['wdl_mse']:.6f} | {test_final['mae_cp_abs_le_1000']} cp | {test_final['sign_acc_abs_ge_150cp']*100:.2f}% |

## Quantized `int16` vs FP32 Parity (`{parity['parity_samples']}` test positions)
- **MAE:** `{parity['mae_cp']} cp`
- **Max Error:** `{parity['max_err_cp']} cp`
- **Correlation:** `{parity['correlation']}`

## Binary Format (`KNNUE001`)
1. `8 bytes`: ASCII magic `KNNUE001`
2. `32 bytes`: 8 × `uint32` LE `(num_king_buckets, input_size, hidden_size, num_out_buckets, qa, qb, scale, reserved)`
3. `ft_weight`: `int16[8, 768, 512]` LE (`scale = QA`)
4. `ft_bias`: `int16[512]` LE (`scale = QA`)
5. `out_weight`: `int16[8, 1024]` LE (`scale = QB`)
6. `out_bias`: `int32[8]` LE (`scale = QA * QA * QB`)

Accumulate `a_q = clamp(acc, 0, QA)` in `int64`: `cp = (dot(a_q * a_q, out_w) + out_b) * SCALE / (QA * QA * QB)`.

> Note: No Elo rating is claimed without actual Alpha-Beta match benchmarks (e.g., `cutechess-cli`).
"""
    (out_dir / "README.md").write_text(readme)

    print("[done] Final evaluation:", json.dumps(eval_out, indent=2), flush=True)

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token and args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.hf_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.hf_repo,
            repo_type="model",
            commit_message=f"Knight-NNUE 1.0 ({n_train:,} eval pos, val_mse={val_final['wdl_mse']:.6f}, bin={bin_info['file_size_mb']} MB)",
        )
        print(f"[hf] Uploaded artifacts to https://huggingface.co/{args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
