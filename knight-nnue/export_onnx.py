#!/usr/bin/env python3
"""Export Knight-NNUE 1.0 (knight-best.safetensors) to clean dynamic-batch FP32 ONNX (opset 17) & verify parity."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxscript", "onnxruntime", "safetensors", "huggingface_hub"])

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file

HF_REPO = "Daffaadityp/knight-nnue-checkpoints"
work = Path("/content/export_knight")
work.mkdir(parents=True, exist_ok=True)

tok = os.environ["HF_TOKEN"]
api = HfApi(token=tok)

for fn in ("knight-best.safetensors", "config.json", "evaluation.json", "README.md"):
    hf_hub_download(repo_id=HF_REPO, filename=fn, repo_type="model", token=tok, local_dir=str(work))

sys.path.insert(0, "/content")
import train_nnue as tn

base_model = tn.KnightNNUE()
base_model.load_state_dict(load_file(str(work / "knight-best.safetensors")))
base_model.eval()


class KnightNNUEOnnx(nn.Module):
    """ONNX-friendly wrapper with single-bucket Gather + Batched MatMul (no Python control flow)."""

    def __init__(self, m: tn.KnightNNUE):
        super().__init__()
        self.register_buffer("ft_weight", m.ft_weight.detach().float())
        self.register_buffer("ft_bias", m.ft_bias.detach().float())
        self.register_buffer("out_weight", m.out_weight.detach().float())
        self.register_buffer("out_bias", m.out_bias.detach().float())
        self.scale = float(tn.SCALE)

    def forward(
        self,
        x_stm: torch.Tensor,
        x_nstm: torch.Tensor,
        stm_bucket: torch.Tensor,
        nstm_bucket: torch.Tensor,
        out_bucket: torch.Tensor,
    ):
        # Gather only the active king bucket matrix (reads 1/8th of weights!)
        w_stm = self.ft_weight.index_select(0, stm_bucket)      # (B, 768, 512)
        w_nstm = self.ft_weight.index_select(0, nstm_bucket)    # (B, 768, 512)

        acc_stm = torch.bmm(x_stm.unsqueeze(1), w_stm).squeeze(1) + self.ft_bias
        acc_nstm = torch.bmm(x_nstm.unsqueeze(1), w_nstm).squeeze(1) + self.ft_bias

        a_stm = torch.clamp(acc_stm, 0.0, 1.0)
        a_nstm = torch.clamp(acc_nstm, 0.0, 1.0)
        s = torch.cat([a_stm * a_stm, a_nstm * a_nstm], dim=-1)  # (B, 1024)

        ow = self.out_weight.index_select(0, out_bucket)         # (B, 1024)
        ob = self.out_bias.index_select(0, out_bucket)           # (B,)
        eval_scaled = (s * ow).sum(dim=-1) + ob
        eval_cp = eval_scaled * self.scale
        win_prob = torch.sigmoid(eval_scaled)
        return eval_cp, win_prob


wrapper = KnightNNUEOnnx(base_model).eval()

# Test inputs for export & dynamic-batch parity
B = 4
x_s = (torch.rand(B, 768) > 0.97).float()
x_n = (torch.rand(B, 768) > 0.97).float()
sb = torch.tensor([0, 2, 5, 7], dtype=torch.int64)
nb = torch.tensor([7, 1, 3, 0], dtype=torch.int64)
ob = torch.tensor([0, 3, 5, 7], dtype=torch.int64)

onnx_path = Path("/content/knight-nnue.onnx")
torch.onnx.export(
    wrapper,
    (x_s, x_n, sb, nb, ob),
    str(onnx_path),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["x_stm", "x_nstm", "stm_bucket", "nstm_bucket", "out_bucket"],
    output_names=["eval_cp", "win_prob"],
    dynamic_axes={
        "x_stm": {0: "batch"},
        "x_nstm": {0: "batch"},
        "stm_bucket": {0: "batch"},
        "nstm_bucket": {0: "batch"},
        "out_bucket": {0: "batch"},
        "eval_cp": {0: "batch"},
        "win_prob": {0: "batch"},
    },
    dynamo=False,
)

# Verify numerical parity across B=1 and B=16 against original base_model
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
for test_b in (1, 16):
    tx_s = (torch.rand(test_b, 768) > 0.97).float()
    tx_n = (torch.rand(test_b, 768) > 0.97).float()
    tsb = torch.randint(0, 8, (test_b,), dtype=torch.int64)
    tnb = torch.randint(0, 8, (test_b,), dtype=torch.int64)
    tob = torch.randint(0, 8, (test_b,), dtype=torch.int64)
    with torch.no_grad():
        ref_scaled = base_model(tx_s, tx_n, tsb, tnb, tob)
        ref_cp = (ref_scaled * tn.SCALE).numpy()
        ref_wp = torch.sigmoid(ref_scaled).numpy()
    ort_cp, ort_wp = sess.run(None, {
        "x_stm": tx_s.numpy(),
        "x_nstm": tx_n.numpy(),
        "stm_bucket": tsb.numpy(),
        "nstm_bucket": tnb.numpy(),
        "out_bucket": tob.numpy(),
    })
    d_cp = float(np.max(np.abs(ref_cp - ort_cp)))
    d_wp = float(np.max(np.abs(ref_wp - ort_wp)))
    print(f"[parity B={test_b}] max_diff_cp={d_cp:.2e} | max_diff_wp={d_wp:.2e}")
    assert d_cp < 1e-2 and d_wp < 1e-5, f"Parity mismatch at B={test_b}!"

# Benchmark B=1 CPU latency
feed1 = {
    "x_stm": x_s[:1].numpy(),
    "x_nstm": x_n[:1].numpy(),
    "stm_bucket": sb[:1].numpy(),
    "nstm_bucket": nb[:1].numpy(),
    "out_bucket": ob[:1].numpy(),
}
for _ in range(20):
    sess.run(None, feed1)
t0 = time.perf_counter()
iters = 200
for _ in range(iters):
    sess.run(None, feed1)
avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
size_mb = onnx_path.stat().st_size / (1024 ** 2)
print(f"[onnx] {onnx_path} ({size_mb:.2f} MB) | CPU B=1 avg latency={avg_ms:.2f} ms")

# Append ONNX info to HF README and upload
readme_path = work / "README.md"
readme_txt = readme_path.read_text()
if "knight-nnue.onnx" not in readme_txt:
    readme_txt += f"""
## ONNX Export (`knight-nnue.onnx`)
- **Format:** FP32, opset 17, dynamic batch `B`, single-bucket `Gather` + `MatMul` (`{size_mb:.2f} MB`)
- **Inputs:** `x_stm [B, 768]` (float32), `x_nstm [B, 768]` (float32), `stm_bucket [B]` (int64), `nstm_bucket [B]` (int64), `out_bucket [B]` (int64)
- **Outputs:** `eval_cp [B]` (float32, side-to-move centipawns), `win_prob [B]` (float32, sigmoid win probability)
- **Parity verified vs PyTorch:** `max_diff_cp={d_cp:.2e}`, `max_diff_wp={d_wp:.2e}`
- **CPU `B=1` latency (Colab CPU):** `{avg_ms:.2f} ms`
"""
    readme_path.write_text(readme_txt)

api.upload_file(path_or_fileobj=str(onnx_path), path_in_repo="knight-nnue.onnx", repo_id=HF_REPO, repo_type="model", commit_message="Add verified dynamic-batch knight-nnue.onnx (opset 17)")
api.upload_file(path_or_fileobj=str(readme_path), path_in_repo="README.md", repo_id=HF_REPO, repo_type="model", commit_message="Document knight-nnue.onnx in README.md")
print(f"[hf] Uploaded knight-nnue.onnx & updated README.md on https://huggingface.co/{HF_REPO}")
