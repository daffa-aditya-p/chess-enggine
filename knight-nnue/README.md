# Knight-NNUE 1.0

Stockfish-style Perspective NNUE model trained on Lichess Stockfish `depth >= 20` evaluations from `daffaadityapratama/pawn-dataset-builder`.

- **Architecture:** `(8 King Buckets × 768 → 512) × 2 → SCReLU → 1 × 8 Output Buckets` (~3.15M params)
- **Quantization:** `int16` Feature Transformer (`QA=255`), `int16` Output Weights (`QB=64`), `SCALE=400` (`KNNUE001` binary, ~6.3 MB)
- **Execution:** Remote Colab T4 GPU only (zero local dataset downloads or PyTorch installs in Termux)
