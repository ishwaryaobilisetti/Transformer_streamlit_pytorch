# Transformer Streamlit Explorer

This project implements a Transformer encoder from scratch in PyTorch and wraps it in a Streamlit app for interpretability.

## What is included

- Manual scaled dot-product attention
- Manual multi-head attention
- Sinusoidal and learned positional encodings
- Encoder stack with LayerNorm, residuals, and feed-forward blocks
- Synthetic training pipeline that emits model weights, attention snapshots, entropy logs, and verification artifacts
- Streamlit dashboard with attention heatmaps, entropy visualization, and token attribution

## Run locally

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Run with Docker

```bash
docker compose up --build
```

The app is exposed on port 8501.

## Generated artifacts

- `models/final_model.pth`
- `snapshots/epoch_1_weights.pt`
- `snapshots/final_epoch_weights.pt`
- `logs/training_metrics.csv`
- `verification/attention_output.json`
- `verification/encodings_output.json`
- `reports/attention_head_biography.md`

## Notes

The project uses a small synthetic dataset so the full workflow is deterministic and fast enough to bootstrap inside the container.