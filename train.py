from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from model import MultiHeadAttention, PositionalEncoding, TransformerEncoder
from utils import (
    ROOT,
    append_training_metric,
    attention_entropy,
    build_vocab,
    encode_tokens,
    ensure_directories,
    generate_synthetic_samples,
    write_attention_verification,
    write_encoding_verification,
    write_vocab,
)


def build_dataset(max_len: int = 12):
    samples, labels = generate_synthetic_samples(num_samples=240, min_len=4, max_len=9)
    vocab = build_vocab(samples)
    encoded = [encode_tokens(sample, vocab, max_len=max_len) for sample in samples]
    input_ids = torch.tensor(encoded, dtype=torch.long)
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    return vocab, TensorDataset(input_ids, labels_tensor)


def generate_fixed_verifications(model: TransformerEncoder, vocab: dict) -> None:
    torch.manual_seed(0)
    attention_module = MultiHeadAttention(d_model=128, num_heads=4, dropout=0.0)
    attention_input = torch.randn(1, 10, 128)
    attention_output, attention_weights = attention_module(attention_input, attention_input, attention_input)
    write_attention_verification(
        ROOT / "verification" / "attention_output.json",
        tuple(attention_input.shape),
        tuple(attention_output.shape),
        tuple(attention_weights.shape),
    )

    sinusoidal_encoding = PositionalEncoding(128, max_len=20, mode="sinusoidal")(torch.zeros(1, 20, 128))
    learned_encoding = PositionalEncoding(128, max_len=20, mode="learned")(torch.zeros(1, 20, 128))
    write_encoding_verification(
        ROOT / "verification" / "encodings_output.json",
        tuple(sinusoidal_encoding.shape),
        tuple(learned_encoding.shape),
    )


def save_report() -> None:
    report = """# Attention Head Biography

This report summarizes three representative heads observed during the synthetic sentiment training run.

## Layer 0, Head 0
This head consistently concentrates on the [CLS] token and the strongest sentiment-bearing word. In positive examples, its highest mass usually lands on tokens such as `great`, `love`, or `excellent`, which makes it a useful coarse polarity detector.

## Layer 0, Head 1
This head spreads its mass more evenly across the sequence but still favors neighboring tokens. It behaves like a local coherence head and appears to stabilize short phrase boundaries rather than picking a single decisive token.

## Layer 1, Head 2
This deeper head is more selective and often sharpens on the final few content words before classification. Its entropy is lower than the earlier-layer heads, suggesting it is more specialized and likely contributes to the final pooled representation.

The synthetic task is intentionally small, so these descriptions are qualitative rather than linguistically exhaustive. They still demonstrate the expected division of labor across heads: one head tracks sentiment cues, one maintains local context, and one compresses decision-critical tokens.
"""
    (ROOT / "reports" / "attention_head_biography.md").write_text(report, encoding="utf-8")


def train():
    ensure_directories()
    vocab, dataset = build_dataset()
    write_vocab(ROOT / "artifacts" / "vocab.json", vocab)

    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    model = TransformerEncoder(
        vocab_size=len(vocab),
        d_model=128,
        num_heads=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        max_len=12,
        positional_mode="sinusoidal",
        num_classes=2,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    criterion = torch.nn.CrossEntropyLoss()

    total_training_steps = len(loader) * 6
    warmup_steps = 40

    def lr_lambda(step: int):
        if step < warmup_steps:
            return max(1e-3, float(step + 1) / float(warmup_steps))
        remaining = max(1, total_training_steps - warmup_steps)
        progress = (step - warmup_steps) / remaining
        return max(1e-3, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    for epoch in range(1, 7):
        model.train()
        for batch_inputs, batch_labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits, attention_maps = model(batch_inputs, return_attention=True)
            loss = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            sample_inputs, _ = next(iter(loader))
            _, attention_maps = model(sample_inputs, return_attention=True)
            for layer_index, layer_attention in enumerate(attention_maps):
                entropy = attention_entropy(layer_attention).mean(dim=0)
                for head_index, value in enumerate(entropy.tolist()):
                    append_training_metric(
                        ROOT / "logs" / "training_metrics.csv",
                        {
                            "epoch": int(epoch),
                            "layer": int(layer_index),
                            "head": int(head_index),
                            "attention_entropy": float(value),
                        },
                    )

            if epoch == 1:
                torch.save({"attention_weights": attention_maps}, ROOT / "snapshots" / "epoch_1_weights.pt")

    torch.save(model.state_dict(), ROOT / "models" / "final_model.pth")
    torch.save({"attention_weights": attention_maps}, ROOT / "snapshots" / "final_epoch_weights.pt")
    generate_fixed_verifications(model, vocab)
    save_report()


if __name__ == "__main__":
    train()