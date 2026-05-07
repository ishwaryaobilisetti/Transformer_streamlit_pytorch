import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent
ARTIFACT_DIRS = [
    ROOT / "models",
    ROOT / "snapshots",
    ROOT / "logs",
    ROOT / "verification",
    ROOT / "reports",
    ROOT / "artifacts",
]


def ensure_directories() -> None:
    for directory in ARTIFACT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def build_vocab(samples: Sequence[Sequence[str]]) -> Dict[str, int]:
    vocab = {"[PAD]": 0, "[CLS]": 1, "[UNK]": 2}
    for sample in samples:
        for token in sample:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def encode_tokens(tokens: Sequence[str], vocab: Dict[str, int], max_len: int) -> List[int]:
    encoded = [vocab["[CLS]"]]
    encoded.extend(vocab.get(token, vocab["[UNK]"]) for token in tokens[: max_len - 1])
    if len(encoded) < max_len:
        encoded.extend([vocab["[PAD]"]] * (max_len - len(encoded)))
    return encoded[:max_len]


def attention_entropy(attention_weights: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    probabilities = attention_weights.clamp_min(eps)
    entropy = -(probabilities * probabilities.log()).sum(dim=-1)
    return entropy.mean(dim=-1)


def write_attention_verification(path: Path, input_shape: Tuple[int, ...], output_shape: Tuple[int, ...], attention_shape: Tuple[int, ...]) -> None:
    payload = {
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "attention_weights_shape": list(attention_shape),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_encoding_verification(path: Path, sinusoidal_shape: Tuple[int, ...], learned_shape: Tuple[int, ...]) -> None:
    payload = {
        "sinusoidal_encoding_shape": list(sinusoidal_shape),
        "learned_encoding_shape": list(learned_shape),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_vocab(path: Path, vocab: Dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab, indent=2), encoding="utf-8")


def read_vocab(path: Path) -> Dict[str, int]:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_training_log(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["epoch", "layer", "head", "attention_entropy"])


def append_training_metric(path: Path, row: Dict[str, float]) -> None:
    existing = ensure_training_log(path)
    updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    updated.to_csv(path, index=False)


def generate_synthetic_samples(num_samples: int = 256, min_len: int = 4, max_len: int = 10):
    positive_tokens = ["great", "good", "excellent", "amazing", "love", "bright"]
    negative_tokens = ["bad", "terrible", "awful", "boring", "hate", "dark"]
    neutral_tokens = ["movie", "story", "plot", "scene", "music", "actor", "film"]

    samples = []
    labels = []
    for index in range(num_samples):
        label = index % 2
        length = min_len + (index % (max_len - min_len + 1))
        base_tokens = positive_tokens if label == 1 else negative_tokens
        tokens = [base_tokens[(index + offset) % len(base_tokens)] for offset in range(max(1, length // 2))]
        tokens.extend(neutral_tokens[(index + offset) % len(neutral_tokens)] for offset in range(length - len(tokens)))
        samples.append(tokens)
        labels.append(label)
    return samples, labels