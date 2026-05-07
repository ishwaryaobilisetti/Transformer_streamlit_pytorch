from utils import ROOT, ensure_directories
from train import train


def artifacts_exist() -> bool:
    required = [
        ROOT / "models" / "final_model.pth",
        ROOT / "snapshots" / "epoch_1_weights.pt",
        ROOT / "snapshots" / "final_epoch_weights.pt",
        ROOT / "logs" / "training_metrics.csv",
        ROOT / "verification" / "attention_output.json",
        ROOT / "verification" / "encodings_output.json",
        ROOT / "reports" / "attention_head_biography.md",
    ]
    return all(path.exists() for path in required)


if __name__ == "__main__":
    ensure_directories()
    if not artifacts_exist():
        train()