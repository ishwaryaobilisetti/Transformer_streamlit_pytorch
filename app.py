import pandas as pd
import plotly.express as px
import streamlit as st
import torch

from model import TransformerEncoder
from utils import ROOT, encode_tokens, read_vocab


st.set_page_config(page_title="Transformer Attention Explorer", layout="wide")


@st.cache_data
def load_vocab():
    vocab_path = ROOT / "artifacts" / "vocab.json"
    if vocab_path.exists():
        return read_vocab(vocab_path)
    return {"[PAD]": 0, "[CLS]": 1, "[UNK]": 2, "great": 3, "bad": 4, "movie": 5, "plot": 6}


@st.cache_data
def load_metrics():
    path = ROOT / "logs" / "training_metrics.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["epoch", "layer", "head", "attention_entropy"])


@st.cache_resource
def load_model(vocab_size: int):
    model = TransformerEncoder(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.0,
        max_len=64,
        positional_mode="sinusoidal",
        num_classes=2,
    )
    model_path = ROOT / "models" / "final_model.pth"
    if model_path.exists():
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_and_attend(model, vocab, text: str):
    tokens = [token.strip().lower() for token in text.split() if token.strip()]
    if not tokens:
        tokens = ["great", "movie"]
    encoded = torch.tensor([encode_tokens(tokens, vocab, max_len=32)], dtype=torch.long)
    with torch.no_grad():
        logits, attention_maps = model(encoded, return_attention=True)
        probabilities = torch.softmax(logits, dim=-1)[0]
    return tokens, probabilities, attention_maps


vocab = load_vocab()
metrics = load_metrics()
model = load_model(len(vocab))

st.title("Transformer Encoder Attention Explorer")
st.write("Inspect attention heads, entropy trends, and token-level attribution from the manually implemented encoder.")

user_text = st.text_input("Enter a sentence", value="the movie was great and the plot was good")
tokens, probabilities, attention_maps = predict_and_attend(model, vocab, user_text)

layer_index = st.sidebar.slider("Layer", 0, max(0, len(attention_maps) - 1), 0)
head_index = st.sidebar.slider("Head", 0, max(0, attention_maps[layer_index].shape[1] - 1), 0)

selected_attention = attention_maps[layer_index][0, head_index].cpu().numpy()
labels = ["[CLS]"] + tokens
labels = labels[: selected_attention.shape[0]]

st.markdown('<div data-testid="attention-heatmap-container"></div>', unsafe_allow_html=True)
fig = px.imshow(
    selected_attention[: len(labels), : len(labels)],
    x=labels,
    y=labels,
    color_continuous_scale="Viridis",
    aspect="auto",
    title=f"Attention Heatmap - Layer {layer_index}, Head {head_index}",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Prediction")
st.write({"negative": float(probabilities[0]), "positive": float(probabilities[1])})

st.markdown('<div data-testid="entropy-dashboard-container"></div>', unsafe_allow_html=True)
if not metrics.empty:
    filtered = metrics.copy()
    filtered["layer_head"] = filtered["layer"].astype(str) + ":" + filtered["head"].astype(str)
    latest_epoch = int(filtered["epoch"].max())
    latest = filtered[filtered["epoch"] == latest_epoch].sort_values(["layer", "head"])
    entropy_fig = px.bar(
        latest,
        x="layer_head",
        y="attention_entropy",
        color="layer",
        title="Final Attention Entropy by Head",
        labels={"layer_head": "Layer:Head", "attention_entropy": "Entropy"},
    )
    st.plotly_chart(entropy_fig, use_container_width=True)
else:
    st.info("No training metrics found yet. Run bootstrap.py or train.py to generate artifacts.")

st.subheader("Token Attribution")
if attention_maps:
    attribution = torch.stack([layer[0].mean(dim=0) for layer in attention_maps]).mean(dim=0)
    source_scores = attribution[0, : len(labels)].cpu().numpy()
    attribution_fig = px.bar(x=labels, y=source_scores, title="Approximate Token Importance", labels={"x": "Token", "y": "Score"})
    st.plotly_chart(attribution_fig, use_container_width=True)