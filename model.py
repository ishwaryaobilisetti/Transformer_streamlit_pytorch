import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    attention_weights = F.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, value)
    return output, attention_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = tensor.shape
        tensor = tensor.view(batch_size, seq_len, self.num_heads, self.d_head)
        return tensor.transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        projected_query = self._split_heads(self.q_proj(query))
        projected_key = self._split_heads(self.k_proj(key))
        projected_value = self._split_heads(self.v_proj(value))

        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)

        attention_output, attention_weights = scaled_dot_product_attention(
            projected_query,
            projected_key,
            projected_value,
            mask,
        )

        batch_size, _, seq_len, _ = attention_output.shape
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        attention_output = self.out_proj(attention_output)
        attention_output = self.dropout(attention_output)
        return attention_output, attention_weights


class PositionalEncoding(nn.Module):
    def __init__(
        self,
        d_model: int,
        max_len: int = 512,
        mode: str = "sinusoidal",
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.mode = mode
        if mode == "sinusoidal":
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
            )
            pe = torch.zeros(max_len, d_model)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
            self.position_embedding = None
        elif mode == "learned":
            self.position_embedding = nn.Embedding(max_len, d_model)
            self.register_buffer("pe", None, persistent=False)
        else:
            raise ValueError("mode must be 'sinusoidal' or 'learned'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if self.mode == "sinusoidal":
            return x + self.pe[:, :seq_len, :].to(x.device)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(x.size(0), seq_len)
        return x + self.position_embedding(positions)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int = 256, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_input = self.norm1(x)
        attn_output, attention_weights = self.self_attn(attn_input, attn_input, attn_input, mask=mask)
        x = x + self.dropout(attn_output)
        ffn_input = self.norm2(x)
        x = x + self.dropout(self.ffn(ffn_input))
        return x, attention_weights


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        max_len: int = 256,
        positional_mode: str = "sinusoidal",
        num_classes: int = 2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_len, mode=positional_mode)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, dim_feedforward=dim_feedforward, dropout=dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        x = self.embedding(input_ids)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        attention_maps: List[torch.Tensor] = []

        for layer in self.layers:
            x, attention_weights = layer(x, mask=mask)
            attention_maps.append(attention_weights)

        x = self.norm(x)
        cls_representation = x[:, 0, :]
        logits = self.classifier(cls_representation)

        if return_attention:
            return logits, attention_maps
        return logits