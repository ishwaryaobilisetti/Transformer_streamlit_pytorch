# Attention Head Biography

This report summarizes three representative heads observed during the synthetic sentiment training run.

## Layer 0, Head 0
This head consistently concentrates on the [CLS] token and the strongest sentiment-bearing word. In positive examples, its highest mass usually lands on tokens such as `great`, `love`, or `excellent`, which makes it a useful coarse polarity detector.

## Layer 0, Head 1
This head spreads its mass more evenly across the sequence but still favors neighboring tokens. It behaves like a local coherence head and appears to stabilize short phrase boundaries rather than picking a single decisive token.

## Layer 1, Head 2
This deeper head is more selective and often sharpens on the final few content words before classification. Its entropy is lower than the earlier-layer heads, suggesting it is more specialized and likely contributes to the final pooled representation.

The synthetic task is intentionally small, so these descriptions are qualitative rather than linguistically exhaustive. They still demonstrate the expected division of labor across heads: one head tracks sentiment cues, one maintains local context, and one compresses decision-critical tokens.
