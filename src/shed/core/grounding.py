import numpy as np


def context_pmi(open_logps, closed_logps, prompt_length):
    """Include EOS in action gains. Exclude it from the mean broadcast to the prompt."""
    x, y = np.asarray(open_logps, dtype=float), np.asarray(closed_logps, dtype=float)
    if (
        not prompt_length > 0
        or x.shape != y.shape
        or x.ndim != 1
        or not x.size
        or not np.isfinite([x, y]).all()
    ):
        raise ValueError("Invalid paired log-probabilities or prompt length")
    gains = np.maximum(x - y, 0)
    if gains.sum() <= 1e-9:
        gains.fill(0)
    prompt = np.mean(gains[:-1] if x.size > 1 else gains)
    return np.r_[np.full(prompt_length, prompt), gains].astype(np.float32)
