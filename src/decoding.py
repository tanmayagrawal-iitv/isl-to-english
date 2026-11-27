"""Decoding helper (pure python): stop the model from looping, e.g. 'usa, usa, usa, usa' or repeating a whole sentence."""


def banned_next_tokens(seq, n):
    """Tokens that would complete an n-gram that already occurs in seq (so generating them would repeat it)."""
    if n < 2 or len(seq) < n - 1:
        return set()
    prefix = tuple(seq[len(seq) - (n - 1):])
    return {seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix}
