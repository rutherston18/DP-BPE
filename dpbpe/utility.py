"""Tokenizer utility metrics, defined without reference to any downstream model.

These are the three candidates from the proposal. They are reported together
and deliberately not collapsed into one number yet: whether they agree is
itself an open question for the project (see the Decisions database).
"""
import numpy as np


def bytes_per_token(tokenizer, held_out):
    """Compression: mean UTF-8 bytes encoded per emitted token. Higher is better."""
    nb = nt = 0
    for rec in held_out:
        data = rec.encode("utf-8") if isinstance(rec, str) else rec
        ids = tokenizer.encode(data)
        nb += len(data)
        nt += len(ids)
    return nb / nt if nt else 0.0


def tokens_per_record(tokenizer, held_out):
    """Fragmentation: mean tokens per record. Lower is better."""
    tot = sum(len(tokenizer.encode(r)) for r in held_out)
    return tot / len(held_out) if held_out else 0.0


def vocab_coverage(tokenizer, held_out):
    """Fraction of the vocabulary that is actually used on held-out text.

    A mechanism that admits junk tokens (the 'garbage-word' failure mode of
    upstream-DP approaches) scores low here even if compression looks fine.
    """
    used = set()
    for rec in held_out:
        used.update(tokenizer.encode(rec))
    return len(used) / len(tokenizer.vocab) if tokenizer.vocab else 0.0


def utility_report(tokenizer, held_out):
    return {
        "bytes_per_token": bytes_per_token(tokenizer, held_out),
        "tokens_per_record": tokens_per_record(tokenizer, held_out),
        "vocab_coverage": vocab_coverage(tokenizer, held_out),
        "vocab_size": len(tokenizer.vocab),
    }
