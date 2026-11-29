"""Dataset preparation, character vocabulary, encoding/decoding, train/val split."""
import numpy as np

BOUNDARY = "."   # marks the start and the end of every name


def load_names(path):
    """Read one name per line; keep lowercase ASCII letters only; drop duplicates."""
    names, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            n = line.strip().lower()
            if n and n.isascii() and n.isalpha() and n not in seen:
                seen.add(n)
                names.append(n)
    if not names:
        raise ValueError(f"No usable names found in {path}.")
    return names


def build_vocab(names):
    """Return (chars, stoi). Index 0 is the boundary character."""
    chars = [BOUNDARY] + sorted(set("".join(names)))
    stoi = {c: i for i, c in enumerate(chars)}
    return chars, stoi


def encode(text, stoi):
    """Turn a string into a list of integer ids."""
    try:
        return [stoi[c] for c in text]
    except KeyError as e:
        raise ValueError(f"Character {e.args[0]!r} is not in the vocabulary.") from None


def decode(ids, chars):
    """Turn a list of integer ids back into a string."""
    return "".join(chars[i] for i in ids)


def split_names(names, val_frac=0.1, seed=42):
    """Split by whole names (not by character pairs) so no name is in both sets."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    n_val = max(1, int(len(names) * val_frac))
    val = [names[i] for i in order[:n_val]]
    train = [names[i] for i in order[n_val:]]
    return train, val


def make_pairs(names, stoi):
    """Build (current char, next char) training pairs from '.name.' for every name."""
    xs, ys = [], []
    for n in names:
        ids = encode(BOUNDARY + n + BOUNDARY, stoi)
        xs += ids[:-1]
        ys += ids[1:]
    return np.array(xs, dtype=np.int64), np.array(ys, dtype=np.int64)
