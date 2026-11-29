"""A bigram character language model, written from scratch with NumPy.

The model is a V x V table of logits W. Row W[x] holds the scores for the next
character given that the current character is x. Softmax turns a row into
probabilities, and training lowers the cross-entropy loss with the Adam optimizer.
"""
import math

import numpy as np

from .data import BOUNDARY, encode


def _log_softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class BigramModel:
    def __init__(self, chars, seed=0, init_std=0.1):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        v = len(self.chars)
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, init_std, size=(v, v))
        self.best_step = None

    @property
    def vocab_size(self):
        return len(self.chars)

    # ---- loss and gradient ----
    def loss(self, x, y):
        """Mean cross-entropy (in nats) of predicting y from x."""
        logp = _log_softmax(self.W[x])
        return float(-logp[np.arange(len(y)), y].mean())

    def grad(self, x, y):
        """Gradient of the mean cross-entropy with respect to W."""
        p = np.exp(_log_softmax(self.W[x]))
        p[np.arange(len(y)), y] -= 1.0
        p /= len(y)
        g = np.zeros_like(self.W)
        np.add.at(g, x, p)
        return g

    # ---- training ----
    def fit(self, x_tr, y_tr, x_va, y_va, steps=3000, lr=0.05, batch_size=256,
            eval_every=100, seed=0, restore_best=True):
        """Train with minibatch Adam. Returns a list of dicts with the losses.

        If restore_best is True, the weights with the lowest validation loss are
        restored at the end (early-stopping style model selection).
        """
        rng = np.random.default_rng(seed)
        m = np.zeros_like(self.W)
        v = np.zeros_like(self.W)
        b1, b2, eps = 0.9, 0.999, 1e-8
        history = [dict(step=0, train_loss=self.loss(x_tr, y_tr), val_loss=self.loss(x_va, y_va))]
        best_val, best_W, best_step = history[0]["val_loss"], self.W.copy(), 0
        n = len(x_tr)
        for step in range(1, steps + 1):
            idx = rng.integers(0, n, size=min(batch_size, n))
            g = self.grad(x_tr[idx], y_tr[idx])
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            m_hat = m / (1 - b1 ** step)
            v_hat = v / (1 - b2 ** step)
            self.W -= lr * m_hat / (np.sqrt(v_hat) + eps)
            if step % eval_every == 0 or step == steps:
                tr, va = self.loss(x_tr, y_tr), self.loss(x_va, y_va)
                history.append(dict(step=step, train_loss=tr, val_loss=va))
                if va < best_val:
                    best_val, best_W, best_step = va, self.W.copy(), step
        self.best_step = best_step
        if restore_best:
            self.W = best_W
        return history

    # ---- generation ----
    def generate(self, starter="", max_new=20, temperature=1.0, rng=None):
        """Generate text one character at a time.

        starter: optional starting characters (the model sees only the last one).
        max_new: maximum number of characters to add after the starter.
        temperature: below 1 is safer and more repetitive, above 1 is more random.
        Generation stops early when the model emits the boundary character.
        """
        if temperature <= 0:
            raise ValueError("temperature must be greater than 0.")
        starter = starter.lower()
        if BOUNDARY in starter:
            raise ValueError(f"The starter cannot contain the boundary character {BOUNDARY!r}.")
        ids = encode(starter, self.stoi)
        rng = rng if rng is not None else np.random.default_rng()
        current = ids[-1] if ids else self.stoi[BOUNDARY]
        out = list(starter)
        for _ in range(max_new):
            probs = np.exp(_log_softmax(self.W[current] / temperature))
            nxt = int(rng.choice(self.vocab_size, p=probs))
            if nxt == self.stoi[BOUNDARY]:
                break
            out.append(self.chars[nxt])
            current = nxt
        return "".join(out)

    # ---- saving ----
    def save(self, path):
        np.savez(path, W=self.W, chars=np.array(self.chars))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls([str(c) for c in data["chars"]])
        model.W = data["W"].astype(np.float64)
        return model


def count_bigram_loss(x_tr, y_tr, x_ev, y_ev, vocab_size, alpha=1.0):
    """Reference model: smoothed bigram counts, no gradient descent.

    This is the solution gradient descent is converging toward, so it is a useful
    sanity check for the trained model's losses.
    """
    counts = np.zeros((vocab_size, vocab_size))
    np.add.at(counts, (x_tr, y_tr), 1.0)
    probs = (counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * vocab_size)
    def loss(x, y):
        return float(-np.log(probs[x, y]).mean())
    return loss(x_tr, y_tr), loss(x_ev, y_ev)


def uniform_baseline(vocab_size):
    """Loss of a model that guesses every character with equal probability."""
    return math.log(vocab_size)
