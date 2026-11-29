import math
import os
import tempfile
import unittest

import numpy as np

from charlm import (BOUNDARY, BigramModel, build_vocab, count_bigram_loss, decode,
                    encode, make_pairs, split_names, uniform_baseline)

NAMES = ["anna", "ben", "carla", "dan", "eli", "fay", "gus", "hana", "ivy", "jon",
         "kai", "lena", "mia", "nora", "omar", "pia", "ravi", "sara", "tom", "uma"]


class DataTests(unittest.TestCase):
    def test_vocab_has_boundary_first(self):
        chars, stoi = build_vocab(NAMES)
        self.assertEqual(chars[0], BOUNDARY)
        self.assertEqual(len(chars), len(stoi))
        self.assertEqual(chars[1:], sorted(chars[1:]))

    def test_encode_decode_roundtrip(self):
        chars, stoi = build_vocab(NAMES)
        for n in NAMES:
            self.assertEqual(decode(encode(n, stoi), chars), n)

    def test_encode_unknown_char_raises(self):
        _, stoi = build_vocab(NAMES)
        with self.assertRaises(ValueError):
            encode("z!", stoi)

    def test_split_has_no_overlap(self):
        train, val = split_names(NAMES, val_frac=0.2, seed=1)
        self.assertEqual(len(val), 4)
        self.assertFalse(set(train) & set(val))
        self.assertEqual(sorted(train + val), sorted(NAMES))

    def test_pairs_include_boundaries(self):
        _, stoi = build_vocab(["ab"])
        x, y = make_pairs(["ab"], stoi)
        self.assertEqual(list(x), [stoi["."], stoi["a"], stoi["b"]])
        self.assertEqual(list(y), [stoi["a"], stoi["b"], stoi["."]])


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.chars, self.stoi = build_vocab(NAMES)
        train, val = split_names(NAMES, 0.2, seed=0)
        self.xt, self.yt = make_pairs(train, self.stoi)
        self.xv, self.yv = make_pairs(val, self.stoi)

    def test_initial_loss_near_uniform_baseline(self):
        m = BigramModel(self.chars, seed=0)
        self.assertAlmostEqual(m.loss(self.xt, self.yt), uniform_baseline(len(self.chars)), delta=0.1)

    def test_gradient_matches_finite_differences(self):
        m = BigramModel(self.chars, seed=3)
        x, y = self.xt[:30], self.yt[:30]
        g = m.grad(x, y)
        rng = np.random.default_rng(0)
        for _ in range(10):
            i, j = rng.integers(0, m.vocab_size, 2)
            old = m.W[i, j]
            m.W[i, j] = old + 1e-5; up = m.loss(x, y)
            m.W[i, j] = old - 1e-5; down = m.loss(x, y)
            m.W[i, j] = old
            self.assertAlmostEqual(g[i, j], (up - down) / 2e-5, places=6)

    def test_training_lowers_loss(self):
        m = BigramModel(self.chars, seed=0)
        before = m.loss(self.xt, self.yt)
        hist = m.fit(self.xt, self.yt, self.xv, self.yv, steps=300, lr=0.05,
                     eval_every=50, restore_best=False)
        self.assertLess(m.loss(self.xt, self.yt), before - 0.3)
        self.assertEqual(hist[0]["step"], 0)
        self.assertEqual(hist[-1]["step"], 300)

    def test_count_baseline_beats_uniform(self):
        tr, va = count_bigram_loss(self.xt, self.yt, self.xv, self.yv, len(self.chars))
        self.assertLess(tr, uniform_baseline(len(self.chars)))

    def test_generate_keeps_starter(self):
        m = BigramModel(self.chars, seed=0)
        out = m.generate("ka", max_new=8, rng=np.random.default_rng(0))
        self.assertTrue(out.startswith("ka"))
        self.assertLessEqual(len(out), 2 + 8)
        self.assertNotIn(BOUNDARY, out)

    def test_generate_is_reproducible_with_seed(self):
        m = BigramModel(self.chars, seed=0)
        a = [m.generate("", 10, rng=np.random.default_rng(5)) for _ in range(3)]
        b = [m.generate("", 10, rng=np.random.default_rng(5)) for _ in range(3)]
        self.assertEqual(a, b)

    def test_generate_rejects_bad_input(self):
        m = BigramModel(self.chars, seed=0)
        with self.assertRaises(ValueError):
            m.generate("!", 5)
        with self.assertRaises(ValueError):
            m.generate("a.", 5)
        with self.assertRaises(ValueError):
            m.generate("a", 5, temperature=0)

    def test_low_temperature_is_more_repetitive(self):
        m = BigramModel(self.chars, seed=0)
        m.fit(self.xt, self.yt, self.xv, self.yv, steps=300, eval_every=100)
        rng = np.random.default_rng(0)
        cold = {m.generate("", 12, 0.2, rng) for _ in range(40)}
        hot = {m.generate("", 12, 2.0, rng) for _ in range(40)}
        self.assertLess(len(cold), len(hot))

    def test_save_load_roundtrip(self):
        m = BigramModel(self.chars, seed=0)
        m.fit(self.xt, self.yt, self.xv, self.yv, steps=100, eval_every=50)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.npz")
            m.save(path)
            m2 = BigramModel.load(path)
        self.assertEqual(m.chars, m2.chars)
        np.testing.assert_allclose(m.W, m2.W)


if __name__ == "__main__":
    unittest.main()
