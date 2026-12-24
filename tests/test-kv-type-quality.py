#!/usr/bin/env python3
"""Tests for scripts/kv-type-quality.py on synthetic llama-perplexity logits files."""

import importlib.util
import pathlib
import struct
import tempfile
import unittest

import numpy as np

_path = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "kv-type-quality.py"
_spec = importlib.util.spec_from_file_location("kvq", _path)
assert _spec is not None and _spec.loader is not None
kvq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kvq)

N_VOCAB = 32
N_CTX = 64
N_CHUNK = 4
PER_CHUNK = N_CTX - 1 - N_CTX // 2
DIGITS = list(range(10, 20))


def make_tokens(seed=1):
    return np.random.default_rng(seed).integers(20, N_VOCAB, size=N_CHUNK * N_CTX).astype(np.int32)


def make_logits(seed=2):
    return np.random.default_rng(seed).normal(0.0, 1.0, size=(N_CHUNK, PER_CHUNK, N_VOCAB)).astype(np.float32)


def write_arm(path, logits, tokens):
    """The layout tools/perplexity writes with --save-all-logits."""
    nv = 2 * ((N_VOCAB + 1) // 2) + 4
    with open(path, "wb") as f:
        f.write(b"_logits_")
        f.write(struct.pack("<iii", N_CTX, N_VOCAB, N_CHUNK))
        f.write(tokens.tobytes())
        for c in range(N_CHUNK):
            for i in range(PER_CHUNK):
                x = logits[c, i].astype(np.float64)
                hi = x.max()
                lo = max(x.min(), hi - 16)
                lse = np.log(np.exp(x - hi).sum())
                rec = np.zeros(nv, dtype=np.uint16)
                scale = np.float32((hi - lo) / 65535.0)
                rec[:4] = np.frombuffer(np.array([scale, lo - hi - lse], dtype=np.float32).tobytes(), dtype=np.uint16)
                rec[4:4 + N_VOCAB] = np.where(x > lo, np.rint((x - lo) / scale), 0).astype(np.uint16)
                f.write(rec.tobytes())


class Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def arm(self, name, logits, tokens, ref=None):
        raw = self.dir / (name + ".logits")
        write_arm(raw, logits, tokens)
        return kvq.extract(raw, ref if ref is not None else raw)


class Bound(unittest.TestCase):
    def test_constant_increase_has_bound_equal_to_mean(self):
        groups = [np.arange(1000) // 100]
        res = kvq.paired_bound(np.full(1000, 0.25), groups)
        self.assertAlmostEqual(res["mean"], 0.25)
        self.assertAlmostEqual(res["upper95"], 0.25)

    def test_correlated_blocks_widen_the_bound(self):
        rng = np.random.default_rng(3)
        delta = np.repeat(rng.normal(0.0, 1.0, 40), 100)
        by_token = kvq.paired_bound(delta, [np.arange(delta.size)])
        by_block = kvq.paired_bound(delta, [np.arange(delta.size) // 100])
        self.assertGreater(by_block["upper95"] - by_block["mean"], 3 * (by_token["upper95"] - by_token["mean"]))

    def test_widest_grouping_decides(self):
        delta = np.repeat(np.random.default_rng(3).normal(0.0, 1.0, 40), 100)
        narrow, wide = np.arange(delta.size), np.arange(delta.size) // 100
        both = kvq.paired_bound(delta, [narrow, wide])
        self.assertEqual(both["upper95"], kvq.paired_bound(delta, [wide])["upper95"])


class Arms(Case):
    def test_identical_repeat_scores_zero(self):
        logits, tokens = make_logits(), make_tokens()
        ref = self.arm("ref", logits, tokens)
        rep = self.arm("rep", logits, tokens, self.dir / "ref.logits")
        res = kvq.compare(ref, rep, DIGITS, [], min_tokens=1)
        self.assertEqual(res["mean"], 0.0)
        self.assertEqual(res["upper95"], 0.0)
        self.assertAlmostEqual(res["mean_kl"], 0.0, places=9)
        self.assertEqual(res["verdict"], "PASS")

    def test_planted_shift_is_found(self):
        logits, tokens = make_logits(), make_tokens()
        worse = logits.copy()
        for c in range(N_CHUNK):
            for i in range(PER_CHUNK):
                worse[c, i, tokens[c * N_CTX + N_CTX // 2 + i + 1]] -= 0.5
        ref = self.arm("ref", logits, tokens)
        bad = self.arm("bad", worse, tokens, self.dir / "ref.logits")
        res = kvq.compare(ref, bad, DIGITS, [], min_tokens=1)
        self.assertGreater(res["mean"], 0.4)
        self.assertGreater(res["mean_kl"], 0.0)
        self.assertEqual(res["verdict"], "FAIL")

    def test_nll_matches_the_written_logits(self):
        logits, tokens = make_logits(), make_tokens()
        ref = self.arm("ref", logits, tokens)
        x = logits[1, 3].astype(np.float64)
        target = tokens[N_CTX + N_CTX // 2 + 3 + 1]
        expect = np.log(np.exp(x).sum()) - x[target]
        self.assertAlmostEqual(ref["nll"][PER_CHUNK + 3], expect, places=3)

    def test_too_few_tokens_is_not_a_pass(self):
        logits, tokens = make_logits(), make_tokens()
        ref = self.arm("ref", logits, tokens)
        rep = self.arm("rep", logits, tokens, self.dir / "ref.logits")
        res = kvq.compare(ref, rep, DIGITS, [], min_tokens=20000)
        self.assertEqual(res["verdict"], "INCONCLUSIVE")

    def test_truncated_arm_is_refused(self):
        raw = self.dir / "a.logits"
        write_arm(raw, make_logits(), make_tokens())
        raw.write_bytes(raw.read_bytes()[:-2])
        with self.assertRaises(kvq.Refused):
            kvq.extract(raw, raw)

    def test_arm_over_other_tokens_is_refused(self):
        write_arm(self.dir / "a.logits", make_logits(), make_tokens(1))
        write_arm(self.dir / "b.logits", make_logits(), make_tokens(7))
        with self.assertRaises(kvq.Refused):
            kvq.extract(self.dir / "b.logits", self.dir / "a.logits")

    def test_extracted_arms_over_other_tokens_are_refused(self):
        a = self.arm("a", make_logits(), make_tokens(1))
        b = self.arm("b", make_logits(), make_tokens(7))
        with self.assertRaises(kvq.Refused):
            kvq.compare(a, b, DIGITS, [], min_tokens=1)

    def test_recall_counts_only_a_repeated_code_and_leaves_it_out_of_the_nll(self):
        tokens = make_tokens()
        code = "31415"
        ids = [DIGITS[int(d)] for d in code]
        for start in (3, 40):  # fact in the first half of window 0, query in the second
            tokens[start:start + 5] = ids
        logits = make_logits()
        for k in range(5):
            logits[0, 40 + k - N_CTX // 2 - 1, ids[k]] = 30.0
        ref = self.arm("ref", logits, tokens)
        forgot = logits.copy()
        forgot[0, 40 - N_CTX // 2 - 1, ids[0]] = -30.0
        bad = self.arm("bad", forgot, tokens, self.dir / "ref.logits")
        res = kvq.compare(ref, bad, DIGITS, [code], min_tokens=1)
        self.assertEqual((res["recall_items"], res["recall_ref"], res["recall_arm"]), (1, 1, 0))
        self.assertEqual(res["tokens"], N_CHUNK * PER_CHUNK - 5)
        self.assertEqual(res["verdict"], "FAIL")


if __name__ == "__main__":
    unittest.main()
