import unittest

import numpy as np

from deltanet import (
    BlockSparseCache,
    DeltaState,
    GatedDeltaState,
    LeastSquaresOracle,
    LinearState,
    SoftmaxCache,
    linear_attention_parallel,
    linear_attention_recurrent,
    unit,
)
from tasks import capacity_task, random_unit_rows


class TestEquivalence(unittest.TestCase):
    def test_parallel_matches_recurrent(self):
        rng = np.random.default_rng(7)
        Q = rng.standard_normal((12, 8))
        K = rng.standard_normal((12, 8))
        V = rng.standard_normal((12, 8))
        np.testing.assert_allclose(
            linear_attention_parallel(Q, K, V),
            linear_attention_recurrent(Q, K, V),
            atol=1e-10)


class TestDeltaRule(unittest.TestCase):
    def test_full_beta_write_is_exact(self):
        rng = np.random.default_rng(0)
        k = random_unit_rows(rng, 1, 16)[0]
        v = random_unit_rows(rng, 1, 16)[0]
        mem = DeltaState(16, 16, beta=1.0)
        mem.write(k, v)
        np.testing.assert_allclose(mem.read(k), v, atol=1e-12)

    def test_full_beta_overwrite_replaces(self):
        rng = np.random.default_rng(1)
        k = random_unit_rows(rng, 1, 16)[0]
        v_old = random_unit_rows(rng, 1, 16)[0]
        v_new = random_unit_rows(rng, 1, 16)[0]
        mem = DeltaState(16, 16, beta=1.0)
        mem.write(k, v_old)
        mem.write(k, v_new)
        np.testing.assert_allclose(mem.read(k), v_new, atol=1e-12)

    def test_additive_overwrite_blends(self):
        rng = np.random.default_rng(2)
        k = random_unit_rows(rng, 1, 16)[0]
        v_old = random_unit_rows(rng, 1, 16)[0]
        v_new = random_unit_rows(rng, 1, 16)[0]
        mem = LinearState(16, 16)
        mem.write(k, v_old)
        mem.write(k, v_new)
        read = unit(mem.read(k))
        # both values are in there; neither won
        self.assertGreater(read @ v_old, 0.3)
        self.assertGreater(read @ v_new, 0.3)


class TestGate(unittest.TestCase):
    def test_flush_erases(self):
        rng = np.random.default_rng(3)
        mem = GatedDeltaState(16, 16)
        for k, v in zip(random_unit_rows(rng, 5, 16),
                        random_unit_rows(rng, 5, 16)):
            mem.write(k, v)
        mem.flush(alpha=0.0)
        self.assertAlmostEqual(np.linalg.norm(mem.S), 0.0)


class TestMemory(unittest.TestCase):
    def test_state_size_constant_cache_grows(self):
        rng = np.random.default_rng(4)
        state = DeltaState(16, 16)
        cache = SoftmaxCache()
        before = state.memory_bytes()
        for k, v in zip(random_unit_rows(rng, 50, 16),
                        random_unit_rows(rng, 50, 16)):
            state.write(k, v)
            cache.write(k, v)
        self.assertEqual(state.memory_bytes(), before)
        self.assertGreater(cache.memory_bytes(), 0)


class TestBlockSparse(unittest.TestCase):
    def test_full_budget_matches_softmax(self):
        rng = np.random.default_rng(5)
        keys = random_unit_rows(rng, 20, 16)
        values = random_unit_rows(rng, 20, 16)
        sparse = BlockSparseCache(block_size=4)
        full = SoftmaxCache()
        for k, v in zip(keys, values):
            sparse.write(k, v)
            full.write(k, v)
        q = random_unit_rows(rng, 1, 16)[0]
        np.testing.assert_allclose(
            sparse.read(q, budget_blocks=99), full.read(q), atol=1e-12)


class TestCapacityStory(unittest.TestCase):
    def test_oracle_beats_one_pass_rules(self):
        oracle = capacity_task(
            lambda d: LeastSquaresOracle(d, d), 128, seed=0)
        additive = capacity_task(lambda d: LinearState(d, d), 128, seed=0)
        self.assertGreater(oracle, 0.95)
        self.assertGreaterEqual(oracle, additive)

    def test_gentle_beta_beats_greedy_beta_at_256(self):
        seeds = [0, 1, 2]
        gentle = np.mean([capacity_task(
            lambda d: DeltaState(d, d, beta=0.3), 256, seed=s)
            for s in seeds])
        greedy = np.mean([capacity_task(
            lambda d: DeltaState(d, d, beta=1.0), 256, seed=s)
            for s in seeds])
        self.assertGreater(gentle, greedy)


if __name__ == "__main__":
    unittest.main()
