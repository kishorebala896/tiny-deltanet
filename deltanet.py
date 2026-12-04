"""Fixed-size associative memories, one head at a time.

Every mechanism here answers the same question: given a stream of
(key, value) pairs and then a query key, hand back the value. They differ
in what they keep.

- SoftmaxCache keeps everything and pays for it per token.
- The recurrent states keep one d_v x d_k matrix S, no matter how long
  the stream runs. Write with an outer product, read with S @ q.

The interesting part is the write rule. Plain addition piles associations
on top of each other. The delta rule first reads out whatever is currently
stored under the incoming key and replaces it, which is one step of online
gradient descent on ||S k - v||^2. The gate multiplies the whole state by
a decay so the model can flush memory when the context shifts.

Keys are assumed unit-norm throughout (the delta rule's exact-replacement
property at beta=1 needs ||k|| = 1). Real models learn their keys; here
they are random, which is the honest worst case for interference.
"""

import numpy as np


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x)
    return x / n if n > 0 else x


class SoftmaxCache:
    """The baseline: store every key and value, attend over all of them."""

    def __init__(self):
        self.keys = []
        self.values = []

    def write(self, k, v):
        self.keys.append(np.asarray(k, dtype=np.float64))
        self.values.append(np.asarray(v, dtype=np.float64))

    def read(self, q):
        K = np.stack(self.keys)
        V = np.stack(self.values)
        # Keys here are unit vectors, so a matching dot is 1.0 and the
        # rest are ~N(0, 1/d). Scaling by sqrt(d) reproduces the logit
        # gap standard 1/sqrt(d) scaling gives unnormalized keys;
        # dividing instead would make attention nearly uniform.
        logits = K @ q * np.sqrt(K.shape[1])
        logits = logits - logits.max()
        w = np.exp(logits)
        w = w / w.sum()
        return w @ V

    def memory_bytes(self):
        # fp32 accounting, two vectors per stored pair
        if not self.keys:
            return 0
        d = self.keys[0].shape[0] + self.values[0].shape[0]
        return len(self.keys) * d * 4


class _State:
    """Shared plumbing for the recurrent memories."""

    def __init__(self, d_k, d_v):
        self.S = np.zeros((d_v, d_k), dtype=np.float64)
        self.d_k = d_k
        self.d_v = d_v

    def read(self, q):
        return self.S @ q

    def memory_bytes(self):
        return self.d_k * self.d_v * 4  # fp32 state, constant by design


class LinearState(_State):
    """Vanilla linear attention: S += v k^T. Never forgets, never edits."""

    def write(self, k, v):
        self.S += np.outer(v, k)


class GatedLinearState(_State):
    """Mamba2-style scalar decay: S = alpha * S + v k^T.

    Forgetting is uniform -- every association fades at the same rate,
    whether it is stale or not.
    """

    def __init__(self, d_k, d_v, alpha=0.99):
        super().__init__(d_k, d_v)
        self.alpha = alpha

    def write(self, k, v):
        self.S = self.alpha * self.S + np.outer(v, k)


class DeltaState(_State):
    """The delta rule: erase the value stored under k, then write v.

    S <- S + beta * (v - S k) k^T, which for unit keys is the same as
    S (I - beta k k^T) + beta v k^T. At beta=1 the write is exact:
    reading k back immediately afterwards returns v, whatever was there
    before. This is the part that actually matters -- the update is
    error-correcting instead of additive, so a rewritten key does not
    leave a ghost of its old value behind.
    """

    def __init__(self, d_k, d_v, beta=1.0):
        super().__init__(d_k, d_v)
        self.beta = beta

    def write(self, k, v):
        old = self.S @ k
        self.S += self.beta * np.outer(v - old, k)


class GatedDeltaState(_State):
    """Delta rule plus a decay gate: S <- alpha * S, then the delta write.

    alpha near 1 recovers the pure delta rule (targeted edits only).
    alpha near 0 flushes the whole memory, which is what you want when
    the context shifts and every stored association is suspect. In a
    trained model alpha is predicted per token; here the caller sets it.
    """

    def __init__(self, d_k, d_v, beta=1.0):
        super().__init__(d_k, d_v)
        self.beta = beta

    def write(self, k, v, alpha=1.0):
        self.S *= alpha
        old = self.S @ k
        self.S += self.beta * np.outer(v - old, k)

    def flush(self, alpha=0.0):
        self.S *= alpha


class BlockSparseCache:
    """Qwen Sparse Attention in miniature.

    Keep the full KV store (that is the honest cost), but do not attend
    over all of it. Group consecutive tokens into blocks, average each
    block's keys into one indexer key, score blocks against the query,
    and run exact softmax attention only over the tokens in the top
    blocks. Qwen4 uses blocks of 4 and up to 512 blocks (2,048 tokens)
    per query; the toy numbers here are smaller but the shape is the same.

    The catch is the averaging: a block whose keys cancel each other out
    scores low even if one member is the exact match, so the indexer can
    miss. That miss rate is the price of the budget.
    """

    def __init__(self, block_size=4):
        self.block_size = block_size
        self.keys = []
        self.values = []

    def write(self, k, v):
        self.keys.append(np.asarray(k, dtype=np.float64))
        self.values.append(np.asarray(v, dtype=np.float64))

    def _block_keys(self):
        K = np.stack(self.keys)
        n_blocks = int(np.ceil(len(K) / self.block_size))
        out = []
        for b in range(n_blocks):
            chunk = K[b * self.block_size:(b + 1) * self.block_size]
            out.append(chunk.mean(axis=0))
        return np.stack(out)

    def read(self, q, budget_blocks=8):
        K = np.stack(self.keys)
        V = np.stack(self.values)
        block_keys = self._block_keys()
        scores = block_keys @ q
        budget = min(budget_blocks, len(block_keys))
        top = np.argsort(-scores)[:budget]
        idx = np.concatenate([
            np.arange(b * self.block_size,
                      min((b + 1) * self.block_size, len(K)))
            for b in top
        ])
        logits = K[idx] @ q * np.sqrt(K.shape[1])  # unit keys: see SoftmaxCache
        logits = logits - logits.max()
        w = np.exp(logits)
        w = w / w.sum()
        return w @ V[idx]

    def memory_bytes(self):
        if not self.keys:
            return 0
        d = self.keys[0].shape[0] + self.values[0].shape[0]
        store = len(self.keys) * d * 4
        n_blocks = int(np.ceil(len(self.keys) / self.block_size))
        indexer = n_blocks * self.keys[0].shape[0] * 4
        return store + indexer


class LeastSquaresOracle:
    """Not a streaming memory -- a ceiling.

    Buffers every pair (so its memory grows like a cache) and, on read,
    solves the closed-form least-squares problem for the state:
    S^T = (K^T K)^-1 K^T V. That S is the best fixed-size linear memory
    that exists for this pair set, in squared-error terms. Whatever gap
    remains between a one-pass write rule and this oracle is what better
    write rules -- or training -- could in principle recover. Whatever
    the oracle itself loses is gone for any linear state of this size.
    """

    def __init__(self, d_k, d_v):
        self.d_k = d_k
        self.d_v = d_v
        self.keys = []
        self.values = []
        self._S = None

    def write(self, k, v):
        self.keys.append(np.asarray(k, dtype=np.float64))
        self.values.append(np.asarray(v, dtype=np.float64))
        self._S = None

    def read(self, q):
        if self._S is None:
            K = np.stack(self.keys)
            V = np.stack(self.values)
            # ridge term keeps the solve stable when pairs < d_k
            gram = K.T @ K + 1e-8 * np.eye(self.d_k)
            self._S = np.linalg.solve(gram, K.T @ V).T
        return self._S @ q

    def memory_bytes(self):
        # the oracle buffers pairs; the state it solves for is d_k*d_v
        buffered = len(self.keys) * (self.d_k + self.d_v) * 4
        return buffered


def linear_attention_parallel(Q, K, V):
    """Causal linear attention the quadratic way: (Q K^T) V with a mask."""
    T = Q.shape[0]
    mask = np.tril(np.ones((T, T)))
    return (Q @ K.T * mask) @ V


def linear_attention_recurrent(Q, K, V):
    """The same thing as a recurrence. Dropping the softmax makes the
    computation associative, so Q(K^T V) can be built up one token at a
    time into a fixed-size state. This equivalence is the whole reason
    linear attention exists."""
    d_v, d_k = V.shape[1], K.shape[1]
    S = np.zeros((d_v, d_k))
    out = []
    for t in range(Q.shape[0]):
        S += np.outer(V[t], K[t])
        out.append(S @ Q[t])
    return np.stack(out)
