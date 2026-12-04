"""Associative-recall tasks for the fixed-size memories.

The setup is MQAR-flavoured (multi-query associative recall, the synthetic
task from the Zoology line of work): write a pile of key-value pairs, then
query keys and check whether the right value comes back. Values are random
unit vectors in a codebook; a read is decoded by nearest neighbour
(max cosine) against the codebook. That decode is a proxy -- a real model
would feed the read into the next layer -- but it makes "did the memory
keep the association" measurable without training anything.

Keys are random unit vectors too. Learned keys would arrange themselves
to interfere less, so these numbers are a floor, not a ceiling.
"""

import numpy as np

from deltanet import unit


def random_unit_rows(rng, n, d):
    X = rng.standard_normal((n, d))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def decode(vec, codebook):
    """Index of the codebook row closest to vec by cosine."""
    return int(np.argmax(codebook @ unit(vec)))


def _write_all(mem, keys, values):
    for k, v in zip(keys, values):
        mem.write(k, v)


def _recall(mem, keys, codebook, targets, read_kwargs=None):
    """Fraction of queries whose read decodes to the target codebook row."""
    read_kwargs = read_kwargs or {}
    correct = 0
    for k, t in zip(keys, targets):
        if decode(mem.read(k, **read_kwargs), codebook) == t:
            correct += 1
    return correct / len(keys)


def capacity_task(make_mem, n_pairs, d=64, seed=0, read_kwargs=None):
    """Write n_pairs fresh associations, query every key once.

    The state has d*d numbers in it and each association wants a
    direction of its own, so somewhere past n_pairs ~ d the fixed-size
    memories start colliding. Where exactly, and how gracefully, is the
    measurement.
    """
    rng = np.random.default_rng(seed)
    keys = random_unit_rows(rng, n_pairs, d)
    codebook = random_unit_rows(rng, n_pairs, d)
    mem = make_mem(d)
    _write_all(mem, keys, codebook)
    return _recall(mem, keys, codebook, list(range(n_pairs)), read_kwargs)


def capacity_task_multipass(make_mem, n_pairs, passes, d=64, seed=0):
    """Capacity task, but the pair set is written `passes` times.

    Not streaming-realistic -- at inference a model gets one pass. It is
    the training-side diagnostic: the delta rule is an online solver for
    the least-squares state, so extra passes show whether it is
    converging toward the oracle or cycling. (At beta=1 on an
    inconsistent system it cycles; relaxed beta converges.)
    """
    rng = np.random.default_rng(seed)
    keys = random_unit_rows(rng, n_pairs, d)
    codebook = random_unit_rows(rng, n_pairs, d)
    mem = make_mem(d)
    for _ in range(passes):
        _write_all(mem, keys, codebook)
    return _recall(mem, keys, codebook, list(range(n_pairs)))


def overwrite_task(make_mem, n_pairs=48, n_overwrite=16, d=64, seed=0):
    """Write pairs, then rewrite some keys with new values.

    Correct means the NEW value. An additive memory now holds old + new
    blended together and decodes to whichever happens to win; a delta
    memory replaced the association outright.
    """
    rng = np.random.default_rng(seed)
    keys = random_unit_rows(rng, n_pairs, d)
    old_values = random_unit_rows(rng, n_pairs, d)
    new_values = random_unit_rows(rng, n_overwrite, d)
    codebook = np.concatenate([old_values, new_values])
    mem = make_mem(d)
    _write_all(mem, keys, old_values)
    for i in range(n_overwrite):
        mem.write(keys[i], new_values[i])
    targets = list(range(n_pairs, n_pairs + n_overwrite))
    return _recall(mem, keys[:n_overwrite], codebook, targets)


def shift_task(make_mem, n_a=40, n_rewrite=20, n_new=20, d=64, seed=0,
               gated=False):
    """Context A, then a shift, then context B.

    B rewrites half of A's keys with new values and adds fresh keys.
    Two scores come back:

    - b_recall: B's associations (rewritten + new) decode correctly.
    - a_leakage: A-only keys still decode to their A values. After a
      genuine context shift those associations are stale, so leakage is
      the failure mode -- the memory answering questions about a world
      that no longer exists.

    With gated=True the memory gets one flush(alpha=0.02) at the shift,
    standing in for a learned gate firing on the shift token.
    """
    rng = np.random.default_rng(seed)
    keys_a = random_unit_rows(rng, n_a, d)
    values_a = random_unit_rows(rng, n_a, d)
    values_b_rewrite = random_unit_rows(rng, n_rewrite, d)
    keys_b_new = random_unit_rows(rng, n_new, d)
    values_b_new = random_unit_rows(rng, n_new, d)
    codebook = np.concatenate(
        [values_a, values_b_rewrite, values_b_new])
    mem = make_mem(d)
    _write_all(mem, keys_a, values_a)
    if gated:
        mem.flush(alpha=0.02)
    for i in range(n_rewrite):
        mem.write(keys_a[i], values_b_rewrite[i])
    _write_all(mem, keys_b_new, values_b_new)

    b_keys = np.concatenate([keys_a[:n_rewrite], keys_b_new])
    b_targets = (list(range(n_a, n_a + n_rewrite))
                 + list(range(n_a + n_rewrite, n_a + n_rewrite + n_new)))
    b_recall = _recall(mem, b_keys, codebook, b_targets)

    a_only_keys = keys_a[n_rewrite:]
    a_only_targets = list(range(n_rewrite, n_a))
    a_leakage = _recall(mem, a_only_keys, codebook, a_only_targets)
    return b_recall, a_leakage


def blocksparse_task(n_pairs=256, budget_blocks=8, block_size=4, d=64,
                     seed=0):
    """Block-sparse exact attention at a fixed indexer budget."""
    from deltanet import BlockSparseCache

    rng = np.random.default_rng(seed)
    keys = random_unit_rows(rng, n_pairs, d)
    codebook = random_unit_rows(rng, n_pairs, d)
    mem = BlockSparseCache(block_size=block_size)
    _write_all(mem, keys, codebook)
    return _recall(mem, keys, codebook, list(range(n_pairs)),
                   read_kwargs={"budget_blocks": budget_blocks})
