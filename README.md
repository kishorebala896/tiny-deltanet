# tiny-deltanet

Qwen released Qwen4-35B-A3B this week, and the architecture is the interesting part. Forty layers, arranged as ten repeats of the same four-layer block: three Gated DeltaNet layers, then one Qwen Sparse Attention layer, with a 256-expert MoE after each. Native 1M-token context, Apache 2.0, ~35B main parameters with ~3.8B active per token (plus a ~20.5B-parameter n-gram embedding table, which is its own rabbit hole). The detail that stuck with me: only the 10 sparse-attention layers keep a KV cache. The 30 DeltaNet layers carry a fixed-size recurrent state instead — from the config, 32 value heads × 128×128 in FP32 is 2 MiB per layer, 60 MiB total, whether the prompt is ten tokens or a million. The 10 cache layers at BF16 cost 20 KiB per token, so 20 GiB at the full 1M window, where full attention in all 40 layers would run ~80 GiB. (Config arithmetic from the release materials — [HF blog](https://huggingface.co/blog/qwen4), [vLLM's day-0 post](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b). I can't run a 35B model on my laptop, so treat any benchmark numbers floating around as vendor-reported until independent runs land.)

So three quarters of a frontier-ish open model now bets on a fixed-size matrix memory. I wanted to see, at a size where I can watch it work, what that bet actually costs and buys. Not the trained model — the write rule underneath it.

## What this is

One head, numpy only, no training. Every mechanism answers the same question: a stream of (key, value) pairs goes in, then a query key comes back and you have to return the value. The recurrent ones keep a single 64×64 state matrix S (16 KiB in FP32) no matter how long the stream runs. Write is an outer product, read is S @ q. The mechanisms differ only in the write rule:

- **softmax (full cache)** — keep every pair, attend over all of them. The baseline that pays per token.
- **linear (additive)** — S += v k^T. Never forgets, never edits. This is plain linear attention.
- **gated linear** — S = 0.99·S + v k^T. Mamba2-style uniform decay: everything fades at the same rate.
- **delta rule** — S += β(v − S k) k^T. Read out what's currently stored under the incoming key, replace it. This is the Widrow–Hoff delta rule from 1960, and it's one step of online gradient descent on ||S k − v||². At β=1 with unit keys the write is exact: read k back immediately and you get v, whatever was there before.
- **gated delta** — the delta rule plus a decay gate α on the whole state. α near 1 is pure targeted editing; α near 0 flushes everything. Gated DeltaNet (Yang, Kautz & Hatamizadeh, 2024; ICLR 2025) is exactly this combination, with α and β learned per token.
- **LS oracle** — not a streaming memory. It buffers all pairs and solves the closed-form least-squares state S^T = (K^T K)⁻¹ K^T V. That's the best fixed-size linear memory that exists for a given pair set, so it's the ceiling every write rule is measured against.
- **block-sparse cache** — Qwen Sparse Attention in miniature: keep the full store, group tokens into blocks of 4, average each block's keys into an indexer key, and run exact attention only over the top blocks per query. Qwen4 does blocks of 4 with up to 512 blocks (2,048 tokens) per query.

Keys and values are random unit vectors, reads are decoded by nearest neighbour against the value codebook, and the tasks are MQAR-flavoured: write a pile of pairs, query them back. Random keys are the hard case — a trained model learns keys that interfere less — so read these numbers as what the write rule alone does, with no learned representations helping it.

## Run it

```bash
pip install -r requirements.txt
python demo.py            # all tables, ~12s, deterministic
python demo.py --quick    # one seed instead of five
python -m unittest discover -s tests   # 9 tests
```

Full output is saved in `examples/demo-output.txt`.

## What I got

Capacity first — recall as the number of stored pairs grows past the state dimension (d=64), one streaming pass, mean of 5 seeds:

```
pairs   softmax   additive   gated-lin   delta b=1   delta b=.3   LS oracle
32       1.000      1.000       1.000       1.000        1.000       1.000
64       1.000      1.000       0.991       0.909        0.997       1.000
128      1.000      0.969       0.800       0.530        0.934       1.000
192      1.000      0.895       0.568       0.360        0.767       0.981
256      1.000      0.750       0.423       0.264        0.594       0.887
```

The result I did not expect: **plain additive writes beat the delta rule on raw capacity**, and it isn't close at β=1. The delta rule's erasure step subtracts a slice of the whole state along each new key, including components belonging to earlier associations, so error piles up on the pairs written first. Additive spreads its interference evenly over everything, and nearest-neighbour decoding turns out to prefer even noise to skewed noise. β is a step size, not a virtue knob: β=0.3 recovers most of the gap (0.934 at 128 pairs) while keeping the delta rule's editing behaviour, which is where it actually shines — see below.

And the oracle row is the one that reframes everything: the 64×64 state *can* hold 128 random associations perfectly and 0.887 of 256. Every one-pass rule extracts only a fraction of what the state could hold. The gap between the oracle and the streaming rules is what training buys in a real model — learned keys, learned per-token β, gradient descent over epochs. Which the passes table makes concrete:

```
pairs   delta b=1 x1   delta b=1 x5   delta b=.5 x5   LS oracle
128          0.530          0.627           0.956       1.000
256          0.264          0.266           0.483       0.887
512          0.132          0.132           0.223       0.399
```

β=1 barely improves with five passes — on an inconsistent system (more pairs than the state can satisfy exactly) greedy projection cycles instead of converging, which is textbook Kaczmarz behaviour. Relax to β=0.5 and the passes climb toward the oracle. But look at the oracle at 512: 0.399. Even the best possible linear state collapses once associations outnumber dimensions by enough. That bound is real, and it's why Qwen4 is a hybrid rather than pure DeltaNet — the sparse-attention layers exist to recover exact tokens the state provably cannot hold.

Where the delta rule earns its keep is editing. Overwrite task — 48 pairs, then 16 keys rewritten with new values, correct means the *new* value:

```
softmax (full cache)   0.500
linear (additive)      0.500
gated linear a=.99     0.988
delta b=1.0            1.000
delta b=0.3            1.000
```

Two things here surprised me. The full cache only scores 0.500: it faithfully keeps both the old and new pair under the same key, attention splits between them, and the read is a coin flip. Exact memory is not the same as correct memory — a cache needs recency handling before it can answer "what's the current value." (Real transformers get this from position and causal order; my toy cache has neither.) And additive blends old + new into a vector that decodes to either, also 0.500. The delta rule replaces the association outright. Even β=0.3 gets 1.000, for a slightly subtle reason: at β<1 the first write only stores β·v, so the rewrite's new value always outweighs the old in the blend.

Then the context-shift task, which is what the gate is for. Context A writes 40 pairs; then the world changes — context B rewrites 20 of A's keys and adds 20 new ones. I score B recall and, separately, A leakage: A-only keys still answering with their stale A values.

```
linear (additive)      b_recall 0.710   a_leakage 1.000
gated linear a=.99     b_recall 0.985   a_leakage 0.990
delta b=1.0            b_recall 0.990   a_leakage 0.860
gated delta + flush    b_recall 0.985   a_leakage 0.000
```

Constant decay is nearly useless for flushing: α=0.99 over 40 B-writes still leaves A associations decodable (leakage 0.990), and it costs capacity everywhere else. The delta rule fixes the keys B actually rewrites but has no reason to touch A-only keys, so they leak. Only the gated version with one flush at the shift (α=0.02, standing in for a learned gate firing on the shift token) gets leakage to zero without hurting B. The gate's value is entirely in *when* it fires. A gate that drips constantly is just slow forgetting; a gate that fires on the right token is context management.

Finally the QSA miniature, 256 pairs, blocks of 4:

```
budget   1 block  (  4 tokens)   recall 0.952
budget   2 blocks (  8 tokens)   recall 0.985
budget   4 blocks ( 16 tokens)   recall 0.995
budget   8 blocks ( 32 tokens)   recall 0.998
budget  64 blocks (256 tokens)   recall 1.000
```

Opening 4 tokens out of 256 gets 0.952 — with random keys, a block's mean key still points roughly at its members, so the indexer rarely misses the right block. The honest caveat: block-sparse still stores the full KV (it saves attention compute, not memory). Qwen4's memory saving comes from paying that store on only 10 of 40 layers and capping each query at 2,048 tokens. Put the two halves together and the hybrid design reads as a division of labour: DeltaNet layers carry the running state cheaply and handle edits and flushes; sparse layers pay cache on a quarter of the network to recover exact distant tokens that no fixed-size state can guarantee.

## Rough edges

- No training anywhere. Keys, values, β and α are random or hand-set; a trained Gated DeltaNet learns all of them jointly, with short convolutions and many heads and layers composing. The Gated DeltaNet paper's recall numbers are much stronger than mine for exactly that reason. This repo isolates the write rule, which is the part I wanted to understand — but don't read the capacity table as "DeltaNet can't recall." Read it as "one streaming pass with unlearned keys extracts a fraction of the state's capacity, and here's the oracle proving the headroom exists."
- Nearest-neighbour decode against a codebook is a proxy for "the association survived," not a downstream loss. A read that's 0.6-correlated with the right value might be plenty for a next layer, or useless; the proxy can't tell.
- Recurrent form only. Real implementations train with a chunkwise parallel form (WY representation of the Householder-like transitions) so training stays matmul-heavy; I only implemented the recurrence, plus the parallel-vs-recurrent equivalence for plain linear attention as a test.
- The block-sparse toy uses random keys, which make block means well-separated. Trained keys cluster semantically, which changes indexer behaviour in both directions (means align better with members, but neighbouring blocks get confusable). The budget curve shape should survive; the exact numbers won't.
- One head, one layer, d=64. Multi-head splits change the capacity story — more, smaller states vs one big one at fixed total size is a real trade-off I didn't run.

## TODO

- Train keys/values/β end-to-end on the recall task (manual numpy gradients or a tiny autograd) and watch the gap to the oracle close — that's the experiment that would make the training story measured instead of argued.
- Multi-head sweep: fixed total state, vary head count and head dim.
- Chunkwise parallel delta form + equivalence test against the recurrence.
- Channel-wise decay (KDA-style) vs scalar gate on the shift task.
- Correlated keys: draw keys from a clustered distribution and see which write rule degrades most gracefully.

## Files

- `deltanet.py` — the mechanisms: softmax cache, linear/gated/delta/gated-delta states, block-sparse cache, LS oracle, parallel vs recurrent linear attention.
- `tasks.py` — capacity, overwrite, context-shift and block-sparse tasks.
- `demo.py` — the tables above.
- `tests/test_deltanet.py` — 9 tests (equivalence, exact delta writes, blending, flush, constant state size, oracle ordering).
- `examples/demo-output.txt` — full demo output from the run quoted here.
