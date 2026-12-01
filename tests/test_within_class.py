import numpy as np
import pandas as pd

from annbatch.samplers import RandomSampler, SequentialSampler
from annbatch.samplers._class_samplers._within_class import BoundWithinClassSampler as BoundClassSampler
from annbatch.samplers._class_samplers._within_class import WithinClassSampler as ClassSampler


def batches(sampler, n_obs):
    """Global row ids of every batch, as the Loader would assemble them."""
    for req in sampler.sample(n_obs):
        rows = np.concatenate([np.arange(s.start, s.stop) for s in req["requests"]])
        yield from (rows[split] for split in req["splits"])


def test_class_pure_and_short_runs():
    # interleaved runs of 3 rows: chunk_size=8 is rejected by today's ClassSampler (run-length rule)
    labels = np.tile(np.repeat(["a", "b", "c"], 3), 20)
    classes = pd.Categorical(labels)
    s = ClassSampler(8, 4, 4, classes=classes, num_samples=400, rng=np.random.default_rng(0))
    out = list(batches(s, len(labels)))
    assert sum(map(len, out)) == 400
    assert all(len(set(labels[b])) == 1 for b in out)


def test_without_replacement_covers_each_class_once():
    labels = np.repeat(["a", "b"], [40, 24])
    classes = pd.Categorical(labels)
    s = ClassSampler(
        8,
        2,
        8,
        classes=classes,
        num_samples=64,
        class_weights=np.array([40, 24]),
        within_class=RandomSampler(8, 1, 1),
        rng=np.random.default_rng(1),
    )
    rows = np.concatenate(list(batches(s, len(labels))))
    for c, n in [("a", 40), ("b", 24)]:
        got = rows[labels[rows] == c]
        # first n rows of a class are a permutation of that class: no repeats before the epoch ends
        assert len(set(got[:n].tolist())) == min(n, len(got))


def test_per_class_behaviour():
    labels = np.repeat(["ctrl", "pert"], [32, 32])
    s = ClassSampler(
        8,
        1,
        8,
        classes=pd.Categorical(labels),
        num_samples=64,
        within_class={"ctrl": SequentialSampler(8, 1, 1)},
        rng=np.random.default_rng(2),
    )
    ctrl = np.concatenate([b for b in batches(s, 64) if labels[b[0]] == "ctrl"])
    assert (np.sort(ctrl[:8]) == np.arange(8)).all()  # walked in order (rows shuffled within batch)


def test_bound_pairs_and_chains_and_survives_break():
    rng = np.random.default_rng(3)
    lines = np.array(["l0", "l1", "l2"])
    prim_labels = rng.choice(lines, 200)
    prim = ClassSampler(4, 4, 4, classes=pd.Categorical(prim_labels), num_samples=160, rng=np.random.default_rng(4))
    # own labels: (line, drug) tuples, matched on line (position 0)
    own_tuples = [(l, d) for l in rng.choice(lines, 300) for d in [rng.choice(["x", "y"])]]
    own = pd.Categorical(pd.Index(own_tuples, tupleize_cols=False))
    bound = BoundClassSampler(4, 4, 4, inner_sampler=prim, classes=own, on={0: 0}, rng=np.random.default_rng(5))
    bound2 = BoundClassSampler(4, 4, 4, inner_sampler=bound, classes=own, on={0: 0}, rng=np.random.default_rng(6))
    own_line = np.array([t[0] for t in own_tuples])
    for epoch in range(3):
        trio = zip(batches(prim, 200), batches(bound, 300), batches(bound2, 300), strict=True)
        for i, (a, b, c) in enumerate(trio):
            assert {prim_labels[a[0]]} == set(own_line[b]) == set(own_line[c])
            if epoch == 1 and i == 5:
                break  # a cut-short primary pass must not unpair later passes
