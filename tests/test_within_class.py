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


def test_bound_pairs_through_loader_with_different_sizes():
    import anndata as ad
    import pytest

    from annbatch import Loader

    rng = np.random.default_rng(7)
    # primary: drug x line; partner: controls per line, matched on line. Runs of random length.
    prim_lab = np.repeat(rng.choice(["l0|d0", "l0|d1", "l1|d0", "l2|d1"], 40), rng.integers(1, 9, 40))
    ctrl_lab = np.repeat(rng.choice(["l0", "l1", "l2"], 30), rng.integers(1, 9, 30))
    prim_cls = pd.Categorical(pd.Index([tuple(x.split("|")) for x in prim_lab], tupleize_cols=False))
    ctrl_cls = pd.Categorical(ctrl_lab)

    # num_samples not a multiple of batch_size: the primary's last batch is short
    prim = ClassSampler(4, 4, 8, classes=prim_cls, num_samples=150, rng=np.random.default_rng(8))
    bound = BoundClassSampler(
        3, 8, 6, inner_sampler=prim, classes=ctrl_cls, on={0: 0}, within_class=RandomSampler(3, 1, 1)
    )
    bound2 = BoundClassSampler(5, 2, 2, inner_sampler=bound, classes=ctrl_cls)

    def loader(sampler, n):
        x = np.arange(n, dtype=np.float32)[:, None]  # X holds the row id
        return Loader(batch_sampler=sampler, return_index=True).add_adata(ad.AnnData(X=x))

    loaders = [loader(prim, len(prim_lab)), loader(bound, len(ctrl_lab)), loader(bound2, len(ctrl_lab))]
    for _ in range(2):
        n = 0
        for a, b, c in zip(*loaders, strict=True):
            line = {prim_cls[i][0] for i in a["index"]}
            assert len(line) == 1
            assert line == set(ctrl_lab[b["index"]]) == set(ctrl_lab[c["index"]])
            assert (len(a["index"]), len(b["index"]), len(c["index"])) == (8 if n < 18 else 6, 6, 2)
            n += 1
        assert n == 19

    with pytest.raises(ValueError, match="divisible"):
        ClassSampler(4, 3, 8, classes=prim_cls, num_samples=8)
