"""PROTOTYPE: a class sampler = (which class each batch comes from) x (a sampler per class for its rows).

- ``WithinClassSampler``: class per ``lcm(chunk_size, batch_size)`` rows ~ Categorical(p).
- ``BoundWithinClassSampler``: class per batch ~ p(y | x), x = the inner sampler's batch class.

Rows of class ``c`` come from ``within_class[c]``, any Sampler run over that class's rows as if they
were a dataset of their own (its runs concatenated into ``[0, n_c)``).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from annbatch.abc import Sampler
from annbatch.samplers._random_sampler import RandomSampler
from annbatch.samplers._utils import resolve_rng, validate_chunk_batch_preload_sizes
from annbatch.utils import split_given_size

if TYPE_CHECKING:
    from collections.abc import Iterator

    from annbatch.types import LoadRequest


class WithinClassSampler(Sampler):
    """Class-pure batches; ``within_class`` (a Sampler, or ``{label: Sampler}``) picks the rows of each class.

    Default ``within_class`` is ``RandomSampler(chunk_size, 1, 1, replacement=True)``, i.e. today's
    ClassSampler minus the run-length rule: a chunk crossing two runs of a class is just two reads.
    """

    def __init__(
        self,
        chunk_size: int,
        preload_nchunks: int,
        batch_size: int,
        *,
        classes: pd.Categorical,
        num_samples: int,
        class_weights: np.ndarray | None = None,
        within_class: Sampler | Mapping[object, Sampler] | None = None,
        rng: np.random.Generator | None = None,
    ):
        # batch i must be rows [i * batch_size, (i + 1) * batch_size) of the pass, which bound samplers rely on
        validate_chunk_batch_preload_sizes(chunk_size, preload_nchunks, batch_size)
        codes = np.asarray(classes.codes)
        if (codes < 0).any():
            raise ValueError("classes must not contain NA.")
        w = np.ones(len(classes.categories)) if class_weights is None else np.asarray(class_weights, dtype=float)
        w = np.where(np.bincount(codes, minlength=w.size) > 0, w, 0)
        self._classes, self._codes, self._p = classes, np.flatnonzero(w > 0), w[w > 0] / w[w > 0].sum()
        self._chunk_size, self._preload_nchunks, self._batch_size = chunk_size, preload_nchunks, batch_size
        self._num_samples, self._rng = num_samples, resolve_rng(rng)
        self._group_rows = math.lcm(chunk_size, batch_size)
        # per class: global start of each of its runs and where that run begins in [0, n_c)
        starts = np.flatnonzero(np.r_[True, np.diff(codes) != 0])
        lens = np.diff(np.r_[starts, codes.size])
        self._runs = {
            c: (starts[codes[starts] == c], np.r_[0, np.cumsum(lens[codes[starts] == c])]) for c in self._codes
        }
        self._default = RandomSampler(chunk_size, 1, 1, replacement=True)
        if isinstance(within_class, Sampler):
            self._default = within_class
        self._within = within_class if isinstance(within_class, Mapping) else {}

    @property
    def classes(self) -> pd.Categorical:
        return self._classes

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def shuffle(self) -> bool:
        return True

    def n_batches(self, n_obs: int) -> int:
        return math.ceil(self._num_samples / self._batch_size)

    def validate(self, n_obs: int) -> None:
        if n_obs != len(self._classes):
            raise ValueError(f"classes length ({len(self._classes)}) does not match loader n_obs ({n_obs}).")

    def _pass_seed(self) -> int:
        # exactly one draw from self._rng per pass: bound samplers replay a pass by repeating it
        return int(self._rng.integers(np.iinfo(np.int64).max))

    def _group_classes(self, seed: int) -> np.ndarray:
        """The class of each group of ``_group_rows`` rows in the pass seeded by ``seed``."""
        n_groups = math.ceil(self._num_samples / self._group_rows)
        return np.random.default_rng([0, seed]).choice(self._codes, size=n_groups, p=self._p)

    def _class_rows(self, c: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` global row ids of class ``c``, in the order its sampler draws them (repeating epochs)."""
        sampler = copy.deepcopy(self._within.get(self._classes.categories[c], self._default))
        sampler.rng, sampler.mask = rng, slice(0, None)
        run_start, offset = self._runs[c]
        ids = []
        while sum(map(len, ids)) < n:
            ids += [np.arange(s.start, s.stop) for r in sampler.sample(int(offset[-1])) for s in r["requests"]]
        v = np.concatenate(ids)[:n]
        run = np.searchsorted(offset, v, side="right") - 1
        return run_start[run] + v - offset[run]

    def _sample(self, n_obs: int) -> Iterator[LoadRequest]:
        seed = self._pass_seed()
        row_class = np.repeat(self._group_classes(seed), self._group_rows)[: self._num_samples]
        ids = np.empty(self._num_samples, dtype=np.int64)
        for c in np.unique(row_class):
            ids[row_class == c] = self._class_rows(c, int((row_class == c).sum()), np.random.default_rng([1, seed, c]))
        rng = np.random.default_rng([2, seed])
        for window in split_given_size(ids, self._chunk_size * self._preload_nchunks):
            cuts = np.flatnonzero(np.diff(window) != 1) + 1
            requests = [slice(int(r[0]), int(r[-1]) + 1) for r in np.split(window, cuts)]
            splits = split_given_size(np.arange(window.size), self._batch_size)
            for b in splits:
                rng.shuffle(b)
            yield {"requests": requests, "splits": splits}


class BoundWithinClassSampler(WithinClassSampler):
    """Batch ``i`` is drawn from a class matching the inner sampler's batch ``i`` on the ``on`` label positions.

    Holds a copy of ``inner_sampler`` and replays its class draws each pass, so it stays paired with any
    other copy of it (e.g. the primary loader's). One group per batch, so there is no lcm rule here.
    """

    def __init__(
        self,
        chunk_size: int,
        preload_nchunks: int,
        batch_size: int,
        *,
        inner_sampler: WithinClassSampler,
        classes: pd.Categorical,
        on: dict[int, int] | None = None,
        class_weights: np.ndarray | None = None,
        within_class: Sampler | Mapping[object, Sampler] | None = None,
        rng: np.random.Generator | None = None,
    ):
        self._inner = copy.deepcopy(inner_sampler)
        num_samples = self._inner.n_batches(len(self._inner.classes)) * batch_size
        super().__init__(
            chunk_size, preload_nchunks, batch_size, classes=classes, num_samples=num_samples,
            class_weights=class_weights, within_class=within_class, rng=copy.deepcopy(rng),
        )  # fmt: skip
        self._group_rows = batch_size
        inner_labels, own_labels = self._inner.classes.categories, classes.categories
        if on is not None:  # compare only the paired positions; a scalar label is a 1-tuple
            inner_labels = [tuple((lab if isinstance(lab, tuple) else (lab,))[i] for i in on) for lab in inner_labels]
            own_labels = [
                tuple((lab if isinstance(lab, tuple) else (lab,))[j] for j in on.values()) for lab in own_labels
            ]
        p = pd.Series(self._p, index=self._codes)
        self._matches = {}  # inner class -> (own classes, their probabilities)
        for x in self._inner._codes:
            ys = np.array([y for y in self._codes if own_labels[y] == inner_labels[x]], dtype=int)
            if ys.size == 0:
                raise ValueError(f"classes has no match for inner class {self._inner.classes.categories[x]!r}.")
            self._matches[x] = (ys, (p[ys] / p[ys].sum()).to_numpy())

    def _group_classes(self, seed: int) -> np.ndarray:
        inner = self._inner
        x = np.repeat(inner._group_classes(inner._pass_seed()), inner._group_rows // inner._batch_size)
        x = x[: inner.n_batches(len(inner.classes))]
        rng, y = np.random.default_rng([0, seed]), np.empty_like(x)
        for c in np.unique(x):
            ys, p = self._matches[c]
            y[x == c] = rng.choice(ys, size=int((x == c).sum()), p=p)
        return y
