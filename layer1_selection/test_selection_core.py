"""Tests of selection_core (run: python -m pytest layer1_selection -q)."""
import os
import sys

import numpy as np
try:
    import pytest
except ImportError:  # the runner below works without pytest
    pytest = None

sys.path.insert(0, os.path.dirname(__file__))
from selection_core import (benchmark_quotas, check_capacity, largest_remainder, nearest_neighbour_cosine,  # noqa: E402
                            select_core_and_models, source_shares, source_totals, split_shared)


def test_largest_remainder_sums_exactly():
    out = largest_remainder(1200, {"a": 14 / 30, "b": 9 / 30, "c": 5 / 30, "d": 1 / 30, "e": 1 / 30})
    assert sum(out.values()) == 1200 and out == {"a": 560, "b": 360, "c": 200, "d": 40, "e": 40}
    assert sum(largest_remainder(1200, {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}).values()) == 1200


def test_shares_quotas_and_core_split():
    shares = {"x": source_shares(["s1"] * 7 + ["s2"] * 3), "y": source_shares(["s2"] * 5 + ["s3"] * 5)}
    quotas = benchmark_quotas(shares, 1200)
    assert all(sum(q.values()) == 1200 for q in quotas.values())
    totals = source_totals(quotas)
    assert totals == {"s2": 960, "s1": 840, "s3": 600}
    core, own = split_shared(totals, 0.3)
    assert sum(core.values()) == 720 and sum(own.values()) == 1680
    assert all(core[s] + own[s] == totals[s] for s in totals)
    try:
        check_capacity({"s1": 100, "s2": 5000, "s3": 5000}, core, own, 4)
        raise AssertionError("expected a capacity error")
    except ValueError:
        pass


def _data(n=600, d=16, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32)
    groups = np.array(["a"] * 300 + ["b"] * 200 + ["c"] * 100, dtype=object)
    return x, groups


def test_selection_counts_core_and_disjoint_parts():
    x, groups = _data()
    core_q, own_q = {"a": 9, "b": 6, "c": 3}, {"a": 21, "b": 14, "c": 7}
    core, parts = select_core_and_models(x, groups, core_q, own_q, 4, seed=1, device="cpu")
    assert len(core) == 18 and [len(p) for p in parts] == [42] * 4
    everything = core + [i for p in parts for i in p]
    assert len(set(everything)) == len(everything)  # core and parts never overlap
    for g in "abc":
        assert sum(groups[i] == g for i in core) == core_q[g]
        for p in parts:
            assert sum(groups[i] == g for i in p) == own_q[g]
    # deterministic for a seed
    assert select_core_and_models(x, groups, core_q, own_q, 4, seed=1, device="cpu") == (core, parts)


def test_selection_is_more_spread_than_random():
    x, groups = _data(n=3000, d=8, seed=3)
    groups = np.array(["a"] * 3000, dtype=object)
    core, parts = select_core_and_models(x, groups, {"a": 30}, {"a": 70}, 4, seed=0, device="cpu")
    picked = core + [i for p in parts for i in p]
    rand = np.random.default_rng(0).choice(3000, len(picked), replace=False)
    assert nearest_neighbour_cosine(x, picked, device="cpu").mean() < nearest_neighbour_cosine(x, rand, device="cpu").mean()
    # each model's own part is also spread inside itself
    for p in parts:
        r = np.random.default_rng(1).choice(3000, len(p), replace=False)
        assert nearest_neighbour_cosine(x, p, device="cpu").mean() < nearest_neighbour_cosine(x, r, device="cpu").mean()


def test_isolation_mask_drops_the_outliers():
    from selection_core import isolation_mask
    rng = np.random.default_rng(5)
    centre = rng.normal(size=16)
    cluster = centre + 0.1 * rng.normal(size=(200, 16))
    outliers = rng.normal(size=(4, 16)) * 3
    x = np.vstack([cluster, outliers]).astype(np.float32)
    keep, dens = isolation_mask(x, ["a"] * 204, quantile=0.02, k=5, reference_size=100, device="cpu")
    assert not keep[200:].any() and keep[:200].sum() >= 195


def test_allowed_mask_and_outer_weight():
    x, groups = _data(seed=7)
    allowed = np.ones(len(x), dtype=bool)
    allowed[::2] = False
    core, parts = select_core_and_models(x, groups, {"a": 3, "b": 2, "c": 1}, {"a": 6, "b": 4, "c": 2}, 4,
                                         device="cpu", allowed=allowed)
    assert all(allowed[i] for i in core + [i for p in parts for i in p])
    # with the other models ignored, the parts still never share a row and keep their quotas
    core0, parts0 = select_core_and_models(x, groups, {"a": 3, "b": 2, "c": 1}, {"a": 6, "b": 4, "c": 2}, 4,
                                           device="cpu", outer_weight=0.0)
    flat = core0 + [i for p in parts0 for i in p]
    assert len(set(flat)) == len(flat) and [len(p) for p in parts0] == [12] * 4



def test_copy_finder_applies_the_rule_exactly():
    from selection_core import CopyFinder
    from src_stub import feats
    texts = ["a train travels 360 miles in 3 hours how many more hours does it need",   # 0
             "a plane travels 1200 miles in 3 hours how many more hours does it need",  # 1 numbers and noun changed
             "compute the area of a circle of radius r",                                # 2
             "find the remainder when 2 to the 100 is divided by 7"]                    # 3
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 32)).astype(np.float32)
    x[1] = x[0] + 0.5 * rng.normal(size=32).astype(np.float32)   # cosine ~0.9 with row 0
    keys = ["k0", "k1", "k2", "k0"]                              # row 3 shares row 0's key
    f = [feats(t) for t in texts]
    finder = CopyFinder(x, f, keys, device="cpu")
    found = finder.copies(x[0], f[0], keys[0]).tolist()
    assert 0 in found and 1 in found and 3 in found and 2 not in found
    pairs = finder.copy_pairs_inside()
    assert (0, 1) in pairs and (0, 3) in pairs and all(2 not in p for p in pairs)
    # identical text but opposite meaning vectors and no shared key: the cosine bound keeps it apart
    far = CopyFinder(np.stack([x[2], -x[2]]), [f[2], f[2]], ["a", "b"], device="cpu")
    assert far.copies(x[2], f[2], "a").tolist() == [0]


def test_conflicts_rule_out_rows_for_every_model():
    x, _ = _data(n=400, d=8, seed=9)
    groups = np.array(["a"] * 400, dtype=object)
    partner = lambda i: i ^ 1                                   # rows 2k and 2k+1 are "copies"
    core, parts = select_core_and_models(x, groups, {"a": 10}, {"a": 20}, 4, device="cpu",
                                         conflicts=lambda idx, cos: [partner(idx)])
    mask = np.ones(400, dtype=bool)
    select_core_and_models(x, groups, {"a": 10}, {"a": 20}, 4, device="cpu", allowed=mask,
                           conflicts=lambda idx, cos: [partner(idx)])
    assert mask.all()  # the caller's mask is never changed
    picked = set(core + [i for p in parts for i in p])
    assert len(picked) == 90 and not any(partner(i) in picked for i in picked)


if __name__ == "__main__":
    import traceback
    failed = 0
    for name in sorted(k for k in dict(globals()) if k.startswith("test_")):
        try:
            globals()[name]()
            print("PASS", name)
        except Exception:
            failed += 1
            print("FAIL", name)
            traceback.print_exc()
    sys.exit(failed)
