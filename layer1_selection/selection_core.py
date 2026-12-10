"""Per-model Layer-1 target selection: a shared core plus far-apart per-model parts.

Pure logic (numpy + torch), no I/O, so it is unit-tested on small data and runs unchanged on a Kaggle GPU.

How the numbers are made (layer1_selection/README.md):

1. ``source_shares``: for each benchmark, the share of its questions whose top-1 neighbour comes from each
   NuminaMath source.
2. ``benchmark_quotas`` -> ``source_totals``: each benchmark's ``per_benchmark`` questions split by its shares
   (largest remainder, so every benchmark gives exactly ``per_benchmark``), then summed per source.
3. ``split_shared``: ``shared_fraction`` of every source's total is the core all models run; the rest is each
   model's own part. Rounded by largest remainder so the core is exactly ``shared_fraction`` of the whole.
4. ``select_core_and_models``: greedy farthest-point selection over ONE set of picks. Every new row is the
   allowed candidate whose highest cosine to everything already picked (the core and every model's picks,
   all sources) is lowest. The core is picked first; then the models take turns, one row each, inside their
   remaining per-source quotas. Measuring against every pick makes a model's rows far from its own rows
   (inner), from the other models' rows (outer) and from the core, across all sources (overall).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def largest_remainder(total: int, weights: Mapping[str, float]) -> Dict[str, int]:
    """Integers summing to ``total`` in proportion to ``weights`` (ties: larger weight, then name)."""
    if total < 0:
        raise ValueError("total must be non-negative")
    items = [(k, float(w)) for k, w in weights.items() if float(w) > 0]
    weight_sum = sum(w for _, w in items)
    if not items or weight_sum <= 0:
        if total:
            raise ValueError("no positive weight to share a non-zero total")
        return {k: 0 for k in weights}
    exact = {k: total * w / weight_sum for k, w in items}
    out = {k: int(np.floor(v)) for k, v in exact.items()}
    left = total - sum(out.values())
    order = sorted(items, key=lambda kw: (-(exact[kw[0]] - out[kw[0]]), -kw[1], kw[0]))
    for k, _ in order[:left]:
        out[k] += 1
    return {k: out.get(k, 0) for k in weights}


def source_shares(top1_sources: Sequence[str]) -> Dict[str, float]:
    """Share of questions per top-1 source, largest first."""
    if not len(top1_sources):
        raise ValueError("no questions")
    values, counts = np.unique(np.asarray(top1_sources, dtype=object), return_counts=True)
    shares = {str(v): c / len(top1_sources) for v, c in zip(values, counts)}
    return dict(sorted(shares.items(), key=lambda kv: (-kv[1], kv[0])))


def benchmark_quotas(shares: Mapping[str, Mapping[str, float]], per_benchmark: int) -> Dict[str, Dict[str, int]]:
    """Each benchmark's ``per_benchmark`` questions split by its source shares."""
    return {bench: largest_remainder(per_benchmark, s) for bench, s in shares.items()}


def source_totals(quotas: Mapping[str, Mapping[str, int]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for per_source in quotas.values():
        for source, n in per_source.items():
            out[source] = out.get(source, 0) + int(n)
    return dict(sorted(((s, n) for s, n in out.items() if n), key=lambda kv: (-kv[1], kv[0])))


def split_shared(totals: Mapping[str, int], shared_fraction: float) -> Tuple[Dict[str, int], Dict[str, int]]:
    """(core per source, each model's own part per source); the core is exactly round(fraction * sum)."""
    if not 0 <= shared_fraction <= 1:
        raise ValueError("shared_fraction must be in [0, 1]")
    grand = sum(totals.values())
    core = largest_remainder(int(round(shared_fraction * grand)), totals) if grand else {k: 0 for k in totals}
    own = {s: totals[s] - core[s] for s in totals}
    return core, own


def check_capacity(pool_sizes: Mapping[str, int], core: Mapping[str, int], own: Mapping[str, int],
                   n_models: int) -> Dict[str, Dict[str, int]]:
    """Rows needed vs available per source; raises if a source cannot supply its quota."""
    table = {}
    short = []
    for s in core:
        need = core[s] + n_models * own[s]
        have = int(pool_sizes.get(s, 0))
        table[s] = {"needed": need, "available": have}
        if need > have:
            short.append(f"{s}: needs {need}, has {have}")
    if short:
        raise ValueError("Not enough eligible rows: " + "; ".join(short))
    return table


def _device(device: Optional[str]):
    import torch

    if device:
        return torch.device(device)
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _unit_matrix(vectors, dev):
    """Row-normalised matrix on ``dev`` (float16 on a GPU, float32 on a CPU), normalised in float32 chunks.

    A tensor already on ``dev`` in that dtype with unit rows is returned as it is (no copy: a 4096-d corpus slice
    is gigabytes on a 15 GB T4); everything else is copied.
    """
    import torch

    x = vectors if isinstance(vectors, torch.Tensor) else torch.as_tensor(np.asarray(vectors))
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    if isinstance(vectors, torch.Tensor) and x.device == dev and x.dtype == dtype and x.shape[0]:
        norms = x[:: max(1, x.shape[0] // 1024)].float().norm(dim=1)
        if bool(((norms - 1).abs() < 1e-2).all()):
            return x
    out = torch.empty(x.shape, dtype=dtype, device=dev)
    for i in range(0, x.shape[0], 65536):
        part = x[i:i + 65536].to(dev).float()  # a float16 sum of squares overflows for 4096 dims
        out[i:i + 65536] = (part / part.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(dtype)
    return out


def isolation_mask(vectors, groups: Sequence[str], quantile: float, k: int = 10, reference_size: int = 20000,
                   seed: int = 42, device: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(keep mask, density) dropping each group's most isolated ``quantile`` of rows.

    Density = cosine to the k-th nearest row of a seeded random reference sample of the same group (the row
    itself excluded). Farthest-point selection otherwise fills its first picks with outliers: parsing
    leftovers, odd notation, problems unlike anything else. ``quantile`` 0 keeps every row.
    """
    import torch

    groups = np.asarray(groups, dtype=object)
    keep = np.ones(len(groups), dtype=bool)
    density = np.zeros(len(groups), dtype=np.float32)
    if quantile <= 0:
        return keep, density
    dev = _device(device)
    rng = np.random.default_rng(seed)
    for g in sorted(set(groups)):
        rows = np.flatnonzero(groups == g)
        ref = rows if len(rows) <= reference_size else np.sort(rng.choice(rows, reference_size, replace=False))
        r = _unit_matrix(vectors[ref] if not hasattr(vectors, "index_select") else vectors[torch.as_tensor(ref, device=vectors.device)], dev)
        kk = min(k + 1, len(ref))
        dens = np.empty(len(rows), dtype=np.float32)
        for i in range(0, len(rows), 8192):
            part = rows[i:i + 8192]
            q = _unit_matrix(vectors[part] if not hasattr(vectors, "index_select") else vectors[torch.as_tensor(part, device=vectors.device)], dev)
            # k+1 nearest so a row that is in the reference sample skips itself (its own cosine is the top one).
            top = torch.topk((q @ r.T).float(), kk, dim=1).values
            in_ref = torch.as_tensor(np.isin(part, ref), device=dev)
            dens[i:i + len(part)] = torch.where(in_ref, top[:, -1], top[:, -2 if kk > 1 else -1]).cpu().numpy()
        density[rows] = dens
        cut = np.quantile(dens, quantile)
        keep[rows] = dens > cut
    return keep, density


def select_core_and_models(
    vectors,
    groups: Sequence[str],
    core_quota: Mapping[str, int],
    own_quota: Mapping[str, int],
    n_models: int,
    seed: int = 42,
    device: Optional[str] = None,
    outer_weight: float = 1.0,
    allowed: Optional[np.ndarray] = None,
    progress_every: int = 0,
    conflicts: Optional[Callable[[int, object], Sequence[int]]] = None,
) -> Tuple[List[int], List[List[int]]]:
    """Greedy farthest-point (max-min, Gonzalez) selection of a core and ``n_models`` own parts.

    Returns positions into ``vectors`` ([N, d], numpy or torch; normalised here). ``groups``: each candidate's
    source; quotas are per source. ``allowed`` (optional bool mask) removes rows, e.g. ``isolation_mask``.

    Distances are ``1 - cosine``. The core is picked first, each row the one farthest from every core row so far.
    Then the models take turns, one row each, inside their remaining per-source quotas; for model ``m`` a
    candidate's distance is ``min(inner, outer / outer_weight)`` where ``inner`` = distance to the core and to
    ``m``'s own picks and ``outer`` = distance to the other models' picks. ``outer_weight`` 1 (default) is one
    max-min over every pick; below 1 the other models count less than the model's own rows; 0 ignores them.
    The first pick is a seeded random row of the group with the largest quota; the rest are deterministic.
    ``conflicts(idx, cosines)`` (optional) names the rows a pick rules out for everyone (e.g. its near-copies,
    ``CopyFinder.copies``); ``cosines`` is the pick's cosine to every candidate, already computed here.
    """
    import torch

    if not 0 <= outer_weight <= 1:
        raise ValueError("outer_weight must be in [0, 1]")
    groups = np.asarray(groups, dtype=object)
    names = sorted(set(core_quota) | set(own_quota))
    if set(groups) - set(names):
        raise ValueError(f"candidates of groups without a quota: {sorted(set(groups) - set(names))}")
    dev = _device(device)
    x = _unit_matrix(vectors, dev)
    n = x.shape[0]
    gid = torch.as_tensor(np.array([names.index(g) for g in groups]), dtype=torch.long, device=dev)
    ok = torch.ones(n, dtype=torch.bool, device=dev) if allowed is None else torch.as_tensor(
        np.array(allowed, dtype=bool, copy=True), device=dev)
    if ok.shape != (n,):
        raise ValueError("allowed must have one value per candidate")
    inf = float("inf")
    # Distance of every candidate to the nearest pick of: the core, and each model.
    near_core = torch.full((n,), inf, device=dev)
    near_model = torch.full((n_models, n), inf, device=dev)
    taken = torch.zeros(n, dtype=torch.bool, device=dev)
    rng = np.random.default_rng(seed)

    quota = {"core": core_quota, **{m: own_quota for m in range(n_models)}}
    remaining = {a: torch.tensor([int(q.get(g, 0)) for g in names], device=dev) for a, q in quota.items()}
    picks: Dict[object, List[int]] = {a: [] for a in quota}
    total_needed = sum(int(r.sum()) for r in remaining.values())
    done = 0

    def distance(agent):
        if agent == "core":
            return near_core
        inner = torch.minimum(near_core, near_model[agent])
        if n_models == 1 or outer_weight == 0:
            return inner
        others = torch.cat([near_model[:agent], near_model[agent + 1:]]).min(0).values
        return torch.minimum(inner, others / outer_weight)

    def pick(agent) -> int:
        can = ok & (~taken) & (remaining[agent][gid] > 0)
        if not bool(can.any()):
            raise ValueError(f"no allowed candidate left for {agent!r}")
        if done == 0:
            first = max(names, key=lambda g: (int(remaining[agent][names.index(g)]), g))
            rows = torch.nonzero(can & (gid == names.index(first))).flatten().cpu().numpy()
            return int(rows[rng.integers(len(rows))])
        score = torch.where(can, distance(agent), torch.full((n,), -inf, device=dev))
        return int(torch.argmax(score))

    def take(agent, idx: int) -> None:
        nonlocal done
        taken[idx] = True
        remaining[agent][gid[idx]] -= 1
        picks[agent].append(idx)
        cos = (x @ x[idx]).float()
        target = near_core if agent == "core" else near_model[agent]
        torch.minimum(target, 1.0 - cos, out=target)
        if conflicts is not None:
            ruled_out = np.asarray(conflicts(idx, cos), dtype=np.int64)
            if ruled_out.size:
                ok[torch.as_tensor(ruled_out, device=dev)] = False
        done += 1
        if progress_every and done % progress_every == 0:
            print(f"  picked {done}/{total_needed}", flush=True)

    while int(remaining["core"].sum()) > 0:
        take("core", pick("core"))
    active = [m for m in range(n_models) if int(remaining[m].sum()) > 0]
    while active:
        for m in list(active):
            take(m, pick(m))
            if int(remaining[m].sum()) == 0:
                active.remove(m)
    return picks["core"], [picks[m] for m in range(n_models)]


def nearest_neighbour_cosine(vectors, rows: Sequence[int], others: Optional[Sequence[int]] = None,
                             device: Optional[str] = None) -> np.ndarray:
    """For each row: highest cosine to another row of ``rows`` (or, with ``others``, to a row of ``others``)."""
    import torch

    dev = torch.device(device) if device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    x = torch.as_tensor(np.asarray(vectors)) if not isinstance(vectors, torch.Tensor) else vectors

    def unit(idx):
        part = x[torch.as_tensor(np.asarray(idx, dtype=np.int64), device=x.device)].to(dev).float()
        return part / part.norm(dim=1, keepdim=True).clamp_min(1e-12)

    a = unit(rows)
    b = a if others is None else unit(others)
    out = []
    for i in range(0, a.shape[0], 4096):
        sim = a[i:i + 4096] @ b.T
        if others is None:
            sim[torch.arange(sim.shape[0]), torch.arange(i, i + sim.shape[0])] = -float("inf")
        out.append(sim.max(1).values.cpu().numpy())
    return np.concatenate(out)



# ---------------------------------------------------------------------------------------------------------------
# Near-copies: ONE rule, applied to all pairs (no top-k shortcut)
# ---------------------------------------------------------------------------------------------------------------
# Two questions are copies when they have the same duplicate key (the corpus filter's text key, numbers ignored), or
# their word-feature similarity (src.duplicate_guard.text_similarity) is >= 0.55 while MathLeap cosine >= 0.80, or
# the text similarity is >= 0.85 while the cosine is >= 0.60. Text alone fires on different problems that share
# LaTeX (cosine 0.3-0.4); cosine alone cannot tell a copy from a related problem; a copy with other numbers
# ("a train travels 360 miles..." / "a plane travels 1200 miles...") has text 0.91 at cosine 0.77.
COPY_RULE = {"text": 0.55, "cosine": 0.80, "strong_text": 0.85, "strong_cosine": 0.60}


def feature_matrix(feature_sets: Sequence, vocabulary: Optional[Dict[str, int]] = None):
    """(binary CSR [rows, vocabulary], vocabulary, sizes) of text feature sets; unknown features only count in size."""
    from scipy import sparse

    grow = vocabulary is None
    vocabulary = {} if vocabulary is None else vocabulary
    indptr, indices, sizes = [0], [], []
    for features in feature_sets:
        for f in features:
            j = vocabulary.get(f)
            if j is None and grow:
                j = vocabulary[f] = len(vocabulary)
            if j is not None:
                indices.append(j)
        indptr.append(len(indices))
        sizes.append(len(features))
    m = sparse.csr_matrix((np.ones(len(indices), dtype=np.float32), np.asarray(indices, dtype=np.int64),
                           np.asarray(indptr, dtype=np.int64)), shape=(len(sizes), max(len(vocabulary), 1)))
    return m, vocabulary, np.asarray(sizes, dtype=np.float64)


class CopyFinder:
    """Every row of a pool that is a near-copy (COPY_RULE) of a question, exact over the whole pool.

    ``vectors``: the pool's embeddings; ``features``: its text feature sets; ``keys``: its duplicate keys. A query is
    (vector, feature set, key). The cosine row is computed on the device; every row at or above the lower cosine bound
    gets the exact text similarity (sparse); rows with the query's key are copies whatever their cosine.
    """

    def __init__(self, vectors, features: Sequence, keys: Sequence[str], rule: Optional[Mapping[str, float]] = None,
                 device: Optional[str] = None):
        self.dev = _device(device)
        self.x = _unit_matrix(vectors, self.dev)
        self.rule = dict(COPY_RULE if rule is None else rule)
        self.features, self.keys = list(features), list(keys)
        self.f, self.vocabulary, sizes = feature_matrix(self.features)
        self.norm = np.sqrt(np.maximum(sizes, 1))
        self.empty = sizes == 0
        self.by_key: Dict[str, List[int]] = {}
        for i, k in enumerate(self.keys):
            self.by_key.setdefault(k, []).append(i)

    def __len__(self) -> int:
        return self.x.shape[0]

    def copies(self, vector=None, features=None, key=None, cosines=None) -> np.ndarray:
        """Pool positions that are copies of the query (``cosines``: its cosine to every pool row, if known)."""
        import torch

        if cosines is None:
            q = _unit_matrix(np.asarray(vector, dtype=np.float32).reshape(1, -1), self.dev)[0]
            cosines = (self.x @ q).float()
        hits = set(self.by_key.get(key, ())) if key is not None else set()
        cand = torch.nonzero(cosines >= self.rule["strong_cosine"]).flatten()
        if len(cand) and features:
            cols = [self.vocabulary[f] for f in features if f in self.vocabulary]
            if cols:
                cand_np = cand.cpu().numpy()
                cos = cosines[cand].cpu().numpy()
                from scipy import sparse
                query = sparse.csc_matrix((np.ones(len(cols), dtype=np.float32), (cols, np.zeros(len(cols), dtype=np.int64))),
                                          shape=(self.f.shape[1], 1))
                inter = (self.f[cand_np] @ query).toarray().ravel()
                text = inter / (self.norm[cand_np] * np.sqrt(len(features)))
                text[self.empty[cand_np]] = 0.0
                hit = ((text >= self.rule["text"]) & (cos >= self.rule["cosine"])) | (text >= self.rule["strong_text"])
                hits.update(int(i) for i in cand_np[hit])
        return np.asarray(sorted(hits), dtype=np.int64)

    def copies_of_many(self, vectors, features: Sequence, keys: Sequence[str], chunk: int = 256) -> List[np.ndarray]:
        """``copies`` for many queries (one cosine block at a time)."""
        q = _unit_matrix(vectors, self.dev)
        out = []
        for i in range(0, q.shape[0], chunk):
            block = (q[i:i + chunk] @ self.x.T).float()
            out += [self.copies(features=features[i + j], key=keys[i + j], cosines=block[j])
                    for j in range(block.shape[0])]
        return out

    def copy_pairs_inside(self) -> List[Tuple[int, int]]:
        """Every (i, j), i < j, of the pool that are copies of each other (exact under the rule)."""
        pairs = []
        for i, found in enumerate(self.copies_of_many(self.x, self.features, self.keys)):
            pairs += [(i, int(j)) for j in found if j > i]
        return pairs
