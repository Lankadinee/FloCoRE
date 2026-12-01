"""Per-table selectivity in the form the join engine consumes.

Every table exposes a per-cluster selectivity vector ``cluster_sel(t, preds)`` (length
K_t) and the fixed per-row cluster ids ``cluster_ids(t)``; a row's selectivity is
``sel_K[cluster_ids]``. Within a cluster the predicated columns are combined by CoLSE
over the flow pair copulas (gated pairs; independent pairs use u * v); the copula of
each active pair is decoded for the query (``decode(pid)``) and read at the pair's
drift-dial position (``dials[t].t[pid]``). Global (root / tiny) tables are one cluster
with a Gaussian-copula CoLSE.

Inference reads nothing but the checkpoint: the join-key columns are stored in it
(``keys``), and the drift dial of every table is calibrated from the stored build-time
reference (``dial_rho0``) at construction; ``observe(t, pid, U, cl)`` re-positions a pair
from fresh jittered-PIT rows for every later query.
"""
from __future__ import annotations

import itertools

import numpy as np

from .colse import colse_fm_prob
from .copula.dial import DialTracker
from .copula.flow import make_copula
from .gaussian import colse_rect_batch
from .marginals import ClusterCDF


def bounds(conds, date_int):
    """[(op, v), ...] -> (lo, hi, lo_strict, hi_strict). Strict bounds on integer dates step by 1 (inclusive);
    on other columns they are flagged so the boundary atom is excluded: P(X > lo) = 1 - P(X <= lo), P(X < hi)."""
    lo = hi = None; ls = hs = False
    for op, v in conds:
        if op == "<":
            h = (v - 1) if date_int else v
            if hi is None or h < hi:
                hi, hs = h, (not date_int)
            elif h == hi:
                hs = hs or (not date_int)
        elif op == "<=":
            if hi is None or v < hi:
                hi, hs = v, False
        elif op == ">":
            l = (v + 1) if date_int else v
            if lo is None or l > lo:
                lo, ls = l, (not date_int)
            elif l == lo:
                ls = ls or (not date_int)
        elif op == ">=":
            if lo is None or v > lo:
                lo, ls = v, False
        else:
            lo = hi = v; ls = hs = False
    return lo, hi, ls, hs


def _pair_cdf_factory(cols, views, cl):
    name_of = {i + 1: c for i, c in enumerate(cols)}

    def pair_cdf(ci, cj, u, v):
        a, b = name_of[ci], name_of[cj]
        if (a, b) in views:
            fc, sw = views[(a, b)], False
        elif (b, a) in views:
            fc, sw = views[(b, a)], True
        else:
            return u * v                                   # ungated pair: independent
        U = np.stack([v, u], 1) if sw else np.stack([u, v], 1)
        return fc.cdf_lookup_multi(np.clip(U, 1e-6, 1 - 1e-6), cl)
    return pair_cdf


def _dials(cops, records, weight_of):
    """One calibrated DialTracker per table with a copula (row weights from ``weight_of``)."""
    return {t: DialTracker(cop, len(records[t]["pairs"]), weight_of(t), rho0=records[t].get("dial_rho0"))
            for t, cop in cops.items()}


class TableSelector:
    """TPC-H / TPC-DS / STATS."""

    unit_weight = True

    def __init__(self, model, ds, device="cuda"):
        self.models = model["tables"]
        self.sample = model.get("sample")                  # flocore.sample record, if the keys are sampled
        self.dataset = model.get("dataset")
        self.tp = ds.tp
        self.date_cols = ds.tp.DATE_COLS
        self.cops = {t: make_copula(e["fm"], e["cent"], len(e["pairs"]), device, weights=self._cluster_rows(t))
                     for t, e in self.models.items() if e.get("fm") is not None}
        self.dials = _dials(self.cops, self.models, self._cluster_rows)   # table -> DialTracker (t[pid], 1 = endpoint)
        self.n_views = 0                                   # pair copulas decoded so far (per-query decode)
        self._ccdf = {}

    def _cluster_rows(self, t):
        e = self.models[t]
        if e.get("cluster_n") is not None:                 # sampled rows: the original sizes
            return np.asarray(e["cluster_n"], dtype=np.float64)
        return np.bincount(np.asarray(e["row_cl"]), minlength=e["K"]).astype(np.float64)

    # ---- engine API ------------------------------------------------------------------
    def keys(self, t):
        """The join-key columns of t, from the checkpoint."""
        e = self.models[t]
        if "keys" not in e:
            raise RuntimeError(f"checkpoint has no join keys for {t!r}: run `flocore embed-keys` on it first")
        return e["keys"]

    def cluster_ids(self, t):
        e = self.models[t]
        return e["row_cl"] if e["per_cluster"] else np.zeros(e["n"], dtype=np.int64)

    def weights(self, t):
        return None

    def cluster_sel(self, t, preds):
        e = self.models[t]
        if e["per_cluster"]:
            sk = self._sel_K(t, e, preds)
            w = e.get("cluster_w")                         # sampled rows (flocore.sample): n_c / k_c per cluster
            return sk if w is None else sk * w
        return np.array([self._global_sel(e, preds)], dtype=np.float64)

    def join_correction(self, q):
        """Hash-sampled keys (flocore.sample): every table of a key universe carries 1/p in its
        cluster weights, while rows whose universe columns are equal in a result tuple were kept
        together (same hash), so they survived once, not once each. The query's join predicates
        make columns equal transitively (comments.postid = posts.id = votes.postid pairs comments
        and votes through a whole table), so for each equality class with j universe columns of
        one universe the query is scaled by p^(j-1)."""
        universes = (self.sample or {}).get("universes", {})
        if not universes:
            return 1.0
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x

        for (tA, cA, tB, cB) in q.edges:
            for a, b in zip(cA if isinstance(cA, tuple) else (cA,), cB if isinstance(cB, tuple) else (cB,)):
                parent[find((tA, a))] = find((tB, b))
        f = 1.0
        for name, u in universes.items():
            cols = u.get("cols")
            if cols is None:                            # record written before the columns were stored
                from .sample import UNIVERSES
                cols = {t: c for t, c in UNIVERSES.get(self.dataset, {}).get(name, {}).items() if t in u["tables"]}
            per_class = {}
            for t, c in cols.items():
                if t in q.aliases and (t, c) in parent:
                    k = find((t, c)); per_class[k] = per_class.get(k, 0) + 1
            for j in per_class.values():
                if j > 1:
                    f *= u["p"] ** (j - 1)
        return f

    # ---- drift dial ------------------------------------------------------------------
    def observe(self, t, pid, U, cl, X=None):
        """Fresh jittered-PIT rows U (n, 2) of pair pid of table t with their cluster ids ->
        re-positioned dial t for that pair (used by every later query on the table)."""
        return self.dials[t].observe(pid, U, cl, X)

    # ---- internals -------------------------------------------------------------------
    def _col_uK(self, t, e, c, conds):
        g = e["gmarg"][c]; lo, hi, ls, hs = bounds(conds, date_int=(c in self.date_cols))
        lg = 0.0 if lo is None else float(g.cdf(lo, left=not ls)[0])      # P(X < lo), or P(X <= lo) for a strict '>'
        hg = 1.0 if hi is None else float(g.cdf(hi, left=hs)[0])          # P(X <= hi), or P(X < hi) for a strict '<'
        if (t, c) not in self._ccdf:
            self._ccdf[(t, c)] = ClusterCDF(e["cmarg"][c], e["alpha"])
        return self._ccdf[(t, c)].bounds(lo, hi, lg, hg, lo_left=not ls, hi_left=hs)

    def _sel_K(self, t, e, preds):
        K = e["K"]
        cols = [c for c in e["attrs"] if c in preds]
        if len(cols) >= 2 and e["pairs"]:
            loK, hiK = {}, {}
            for c in cols:
                lo, hi = self._col_uK(t, e, c, preds[c])
                loK[c] = np.clip(lo, 1e-6, 1 - 1e-6); hiK[c] = np.clip(hi, 1e-6, 1 - 1e-6)
            act = set(cols); dial = self.dials[t].t
            views = {k: self.cops[t].view(p, dial[p]) for p, k in enumerate(e["pairs"]) if k[0] in act and k[1] in act}
            self.n_views += len(views)
            lb_ub = []
            for c in cols:
                lb_ub += [loK[c], hiK[c]]
            sel = colse_fm_prob(_pair_cdf_factory(cols, views, np.arange(K)), lb_ub, list(range(1, len(cols) + 1)))
            return np.clip(sel, 0.0, None)
        sel = np.ones(K, dtype=np.float64)
        for c in cols:
            lo, hi = self._col_uK(t, e, c, preds[c])
            sel = sel * np.clip(hi - lo, 0.0, None)
        return sel

    def _global_sel(self, e, preds):
        cols = [c for c in preds if c in e["attrs"]]
        if not cols:
            return 1.0
        cop = e["cop_cols"]; cop_p = [c for c in cols if c in cop]
        s = 1.0
        for c in cols:
            if c in cop and len(cop_p) >= 2:
                continue
            m = e["gmarg"][c]; lo, hi, ls, hs = bounds(preds[c], date_int=(c in self.date_cols))
            a = 0.0 if lo is None else float(m.cdf(lo, left=not ls)[0])
            b = 1.0 if hi is None else float(m.cdf(hi, left=hs)[0])
            s *= max(b - a, 0.0)
        if len(cop_p) >= 2:
            ci = {c: i for i, c in enumerate(cop)}
            lo_u = np.full(len(cop), 1e-6); hi_u = np.full(len(cop), 1 - 1e-6)
            for c in cop_p:
                m = e["gmarg"][c]; lo, hi, ls, hs = bounds(preds[c], date_int=(c in self.date_cols))
                lo_u[ci[c]] = 0.0 if lo is None else float(m.cdf(lo, left=not ls)[0])
                hi_u[ci[c]] = 1.0 if hi is None else float(m.cdf(hi, left=hs)[0])
            idx = [ci[c] for c in cop_p]
            s *= float(colse_rect_batch(e["sigma"][np.ix_(idx, idx)], lo_u[idx][None, :], hi_u[idx][None, :])[0])
        return float(np.clip(s, 0.0, 1.0))


def upgrade_legacy(model):
    """Checkpoints built before 2026-11-08 (kind ``"imdb"``) keyed their tables by the workload
    alias and left the key column and attribute lists to the data layer. Rename and fill them
    in place, so they load as ``"keydomain"`` models and give the estimates they always gave."""
    if model.get("kind") != "imdb":
        return model
    from .data.imdb import LEGACY_ALIAS
    model["tables"] = {LEGACY_ALIAS[a][0]: dict(e, key=LEGACY_ALIAS[a][1], attrs=list(LEGACY_ALIAS[a][2]),
                                               ordinal=[c for c in LEGACY_ALIAS[a][2] if c not in LEGACY_ALIAS[a][3]])
                       for a, e in model["tables"].items()}
    model["kind"] = "keydomain"
    return model


class KeyDomainSelector:
    """Single-key-domain schema: one row per distinct join key, weighted by its row count;
    clusters are the key-domain clusters shared by every table."""

    unit_weight = False

    def __init__(self, model, ds, device="cuda"):
        self.m = model
        self.clusters = model["clusters"]
        self.tables = model["tables"]
        self.cops = {a: make_copula(e["fm"], self.clusters.centroids, len(e["pairs"]), device, weights=self._cluster_rows(a))
                     for a, e in self.tables.items() if e.get("fm") is not None}
        self.dials = _dials(self.cops, self.tables, self._cluster_rows)
        self.n_views = 0
        self._reps = {}

    def _cluster_rows(self, a):
        e = self.tables[a]
        if e.get("cluster_mass") is not None:                       # sampled keys: the mass of the original rows
            return np.asarray(e["cluster_mass"], np.float64)
        return np.bincount(self.clusters.cluster_of(e["keys"]), weights=e["counts"], minlength=int(self.clusters.K)).astype(np.float64)

    def keys(self, a):
        return {self.tables[a]["key"]: self.tables[a]["keys"]}

    def cluster_ids(self, a):
        return self.clusters.cluster_of(self.tables[a]["keys"]).astype(np.int64)

    def weights(self, a):
        e = self.tables[a]
        w = e["counts"].astype(np.float64)
        if e.get("cluster_w") is not None:                          # sampled keys: mass / kept mass of the key's cluster
            w = w * np.asarray(e["cluster_w"], np.float64)[self.cluster_ids(a)]
        return w

    def cluster_factor(self, q, t):
        """Sampled keys (``flocore.sample_keydomain``): per-cluster factor on the root table's
        cluster selectivities, p_c^(j-1) for a j-table join. Every row of a join shares its key,
        hence its cluster, in every table, so the factor at one table scales the whole join."""
        s = self.m.get("sample"); j = len(q.aliases)
        if not s or s.get("p") is None or j < 2 or t != q.aliases[0]:
            return None
        return np.asarray(s["p"], np.float64) ** (j - 1)

    def observe(self, a, pid, U, cl, X=None):
        return self.dials[a].observe(pid, U, cl, X)

    def cluster_sel(self, a, preds):
        """Evaluated once per present cluster at one representative key."""
        if a not in self._reps:
            kv = self.tables[a]["keys"]
            present, first = np.unique(self.clusters.cluster_of(kv), return_index=True)
            self._reps[a] = (present, kv[first])
        present, rep = self._reps[a]
        sel = np.zeros(int(self.clusters.K), dtype=np.float64)
        sel[present] = np.ones(len(rep)) if not preds else self._sel(a, preds, rep)
        return sel

    def _intervals(self, a, c, lo, hi, cl):
        e = self.tables[a]
        if c in e["ordinal"]:
            return [e["marg"][c].cdf_bounds(cl, lo, hi)]
        if lo is None or hi is None:
            return [(np.zeros(len(cl)), np.ones(len(cl)))]
        return [e["marg"][c].cdf_bounds_cat(cl, v) for v in range(int(lo), int(hi) + 1)]

    def _sel(self, a, preds, keys):
        e = self.tables[a]
        pcols = [c for c in e["attrs"] if c in preds]
        cl = self.clusters.cluster_of(keys)
        per_col = [self._intervals(a, c, *preds[c], cl) for c in pcols]
        if len(pcols) == 1:
            total = np.zeros(len(keys))
            for (l, h) in per_col[0]:
                total += np.clip(h - l, 0.0, None)
            return np.clip(total, 0.0, 1.0)
        views = {}
        if e["pairs"]:                                     # a table without gated pairs has no copula (nor dial)
            act = set(pcols); dial = self.dials[a].t
            views = {k: self.cops[a].view(p, dial[p]) for p, k in enumerate(e["pairs"]) if k[0] in act and k[1] in act}
        self.n_views += len(views)
        pair_cdf = _pair_cdf_factory(pcols, views, cl)
        total = np.zeros(len(keys))
        for combo in itertools.product(*per_col):
            lb_ub = []
            for (l, h) in combo:
                lb_ub += [np.clip(l, 1e-6, 1 - 1e-6), np.clip(h, 1e-6, 1 - 1e-6)]
            total += colse_fm_prob(pair_cdf, lb_ub, list(range(1, len(pcols) + 1)))
        return np.clip(total, 0.0, 1.0)


def make_selector(model, ds, device="cuda"):
    upgrade_legacy(model)
    return KeyDomainSelector(model, ds, device) if model["kind"] == "keydomain" else TableSelector(model, ds, device)
