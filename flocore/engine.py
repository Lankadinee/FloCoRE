"""Join engine: exact composition of per-table selectivities over the join graph.

For a tree query the cardinality is computed by message passing on a spanning tree:
a table's row mass is ``s = sel_K[cluster] * weight * prod(child messages at the row's
keys)``; its message to the parent is the group-sum of s by its parent-join key. A
cyclic query (a dropped equality the tree does not imply) is closed exactly by variable
elimination: the shared key value of each label is carried through the messages, merged
where a table holding it is reached, and summed out once every holder is below.

Nothing derived from the data is kept across queries: group codes, positions and joins
are rebuilt per query on the device (CUDA, or CPU as the fallback). A tree message on a
plain integer key whose range is at most ``dense_span`` x the rows is direct-addressed
(``msg[key - lo]``: one scatter, one gather); any other key is sort-based
(``torch.unique`` + ``searchsorted``). Both add the same row masses into the same key
groups, so they give the same message. Only the raw join-key columns are resident.
With ``config.STREAM_ROWS`` > 0 (``bench --stream-rows``) a tree query walks each table in
row chunks of that size (``_tree_stream``): per-query memory is a few chunk-length arrays
instead of table-length ones, estimates agree to float64 round-off, each query re-sorts its
chunks (no resident sort plans). The cyclic closure is unchanged.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from . import config
from .data.joingraph import cycle_labels, spanning_tree


def _cols(c):
    return list(c) if isinstance(c, tuple) else [c]


class JoinEngine:
    dense_span = 4                      # direct-address a key range up to 4 x rows (None: never)

    def __init__(self, device=None, stream_rows=None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # STREAM_ROWS > 0: tree queries walk every table in row chunks of that size (``_tree_stream``);
        # per-query memory is then a few arrays of chunk length instead of table length.
        self.stream_rows = int(config.STREAM_ROWS if stream_rows is None else stream_rows)
        self.last = {}

    def estimate(self, q, sel) -> float:
        if not q.aliases:
            return 1.0
        tree = spanning_tree(q.aliases, q.edges)
        dropped = [e for e in q.edges if e not in tree]
        nonimplied, labels = cycle_labels(tree, dropped)
        adj = defaultdict(list)
        for (tA, cA, tB, cB) in tree:
            adj[tA].append((tB, cA, cB))
            adj[tB].append((tA, cB, cA))
        self.last = dict(n_nonimplied=len(nonimplied), labels=labels)
        with torch.no_grad():
            if labels:
                res = self._closure(q, sel, adj, labels)
            elif self.stream_rows > 0:
                res = self._tree_stream(q, sel, adj)
            else:
                res = self._tree(q, sel, adj)
        corr = getattr(sel, "join_correction", None)       # hash-sampled keys (flocore.sample)
        if corr is not None:
            res = res * corr(q)
        return float(max(res, 1.0))

    # ---- resident data -------------------------------------------------------------
    def _raw(self, sel, t, col):
        """(tensor, (min, max)) of a raw join-key column on the device: int64, or float64
        when the column is fractional / nullable (NaN = NULL)."""
        store = sel.__dict__.setdefault("_raw", {})
        ck = (t, col, str(self.dev))
        if ck not in store:
            a = np.asarray(sel.keys(t)[col])
            if a.dtype.kind == "O":
                a = pd.to_numeric(pd.Series(a), errors="raise").to_numpy()
            a = a.astype(np.int64 if a.dtype.kind in "iub" else np.float64, copy=False)
            if not a.flags.writeable:
                a = a.copy()
            fin = a[np.isfinite(a)] if a.dtype.kind == "f" else a
            rng = (float(fin.min()), float(fin.max())) if len(fin) else (0.0, 0.0)
            store[ck] = (torch.as_tensor(np.ascontiguousarray(a), device=self.dev), rng)
        return store[ck]

    def _cl(self, sel, t):
        store = sel.__dict__.setdefault("_cl", {})
        ck = (t, str(self.dev))
        if ck not in store:
            ids = np.asarray(sel.cluster_ids(t))
            if self.stream_rows > 0:                 # resident as int16/int32 (the checkpoint's uint8/uint16);
                ids = ids.astype(np.int16 if ids.size == 0 or ids.max() < 2 ** 15 else np.int32)   # widened per chunk
                store[ck] = torch.as_tensor(ids, device=self.dev)
            else:
                store[ck] = torch.as_tensor(ids, device=self.dev).long()
        return store[ck]

    def _w(self, sel, t):
        if sel.unit_weight:
            return None
        store = sel.__dict__.setdefault("_w", {})
        ck = (t, str(self.dev))
        if ck not in store:
            store[ck] = torch.as_tensor(np.ascontiguousarray(sel.weights(t)), dtype=torch.float64, device=self.dev)
        return store[ck]

    def _sk(self, q, sel, t):
        """Per-cluster selectivity of ``t`` under the query's predicates, times the selector's
        per-cluster join factor when it has one (sampled key-domain models)."""
        sk = np.ascontiguousarray(sel.cluster_sel(t, q.preds.get(t, {})), dtype=np.float64)
        f = getattr(sel, "cluster_factor", None)
        if f is not None:
            f = f(q, t)
            if f is not None:
                sk = sk * f
        return torch.as_tensor(sk, dtype=torch.float64, device=self.dev)

    def _mass(self, q, sel, t):
        sk = self._sk(q, sel, t)
        s = sk[self._cl(sel, t).long()]
        w = self._w(sel, t)
        return s if w is None else s * w

    # ---- tree queries ----------------------------------------------------------------
    def _key(self, sel, t, col, other=None):
        """(keys, valid|None). A 2-column composite key is packed as k0 * 2**32 + k1 (value-based, so
        the two sides of an edge agree without seeing each other); a wider composite key is coded
        jointly with the partner side of its edge (``other`` = (table, columns)), see ``_codes``."""
        if not isinstance(col, tuple):
            kv, _ = self._raw(sel, t, col)
            return (kv, ~torch.isnan(kv)) if kv.is_floating_point() else (kv, None)
        if len(col) > 2:
            return self._codes(sel, t, col, other)
        parts = [self._raw(sel, t, c) for c in col]
        for (_, (lo, hi)), c in zip(parts, col):
            if lo < 0 or hi >= 2 ** 31:
                raise ValueError(f"{t}.{c} range [{lo}, {hi}] not packable")
        valid = None
        for kv, _ in parts:
            if kv.is_floating_point():
                v = ~torch.isnan(kv)
                valid = v if valid is None else valid & v
        k0, k1 = (torch.nan_to_num(kv, nan=0.0).long() if kv.is_floating_point() else kv for kv, _ in parts)
        return k0 * (2 ** 32) + k1, valid

    @staticmethod
    def _pack(sides, dev):
        """Joint dense int64 codes of k columns across frames (equal iff all k columns are equal):
        per column the distinct values over all frames are numbered (torch.unique, sorted) and the
        numbers are combined mixed-radix, re-densified before an int64 overflow. Deterministic."""
        n = [len(s[0]) for s in sides]
        packed = [torch.zeros(m, dtype=torch.long, device=dev) for m in n]
        radix = 1
        for j in range(len(sides[0])):
            u, inv = torch.unique(torch.cat([s[j] for s in sides]), return_inverse=True)
            if radix * max(len(u), 1) >= 2 ** 62:       # re-densify before overflow
                u2, inv2 = torch.unique(torch.cat(packed), return_inverse=True)
                packed = list(torch.split(inv2, n)); radix = max(len(u2), 1)
            radix *= max(len(u), 1)
            packed = [p * max(len(u), 1) + c for p, c in zip(packed, torch.split(inv, n))]
        return packed

    def _codes(self, sel, t, col, other):
        """(codes, valid|None) of a composite key of more than two columns (width-w nested keys):
        both sides of the edge are coded together by ``_pack`` so a child row and a parent row get
        the same int64 iff every key column is equal, whatever the column ranges. NULL (NaN) rows
        are flagged in ``valid``. Built once per edge and kept with the selector, like the sorted
        key runs."""
        if other is None or len(other[1]) != len(col):
            raise ValueError(f"composite key {t}.{col} needs the partner side of its edge")
        store = sel.__dict__.setdefault("_codes", {})
        sides = sorted([(t, tuple(col)), (other[0], tuple(other[1]))])
        ck = (sides[0], sides[1], str(self.dev))
        if ck not in store:
            cols, valid = [], []
            for s, cs in sides:
                parts = [self._raw(sel, s, c)[0] for c in cs]
                v = None
                for kv in parts:
                    if kv.is_floating_point():
                        nn = ~torch.isnan(kv); v = nn if v is None else v & nn
                cols.append([torch.nan_to_num(kv, nan=0.0).long() if kv.is_floating_point() else kv for kv in parts])
                valid.append(v)
            codes = self._pack(cols, self.dev)
            store[ck] = {s: (c, v) for s, c, v in zip(sides, codes, valid)}
        return store[ck][(t, tuple(col))]

    # ---- deterministic segment sums (EXP-060) ---------------------------------------
    # scatter_add_ / index_add_ / bincount accumulate float64 with atomics on CUDA, so the
    # summation order (and the last bits of every estimate) changed from run to run. Here
    # the rows of a key run are written to distinct slots of a zero buffer padded to blocks
    # of B (a power of two near the mean run length, 2..32) and summed block-wise (fixed
    # shape, fixed order); the blocks of one run are then reduced the same way, until every
    # run is one value. Every op is a plain write or a fixed-shape reduction: deterministic,
    # and more accurate than a sequential sum.
    SEG_BMAX = 32

    @classmethod
    def _seg_plan(cls, lengths, order=None):
        """Plan that reduces runs of the given lengths (elements in run order) to one value
        per run. Level 0 writes every element to a slot of a buffer padded to blocks of B0 (a
        power of two near the mean run; B0 = 1 is a pure permutation) and sums blocks; with
        ``order`` (stable sort permutation of the rows) its slots are indexed by row. Each later
        level finishes the runs that are down to one block (written straight to the output)
        and block-sums the rest with B = SEG_BMAX, so padding stays proportional to the long
        runs and the depth is log_32(longest run)."""
        dev = lengths.device
        nseg = int(lengths.numel())
        if nseg == 0:
            return dict(nseg=0, levels=[])
        total, longest = int(lengths.sum()), int(lengths.max())
        B0 = 1 if longest == 1 else int(min(cls.SEG_BMAX, max(2, 2 ** int(np.ceil(np.log2(total / nseg))))))
        nblk = (lengths + B0 - 1) // B0
        start = torch.cumsum(lengths, 0) - lengths
        bstart = torch.cumsum(nblk, 0) - nblk
        slot = torch.arange(total, device=dev) + torch.repeat_interleave(bstart * B0 - start, lengths, output_size=total)
        if order is not None:
            slot = torch.empty_like(slot).index_copy_(0, order, slot)       # row -> slot
        levels = [("blocks", slot, int(nblk.sum()) * B0, B0)]
        L, runs, cur = nblk, torch.arange(nseg, device=dev), int(nblk.sum())
        while True:
            done = L == 1
            if bool(done.all()):
                levels.append(("finish", None if len(levels) == 1 else runs, None))   # identity when nothing was split
                break
            starts = torch.cumsum(L, 0) - L
            multi = ~done
            Lm, runs_m = L[multi], runs[multi]
            elems_m = torch.nonzero(torch.repeat_interleave(multi, L, output_size=cur)).squeeze(1)
            B = cls.SEG_BMAX
            nb = (Lm + B - 1) // B
            sm = torch.cumsum(Lm, 0) - Lm
            bs = torch.cumsum(nb, 0) - nb
            tm = int(Lm.sum())
            slot = torch.arange(tm, device=dev) + torch.repeat_interleave(bs * B - sm, Lm, output_size=tm)
            levels.append(("level", runs[done], starts[done], elems_m, slot, int(nb.sum()) * B, B))
            L, runs, cur = nb, runs_m, int(nb.sum())
        return dict(nseg=nseg, levels=levels)

    @staticmethod
    def _seg_apply(vals, plan):
        """One value per run, in run order, from the elements (rows at level 0)."""
        nseg, levels = plan["nseg"], plan["levels"]
        if nseg == 0:
            return vals[:0]
        _, slot, P, B = levels[0]
        vals = torch.zeros(P, dtype=vals.dtype, device=vals.device).index_copy_(0, slot, vals)
        if B > 1:
            vals = vals.view(-1, B).sum(1)
        out = None
        for lv in levels[1:]:
            if lv[0] == "finish":
                if lv[1] is None:
                    return vals                                           # every run was one block
                return out.index_copy_(0, lv[1], vals)
            _, done_runs, done_elems, elems_m, slot, P, B = lv
            if out is None:
                out = torch.empty(nseg, dtype=vals.dtype, device=vals.device)
            if done_runs.numel():
                out.index_copy_(0, done_runs, vals.index_select(0, done_elems))
            vals = torch.zeros(P, dtype=vals.dtype, device=vals.device).index_copy_(0, slot, vals.index_select(0, elems_m)).view(-1, B).sum(1)
        return out

    def _sorted(self, sel, t, col, other=None):
        """Per (table, key column), built once: the valid rows (None = all), the reduction
        plan whose level 0 is indexed by row, and the distinct keys u (sorted, kv's dtype).
        A composite key of more than two columns is coded per edge, so its runs are keyed by
        the partner side too."""
        store = sel.__dict__.setdefault("_sorted", {})
        ck = (t, col, str(self.dev)) + ((other,) if isinstance(col, tuple) and len(col) > 2 else ())
        if ck not in store:
            kv, valid = self._key(sel, t, col, other)
            idx = None if valid is None else torch.nonzero(valid).squeeze(1)
            kvv = kv if idx is None else kv.index_select(0, idx)
            ks, order = torch.sort(kvv, stable=True)
            u, lengths = torch.unique_consecutive(ks, return_counts=True)
            store[ck] = (idx, self._seg_plan(lengths, order), u)
        return store[ck]

    def _dense_lo(self, sel, t, col, parent, pcol):
        """Lowest key when the message t -> parent can be direct-addressed: both join
        columns single int64 (no NULLs), range exact in float and within dense_span."""
        if self.dense_span is None or isinstance(col, tuple) or isinstance(pcol, tuple):
            return None
        kv, (lo, hi) = self._raw(sel, t, col)
        if kv.is_floating_point() or kv.numel() == 0 or self._raw(sel, parent, pcol)[0].is_floating_point():
            return None
        if max(abs(lo), abs(hi)) >= 2 ** 53 or hi - lo + 1 > self.dense_span * kv.numel() + 1024:
            return None
        return int(lo)

    def _tree(self, q, sel, adj):
        visited = set()

        def dfs(t, parent, up):                            # up: (t's join column, parent's)
            visited.add(t)
            s = self._mass(q, sel, t)
            for (nb, my_col, nb_col) in adj[t]:
                if nb == parent or nb in visited:
                    continue
                lo, u_child, m_child = dfs(nb, t, (nb_col, my_col))
                if lo is not None:                         # dense message: m_child[key - lo]
                    kv, _ = self._key(sel, t, my_col, (nb, nb_col))
                    pos = kv - lo
                    absent = (pos < 0) | (pos >= m_child.numel())
                    pos.clamp_(0, m_child.numel() - 1)
                    s = s * m_child.index_select(0, pos).masked_fill(absent, 0.0)
                    continue
                if m_child.numel() == 0:                   # child has no keys: empty join
                    s = torch.zeros_like(s); continue
                kv, valid = self._key(sel, t, my_col, (nb, nb_col))
                u = u_child
                if u.dtype != kv.dtype:                    # int vs nullable-float column
                    u, kv = u.double(), kv.double()
                pos = torch.searchsorted(u, kv).clamp_(max=u.numel() - 1)
                absent = u.index_select(0, pos) != kv     # (NaN != anything)
                if valid is not None:
                    absent |= ~valid
                s = s * m_child.index_select(0, pos).masked_fill(absent, 0.0)
            if parent is None:
                return float(s.sum().item())
            col, pcol = up
            lo = self._dense_lo(sel, t, col, parent, pcol)
            idx, plan, u = self._sorted(sel, t, col, (parent, pcol))
            sums = self._seg_apply(s if idx is None else s.index_select(0, idx), plan)   # one per distinct key
            if lo is not None:
                _, (_, hi) = self._raw(sel, t, col)
                msg = torch.zeros(int(hi) - lo + 1, dtype=torch.float64, device=self.dev)
                msg[u - lo] = sums                                  # distinct positions: plain writes
                return lo, None, msg
            return None, u, sums

        return dfs(q.aliases[0], None, None)

    # ---- streaming tree pass (STREAM_ROWS > 0) ------------------------------------------
    def _key_slice(self, sel, t, col, other, a, b):
        """``_key`` restricted to rows [a, b): a plain column is a view of the resident tensor, a
        2-column composite key is packed from the two slices, a wider one is a slice of the
        per-edge codes (built once, see ``_codes``)."""
        if not isinstance(col, tuple):
            kv, _ = self._raw(sel, t, col)
            kv = kv[a:b]
            return (kv, ~torch.isnan(kv)) if kv.is_floating_point() else (kv, None)
        if len(col) > 2:
            codes, valid = self._codes(sel, t, col, other)
            return codes[a:b], (None if valid is None else valid[a:b])
        parts = [self._raw(sel, t, c)[0][a:b] for c in col]
        for (lo, hi), c in ((self._raw(sel, t, c)[1], c) for c in col):
            if lo < 0 or hi >= 2 ** 31:
                raise ValueError(f"{t}.{c} range [{lo}, {hi}] not packable")
        valid = None
        for kv in parts:
            if kv.is_floating_point():
                v = ~torch.isnan(kv)
                valid = v if valid is None else valid & v
        k0, k1 = (torch.nan_to_num(kv, nan=0.0).long() if kv.is_floating_point() else kv for kv in parts)
        return k0 * (2 ** 32) + k1, valid

    def _group_sums(self, kv, s):
        """(distinct keys sorted, one sum per distinct key) of the rows (kv, s): stable sort, runs,
        and the deterministic segment reduction of ``_seg_plan`` (same arithmetic as the resident
        plan of ``_sorted``, built here for one chunk and dropped)."""
        if kv.numel() == 0:
            return kv, s
        ks, order = torch.sort(kv, stable=True)
        u, lengths = torch.unique_consecutive(ks, return_counts=True)
        return u, self._seg_apply(s, self._seg_plan(lengths, order))

    def _tree_stream(self, q, sel, adj):
        """``_tree`` with every table walked in row chunks of ``stream_rows``. The child messages
        are gathered and the row masses summed per chunk; a dense message (int keys within
        dense_span) accumulates into the key-range buffer chunk by chunk (distinct slots per
        chunk, fixed chunk order), a sparse one merges the per-chunk (distinct key, sum) pairs
        with one more group sum. A table of at most ``stream_rows`` rows is one chunk and uses
        the resident sorted plan of ``_tree`` (same arithmetic, same cost); only larger tables
        are chunked and re-sorted per query, so the per-query device memory is bounded by a
        few chunk-length arrays. Estimates agree with ``_tree`` to float64 round-off (the
        summation order of a chunked table differs)."""
        C = self.stream_rows
        visited = set()

        def dfs(t, parent, up):
            visited.add(t)
            kids = []
            for (nb, my_col, nb_col) in adj[t]:
                if nb == parent or nb in visited:
                    continue
                kids.append((nb, my_col, nb_col, dfs(nb, t, (nb_col, my_col))))
            sk = self._sk(q, sel, t)
            cl, w = self._cl(sel, t), self._w(sel, t)
            n = int(cl.numel())
            if parent is None:
                acc = torch.zeros((), dtype=torch.float64, device=self.dev)
            else:
                col, pcol = up
                lo_up = self._dense_lo(sel, t, col, parent, pcol)
                if lo_up is not None:
                    _, (_, hi) = self._raw(sel, t, col)
                    msg = torch.zeros(int(hi) - lo_up + 1, dtype=torch.float64, device=self.dev)
                else:
                    part_u, part_s = [], []
            for a in range(0, n, C):
                b = min(n, a + C)
                s = sk[cl[a:b].long()]
                if w is not None:
                    s = s * w[a:b]
                for (nb, my_col, nb_col, (lo, u_child, m_child)) in kids:
                    kv, valid = self._key_slice(sel, t, my_col, (nb, nb_col), a, b)
                    if lo is not None:                     # dense child message: m_child[key - lo]
                        pos = kv - lo
                        absent = (pos < 0) | (pos >= m_child.numel())
                        pos.clamp_(0, m_child.numel() - 1)
                        s = s * m_child.index_select(0, pos).masked_fill(absent, 0.0)
                        continue
                    if m_child.numel() == 0:
                        s = torch.zeros_like(s); continue
                    u = u_child
                    if u.dtype != kv.dtype:
                        u, kv = u.double(), kv.double()
                    pos = torch.searchsorted(u, kv).clamp_(max=u.numel() - 1)
                    absent = u.index_select(0, pos) != kv
                    if valid is not None:
                        absent |= ~valid
                    s = s * m_child.index_select(0, pos).masked_fill(absent, 0.0)
                if parent is None:
                    acc += s.sum(); continue
                if b - a == n:                             # whole table in one chunk: the resident plan of _tree
                    idx, plan, u_c = self._sorted(sel, t, col, (parent, pcol))
                    s_c = self._seg_apply(s if idx is None else s.index_select(0, idx), plan)
                else:
                    kv, valid = self._key_slice(sel, t, col, (parent, pcol), a, b)
                    if valid is not None:
                        keep = torch.nonzero(valid).squeeze(1)
                        kv, s = kv.index_select(0, keep), s.index_select(0, keep)
                    u_c, s_c = self._group_sums(kv, s)
                if lo_up is not None:
                    msg.index_add_(0, u_c - lo_up, s_c)    # distinct slots within a chunk: one add each
                else:
                    part_u.append(u_c); part_s.append(s_c)
            if parent is None:
                return float(acc.item())
            if lo_up is not None:
                return lo_up, None, msg
            if not part_u:
                kv0, _ = self._key_slice(sel, t, col, (parent, pcol), 0, 0)
                return None, kv0, torch.zeros(0, dtype=torch.float64, device=self.dev)
            u, sums = self._group_sums(torch.cat(part_u), torch.cat(part_s))
            return None, u, sums

        return dfs(q.aliases[0], None, None)

    # ---- cyclic queries ---------------------------------------------------------------
    def _closure(self, q, sel, adj, labels):
        dev = self.dev; root = q.aliases[0]
        children, sub = {}, {}

        def build(t, parent):
            children[t] = [(nb, mc, nc) for (nb, mc, nc) in adj[t] if nb != parent]
            for (nb, _, _) in children[t]:
                build(nb, t)
        build(root, None)

        def subtree(t):
            acc = {t}
            for (nb, _, _) in children[t]:
                acc |= subtree(nb)
            sub[t] = acc
            return acc
        subtree(root)
        owners = [set(lab) for lab in labels]
        lab = [f"__lab{i}" for i in range(len(labels))]

        def active(i, t):
            return bool(owners[i] & sub[t]) and not owners[i] <= sub[t]

        def key(t, c):
            return self._raw(sel, t, c)[0].double()

        def pack(sides):
            return self._pack(sides, dev)

        def merge(df, m, on):
            """Inner join of a row frame with a unique-keyed message on ``on`` (a relay
            row meets every carried label value of its key)."""
            ca, cm = pack([[df[c] for c in on], [m[c] for c in on]])
            order = torch.argsort(cm, stable=True); cms = cm[order]
            lo = torch.searchsorted(cms, ca, right=False)
            cnt = torch.searchsorted(cms, ca, right=True) - lo
            rows = torch.repeat_interleave(torch.arange(len(ca), device=dev), cnt)
            first = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
            midx = order[torch.repeat_interleave(lo, cnt) + torch.arange(len(rows), device=dev) - first]
            out = {c: v[rows] for c, v in df.items() if c != "mass"}
            for c, v in m.items():
                if c not in out and c != "mass":
                    out[c] = v[midx]
            out["mass"] = df["mass"][rows] * m["mass"][midx]
            return out

        def keep(df, k):
            return {c: v[k] for c, v in df.items()}

        def notnan(df, cols):
            k = None
            for c in cols:
                x = ~torch.isnan(df[c]); k = x if k is None else k & x
            return df if k is None else keep(df, k)

        def dfs(t, parent_col):
            mass = self._mass(q, sel, t)
            df = {"mass": mass}
            need = set(_cols(parent_col)) if parent_col is not None else set()
            for (_, mc, _) in children[t]:
                need |= set(_cols(mc))
            for k in need:
                df[k] = key(t, k)
            ok = mass > 0
            for i, lb in enumerate(labels):
                cols = lb.get(t)
                if not cols:
                    continue
                v = key(t, cols[0]); df[lab[i]] = v
                ok &= ~torch.isnan(v)
                for extra in cols[1:]:
                    ok &= key(t, extra) == v
            df = keep(df, ok)
            for (nb, mc, nc) in children[t]:
                m = dfs(nb, nc)
                m = {dict(zip(_cols(nc), _cols(mc))).get(c, c): v for c, v in m.items()}
                on = _cols(mc) + [l for l in lab if l in m and l in df]
                df = merge(notnan(df, _cols(mc)), m, on)
            if parent_col is None:
                return float(df["mass"].sum().item())
            by = _cols(parent_col) + [lab[i] for i in range(len(labels)) if lab[i] in df and active(i, t)]
            df = notnan(df, _cols(parent_col))
            (code,) = pack([[df[c] for c in by]])
            code_s, order = torch.sort(code, stable=True)          # deterministic grouping (EXP-060)
            _, lengths = torch.unique_consecutive(code_s, return_counts=True)
            first = order[torch.cumsum(lengths, 0) - lengths]      # one representative row per group
            out = {c: df[c].index_select(0, first) for c in by}
            out["mass"] = self._seg_apply(df["mass"].index_select(0, order), self._seg_plan(lengths))
            return out

        return dfs(root, None)
