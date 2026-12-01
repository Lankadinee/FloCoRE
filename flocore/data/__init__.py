"""Datasets: data layer + workload parser + the benchmark workloads of each one."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from .. import config
from .joingraph import clustering_kind
from .workload import Query, parse_imdb, parse_stats, parse_synth, parse_tpcds, parse_tpch

_HERE = os.path.dirname(os.path.abspath(__file__))
_WL = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "workloads")


@dataclass
class Dataset:
    name: str            # tpch_skew | tpch_unif | tpcds | stats | imdb | synth | nestkeys
    data_dir: str
    tp: object           # data layer (tables / schema constants), IMDB: reader
    kind: str            # detected from the join graph (joingraph.clustering_kind): "table" | "keydomain"
    workloads: dict = field(default_factory=dict)          # benchmark name -> path
    cyclic_workload: str | None = None

    def parse(self, path: str) -> list[Query]:
        out = []
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            if self.name.startswith("tpch"):
                q = parse_tpch(line, self.tp)
            elif self.name == "tpcds":
                q = parse_tpcds(line, self.tp)
            elif self.name == "stats":
                q = parse_stats(line)
            elif self.name in ("synth", "nestkeys"):
                q = parse_synth(line, self.tp)
            else:
                q = parse_imdb(line, self.tp)
            if q is not None:
                out.append(q)
        return out


def load_dataset(name: str, data_dir: str | None = None, cat_map: dict | None = None) -> Dataset:
    """The dataset's data layer, workloads and schema. ``cat_map`` given (from a
    self-contained checkpoint): the data tables are NOT read; the layer carries only the
    schema and the categorical literal maps, which is all query parsing and inference need."""
    d = data_dir or config.DATA[name]

    def layer(tp):
        if cat_map is None:
            return tp.load()
        if hasattr(tp, "cat_map"):
            tp.cat_map = dict(cat_map)
        return tp
    if name in ("tpch_skew", "tpch_unif"):
        from .tpch import TPCH
        wl = ({"template": "tpch_template_workload.sql", "corrpair": "corrpair_workload.sql"}
              if name == "tpch_skew" else {"tree_only": "join_workload_tree_only.sql"})
        return Dataset(name, d, layer(TPCH(d)), clustering_kind(TPCH),
                       {k: f"{d}/queries/{v}" for k, v in wl.items()}, f"{d}/queries/join_workload.sql")
    if name == "tpcds":
        from .tpcds import TPCDS
        return Dataset(name, d, layer(TPCDS(d)), clustering_kind(TPCDS),
                       {"evaluated": f"{d}/queries/join_workload_evaluated.sql"}, f"{d}/queries/join_workload.sql")
    if name == "stats":
        from .stats import STATS
        root = os.path.dirname(d); wl = {}
        if os.path.exists(os.path.join(root, "workload.sql")):          # ALECE dynamic layout: <wl>/after_train + <wl>/workload.sql
            wl[os.path.basename(root)] = os.path.join(root, "workload.sql")   # ins_heavy (default dir), upd_heavy, dist_shift
        static = os.path.join(root, "workload", "static", "workload.sql")  # ALECE static layout: STATS/data + STATS/workload/static (EXP-061)
        if os.path.exists(static):
            wl["static"] = static
        return Dataset(name, d, layer(STATS(d)), clustering_kind(STATS), wl,
                       os.path.join(_WL, "cycles_stats_workload.sql"))   # cyclic truths are ins_heavy's: not valid on the static data
    if name == "imdb":
        from .imdb import IMDB
        return Dataset(name, d, layer(IMDB(d)), clustering_kind(IMDB), {"job_light": f"{d}/workloads.sql"}, None)
    if name == "synth":                                                  # scalability sweeps: --data-dir <cell> (manifest.json)
        from .synth import Synth
        tp = Synth(d)
        return Dataset(name, d, layer(tp), clustering_kind(tp), {}, None)
    if name == "nestkeys":                                               # nested composite keys: --data-dir <cell> (manifest.json)
        from .nestkeys import NestKeys
        tp = NestKeys(d)
        return Dataset(name, d, layer(tp), clustering_kind(tp), {}, None)
    raise ValueError(f"unknown dataset {name!r}")
