"""IMDB / JOB-light data layer. Six tables joined on one key domain (``title.id`` =
``*.movie_id``); the processed parquet files hold each table's join key and its predicated
attributes only, so the attribute list of a table is its non-key columns.

Nothing here selects the clustering: the join graph below has one key domain with ``title``
as its hub, and ``joingraph.clustering_kind`` detects that and routes the build to the
shared key-domain clusters. ``ORDINAL`` is the one type fact (ranges vs categorical ids),
the counterpart of the other layers' ``CAT_COLS``."""
from __future__ import annotations

import os

import pandas as pd

KEY_DOMAIN = "title_id"
TABLES = ("cast_info", "movie_companies", "movie_info", "movie_info_idx", "movie_keyword", "title")
KEYS = {t: {("id" if t == "title" else "movie_id"): KEY_DOMAIN} for t in TABLES}
PRIMARY = {t: ("id" if t == "title" else None) for t in TABLES}
FK_FEATS = {t: [("movie_id", "title", "id", [])] for t in TABLES if t != "title"}
ORDINAL = frozenset({"production_year"})      # range attribute; every other attribute is a categorical id
DATE_COLS: frozenset = frozenset()
EXCLUDE_ATTRS: frozenset = frozenset()

# Checkpoints built before 2026-11-08 (kind "imdb") keyed their tables by the workload alias
# and left the key column and attribute lists to this module:
# alias -> (table, key column, attributes, categorical attributes). Read by selector.upgrade_legacy.
LEGACY_ALIAS = {
    "imdb_t":   ("title",           "id",       ["production_year", "kind_id"],    ["kind_id"]),
    "imdb_mc":  ("movie_companies", "movie_id", ["company_type_id", "company_id"], ["company_type_id", "company_id"]),
    "imdb_mii": ("movie_info_idx",  "movie_id", ["info_type_id"],                  ["info_type_id"]),
    "imdb_mi":  ("movie_info",      "movie_id", ["info_type_id"],                  ["info_type_id"]),
    "imdb_mk":  ("movie_keyword",   "movie_id", ["keyword_id"],                    ["keyword_id"]),
    "imdb_ci":  ("cast_info",       "movie_id", ["role_id"],                       ["role_id"]),
}


class IMDB:
    """Loaded IMDB tables. ``tables[name]`` is a DataFrame (join key + attributes)."""

    KEYS = KEYS
    PRIMARY = PRIMARY
    FK_FEATS = FK_FEATS
    ORDINAL = ORDINAL
    DATE_COLS = DATE_COLS
    EXCLUDE_ATTRS = EXCLUDE_ATTRS

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.tables: dict[str, pd.DataFrame] = {}
        # categoricals = every non-key, non-ordinal column; from the parquet schemas (no data read)
        self.CAT_COLS: set = set()
        for t in TABLES:
            p = f"{data_dir}/{t}.parquet"
            if os.path.exists(p):
                import pyarrow.parquet as pq
                self.CAT_COLS |= {c for c in pq.read_schema(p).names if c not in KEYS[t] and c not in ORDINAL}

    def load(self, names=None):
        for t in names or TABLES:
            self.tables[t] = pd.read_parquet(f"{self.data_dir}/{t}.parquet")
        return self
