"""STATS-CEB data layer: the 8 CSV tables as numeric frames (NaN-bearing columns float64,
the rest int64). Two join hubs: users.id and posts.id."""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = {
    "users":       {"id": "users_id"},
    "posts":       {"id": "posts_id", "owneruserid": "users_id", "lasteditoruserid": "users_id"},
    "badges":      {"userid": "users_id"},
    "comments":    {"postid": "posts_id", "userid": "users_id"},
    "posthistory": {"postid": "posts_id", "userid": "users_id"},
    "postlinks":   {"postid": "posts_id", "relatedpostid": "posts_id"},
    "tags":        {"excerptpostid": "posts_id"},
    "votes":       {"postid": "posts_id", "userid": "users_id"},
}

# PK of each table (its own unique id column).  Only users.id and posts.id are
# referenced as PKs by FK-carrying children; the rest are non-FK own-PKs.
PRIMARY = {
    "users": "id", "posts": "id", "badges": "id", "comments": "id",
    "posthistory": "id", "postlinks": "id", "tags": "id", "votes": "id",
}

# No string categoricals or DATE objects: all columns are stored as plain integers
# (Unix timestamps are already int64).
CAT_COLS: frozenset = frozenset()
DATE_COLS: frozenset = frozenset()

# Exclude each table's own PK from attrs: not predicated on, not a join key to
# other tables (for users/posts, "id" is in KEYS so excluded via the keyset check
# in tpch_build; for child tables, exclude it explicitly here).
EXCLUDE_ATTRS: frozenset = frozenset({"id"})

# FK_FEATS: child -> [(fk_col, parent_table, parent_pk, [parent_feat_cols])].
# Used by tpch_build._child_edges / _heavy_mask / _richfeats (fan-out weighting).
# We omit feature columns (last element empty): STATS has no continuous parent
# attrs we need to pool into child clustering features.
FK_FEATS: dict = {
    "badges":      [("userid",          "users", "id", [])],
    "comments":    [("postid",          "posts", "id", []),
                    ("userid",          "users", "id", [])],
    "posthistory": [("postid",          "posts", "id", []),
                    ("userid",          "users", "id", [])],
    "postlinks":   [("postid",          "posts", "id", []),
                    ("relatedpostid",   "posts", "id", [])],
    "posts":       [("owneruserid",     "users", "id", []),
                    ("lasteditoruserid","users", "id", [])],
    "tags":        [("excerptpostid",   "posts", "id", [])],
    "votes":       [("postid",          "posts", "id", []),
                    ("userid",          "users", "id", [])],
    "users":       [],
}

class STATS:
    """Loaded STATS tables. ``tables[name]`` is a DataFrame (int64 / float64)."""

    KEYS = KEYS
    PRIMARY = PRIMARY
    CAT_COLS = CAT_COLS
    DATE_COLS = DATE_COLS
    EXCLUDE_ATTRS = EXCLUDE_ATTRS
    FK_FEATS = FK_FEATS

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.tables: dict[str, pd.DataFrame] = {}

    def load(self, names=None):
        for t in names or list(KEYS):
            df = pd.read_csv(f"{self.data_dir}/{t}.csv")
            for c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
                if df[c].isna().any():
                    df[c] = df[c].astype(np.float64)
                else:
                    try:
                        df[c] = df[c].astype(np.int64)
                    except (ValueError, OverflowError):
                        df[c] = df[c].astype(np.float64)
            self.tables[t] = df
        return self

    def encode_value(self, col: str, raw: str):
        return float(raw.strip())
