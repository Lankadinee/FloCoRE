"""TPC-H data layer: parquet tables, dates as ordinal days, string categoricals as integer
codes (the maps encode query literals), and the schema constants the builder reads."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DROP_COLS = {
    "lineitem": ["l_comment"],
    "orders": ["o_comment", "o_clerk"],
    "customer": ["c_comment", "c_name", "c_address", "c_phone"],
    "part": ["p_comment", "p_name"],
    "supplier": ["s_comment", "s_name", "s_address", "s_phone"],
    "partsupp": ["ps_comment"],
    "nation": ["n_comment"],
    "region": ["r_comment"],
}

# join keys present in each table (column -> the logical key it refers to)
KEYS = {
    "region": {"r_regionkey": "regionkey"},
    "nation": {"n_nationkey": "nationkey", "n_regionkey": "regionkey"},
    "customer": {"c_custkey": "custkey", "c_nationkey": "nationkey"},
    "supplier": {"s_suppkey": "suppkey", "s_nationkey": "nationkey"},
    "part": {"p_partkey": "partkey"},
    "partsupp": {"ps_partkey": "partkey", "ps_suppkey": "suppkey"},
    "orders": {"o_orderkey": "orderkey", "o_custkey": "custkey"},
    "lineitem": {"l_orderkey": "orderkey", "l_partkey": "partkey", "l_suppkey": "suppkey"},
}

# the PK column of each table (the key on which it is unique); None for lineitem
PRIMARY = {
    "region": "r_regionkey", "nation": "n_nationkey", "customer": "c_custkey",
    "supplier": "s_suppkey", "part": "p_partkey", "partsupp": ("ps_partkey", "ps_suppkey"),
    "orders": "o_orderkey", "lineitem": None,
}

DATE_COLS = {"l_shipdate", "l_commitdate", "l_receiptdate", "o_orderdate"}
# string categoricals (after drops) that get integer-coded
CAT_COLS = {
    "l_returnflag", "l_linestatus", "l_shipinstruct", "l_shipmode",
    "o_orderstatus", "o_orderpriority", "c_mktsegment",
    "p_mfgr", "p_brand", "p_type", "p_container", "n_name", "r_name",
}

ALIAS_PREFIX = {"l_": "lineitem", "o_": "orders", "c_": "customer", "p_": "part",
                "ps_": "partsupp", "s_": "supplier", "n_": "nation", "r_": "region"}

# Columns excluded from the modeled non-key attributes (l_linenumber is a within-order
# line counter, not a real attribute to fit a marginal/copula on).
EXCLUDE_ATTRS = frozenset({"l_linenumber"})

# child table -> [(fk_col, parent_table, parent_pk, [parent feature cols])]; inverted, it
# counts each parent key's cross-table fan-out (heavy keys, rich clustering).
FK_FEATS = {
    "lineitem": [("l_orderkey", "orders", "o_orderkey", ["o_orderdate", "o_totalprice"]),
                 ("l_partkey", "part", "p_partkey", ["p_retailprice", "p_size"]),
                 ("l_suppkey", "supplier", "s_suppkey", ["s_acctbal"])],
    "orders":   [("o_custkey", "customer", "c_custkey", ["c_acctbal", "c_nationkey"])],
    "customer": [("c_nationkey", "nation", "n_nationkey", ["n_regionkey"])],
    "supplier": [("s_nationkey", "nation", "n_nationkey", ["n_regionkey"])],
    "partsupp": [("ps_partkey", "part", "p_partkey", ["p_retailprice", "p_size"]),
                 ("ps_suppkey", "supplier", "s_suppkey", ["s_acctbal"])],
}

DATE0 = np.datetime64("1990-01-01")
_EPOCH_TO_DATE0 = int((DATE0 - np.datetime64("1970-01-01")) / np.timedelta64(1, "D"))   # date32 counts days from 1970


def col_table(col: str) -> str:
    for pre in ("ps_", "l_", "o_", "c_", "p_", "s_", "n_", "r_"):
        if col.startswith(pre):
            return ALIAS_PREFIX[pre]
    raise KeyError(col)


def encode_date(s: str) -> int:
    return int((np.datetime64(s) - DATE0) / np.timedelta64(1, "D"))


class TPCH:
    """Loaded, encoded TPC-H. ``tables[name]`` is a DataFrame; categorical maps in ``cat_map``."""

    KEYS = KEYS
    PRIMARY = PRIMARY
    CAT_COLS = CAT_COLS
    DATE_COLS = DATE_COLS
    EXCLUDE_ATTRS = EXCLUDE_ATTRS
    FK_FEATS = FK_FEATS

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.tables: dict[str, pd.DataFrame] = {}
        self.cat_map: dict[str, dict] = {}

    def load(self, names=None):
        """Every conversion happens inside Arrow, column by column, before anything reaches
        pandas: nothing per row is ever a Python object. The plain ``pd.read_parquet`` path
        gave each DECIMAL value a Python ``Decimal`` (~107 B), each string its own ``str``
        and each date a ``datetime.date``: at SF30 lineitem alone was ~109 GB and the build
        was OOM-killed on a 116 GB host (EXP-072 record: the Arrow loader, 5fe17e9). The
        frame is the same as before (same codes, same day numbers, same doubles)."""
        for t in names or list(KEYS):
            path = f"{self.data_dir}/{t}.parquet"
            # Read only the kept columns (the dropped ones are free text: at SF30 lineitem's
            # l_comment alone is 180M Python strings).
            keep = [c for c in pq.ParquetDataset(path).schema.names if c not in DROP_COLS.get(t, ())]
            tbl = pq.read_table(path, columns=keep)
            for i, c in enumerate(tbl.column_names):
                col, typ = tbl.column(c), tbl.schema.field(c).type
                if c in CAT_COLS:
                    # dictionary codes; the categories are re-sorted below so the codes and
                    # cat_map are the ones pd.Categorical(strings) gives
                    tbl = tbl.set_column(i, c, col.dictionary_encode())
                elif c in DATE_COLS:
                    # days since DATE0 as int64 (date32 / timestamp / ISO string all cast to date32)
                    days = col.cast(pa.date32()).cast(pa.int32()).cast(pa.int64())
                    tbl = tbl.set_column(i, c, pc.subtract(days, _EPOCH_TO_DATE0))
                elif pa.types.is_decimal(typ):                 # DuckDB dbgen writes DECIMAL(15, 2)
                    # unscaled integer / 10^scale in float64 = float(Decimal) bitwise (Arrow's direct
                    # decimal->double cast is off by one ulp on ~14 % of the values)
                    n = pc.multiply(col, pa.scalar(10 ** typ.scale, pa.decimal128(typ.scale + 1, 0)))
                    n = n.cast(pa.decimal128(n.type.precision, 0)).cast(pa.int64()).cast(pa.float64())
                    tbl = tbl.set_column(i, c, pc.divide(n, float(10 ** typ.scale)))
            df = tbl.to_pandas(self_destruct=True, split_blocks=True)
            del tbl
            for c in df.columns:
                if c in CAT_COLS:
                    cats = df[c].cat.reorder_categories(sorted(df[c].cat.categories, key=str))
                    self.cat_map[c] = {str(v): i for i, v in enumerate(cats.cat.categories)}
                    df[c] = cats.cat.codes.astype(np.int64)
            self.tables[t] = df
        return self

    def encode_value(self, col: str, raw: str):
        """Encode a query literal into the column's stored space (-1 = unseen category)."""
        raw = raw.strip()
        if col in DATE_COLS:
            return encode_date(raw.replace("DATE", "").replace("date", "").strip().strip("'"))
        if col in CAT_COLS:
            return self.cat_map.get(col, {}).get(raw.strip().strip("'"), -1)
        return float(raw)
