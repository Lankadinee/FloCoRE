"""TPC-DS data layer. Every ``*_sk`` is a surrogate join key; numeric columns become
float64 (NULL -> NaN, so a NULL foreign key never joins), categoricals int64 codes
(NULL -> -1), datetimes ordinal float days. No composite keys. ``FK_FEATS`` (the FK edge
map behind the heavy-key carve-out and the rich / auto clustering features) is derived from
``KEYS``: every non-primary ``*_sk`` column references the dimension its suffix names."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Columns dropped at load: business-id strings, names / addresses / free text,
# all-null columns, and constants that the workload never filters. Derived from the
# data; mirrors TPC-H's hand-curated DROP_COLS but generated from real cardinalities.
DROP_COLS = {
    "call_center": ["cc_call_center_id", "cc_city", "cc_closed_date_sk", "cc_county",
                    "cc_gmt_offset", "cc_state", "cc_zip"],
    "catalog_page": ["cp_catalog_page_id", "cp_department", "cp_description"],
    "customer": ["c_customer_id", "c_email_address", "c_first_name", "c_last_name",
                 "c_login"],
    "customer_address": ["ca_address_id", "ca_city", "ca_county", "ca_street_name",
                         "ca_street_number", "ca_suite_number", "ca_zip"],
    "date_dim": ["d_current_day", "d_current_week", "d_date_id", "d_quarter_name"],
    "item": ["i_container", "i_formulation", "i_item_desc", "i_item_id", "i_manufact",
             "i_product_name"],
    "promotion": ["p_channel_catalog", "p_channel_demo", "p_channel_details",
                  "p_channel_email", "p_channel_event", "p_channel_press",
                  "p_channel_radio", "p_channel_tv", "p_discount_active", "p_promo_id",
                  "p_purpose", "p_response_target"],
    "reason": ["r_reason_id"],
    "ship_mode": ["sm_ship_mode_id"],
    "store": ["s_company_id", "s_company_name", "s_county", "s_division_id",
              "s_division_name", "s_geography_class", "s_gmt_offset", "s_store_id"],
    "time_dim": ["t_time_id"],
    "warehouse": ["w_city", "w_county", "w_gmt_offset", "w_state", "w_warehouse_id",
                  "w_zip"],
    "web_page": ["wp_url", "wp_web_page_id"],
    "web_site": ["web_class", "web_county", "web_gmt_offset", "web_site_id",
                 "web_state"],
}

# Surrogate join keys per table (column -> logical key column it refers to). Every
# ``*_sk`` that survives the drop list. A row's conditioning context is the joint
# state of all of these; which one is the live join is set per query by the edges.
KEYS = {
    "call_center": {"cc_call_center_sk": "cc_call_center_sk",
                    "cc_open_date_sk": "cc_open_date_sk"},
    "catalog_page": {"cp_catalog_page_sk": "cp_catalog_page_sk",
                     "cp_start_date_sk": "cp_start_date_sk",
                     "cp_end_date_sk": "cp_end_date_sk"},
    "catalog_returns": {"cr_returned_date_sk": "cr_returned_date_sk",
                        "cr_returned_time_sk": "cr_returned_time_sk",
                        "cr_item_sk": "cr_item_sk",
                        "cr_refunded_customer_sk": "cr_refunded_customer_sk",
                        "cr_refunded_cdemo_sk": "cr_refunded_cdemo_sk",
                        "cr_refunded_hdemo_sk": "cr_refunded_hdemo_sk",
                        "cr_refunded_addr_sk": "cr_refunded_addr_sk",
                        "cr_returning_customer_sk": "cr_returning_customer_sk",
                        "cr_returning_cdemo_sk": "cr_returning_cdemo_sk",
                        "cr_returning_hdemo_sk": "cr_returning_hdemo_sk",
                        "cr_returning_addr_sk": "cr_returning_addr_sk",
                        "cr_call_center_sk": "cr_call_center_sk",
                        "cr_catalog_page_sk": "cr_catalog_page_sk",
                        "cr_ship_mode_sk": "cr_ship_mode_sk",
                        "cr_warehouse_sk": "cr_warehouse_sk",
                        "cr_reason_sk": "cr_reason_sk"},
    "catalog_sales": {"cs_sold_date_sk": "cs_sold_date_sk",
                      "cs_sold_time_sk": "cs_sold_time_sk",
                      "cs_ship_date_sk": "cs_ship_date_sk",
                      "cs_bill_customer_sk": "cs_bill_customer_sk",
                      "cs_bill_cdemo_sk": "cs_bill_cdemo_sk",
                      "cs_bill_hdemo_sk": "cs_bill_hdemo_sk",
                      "cs_bill_addr_sk": "cs_bill_addr_sk",
                      "cs_ship_customer_sk": "cs_ship_customer_sk",
                      "cs_ship_cdemo_sk": "cs_ship_cdemo_sk",
                      "cs_ship_hdemo_sk": "cs_ship_hdemo_sk",
                      "cs_ship_addr_sk": "cs_ship_addr_sk",
                      "cs_call_center_sk": "cs_call_center_sk",
                      "cs_catalog_page_sk": "cs_catalog_page_sk",
                      "cs_ship_mode_sk": "cs_ship_mode_sk",
                      "cs_warehouse_sk": "cs_warehouse_sk",
                      "cs_item_sk": "cs_item_sk",
                      "cs_promo_sk": "cs_promo_sk"},
    "customer": {"c_customer_sk": "c_customer_sk",
                 "c_current_cdemo_sk": "c_current_cdemo_sk",
                 "c_current_hdemo_sk": "c_current_hdemo_sk",
                 "c_current_addr_sk": "c_current_addr_sk",
                 "c_first_shipto_date_sk": "c_first_shipto_date_sk",
                 "c_first_sales_date_sk": "c_first_sales_date_sk",
                 "c_last_review_date_sk": "c_last_review_date_sk"},
    "customer_address": {"ca_address_sk": "ca_address_sk"},
    "customer_demographics": {"cd_demo_sk": "cd_demo_sk"},
    "date_dim": {"d_date_sk": "d_date_sk"},
    "household_demographics": {"hd_demo_sk": "hd_demo_sk",
                               "hd_income_band_sk": "hd_income_band_sk"},
    "income_band": {"ib_income_band_sk": "ib_income_band_sk"},
    "inventory": {"inv_date_sk": "inv_date_sk", "inv_item_sk": "inv_item_sk",
                  "inv_warehouse_sk": "inv_warehouse_sk"},
    "item": {"i_item_sk": "i_item_sk"},
    "promotion": {"p_promo_sk": "p_promo_sk", "p_start_date_sk": "p_start_date_sk",
                  "p_end_date_sk": "p_end_date_sk", "p_item_sk": "p_item_sk"},
    "reason": {"r_reason_sk": "r_reason_sk"},
    "ship_mode": {"sm_ship_mode_sk": "sm_ship_mode_sk"},
    "store": {"s_store_sk": "s_store_sk", "s_closed_date_sk": "s_closed_date_sk"},
    "store_returns": {"sr_returned_date_sk": "sr_returned_date_sk",
                      "sr_return_time_sk": "sr_return_time_sk",
                      "sr_item_sk": "sr_item_sk", "sr_customer_sk": "sr_customer_sk",
                      "sr_cdemo_sk": "sr_cdemo_sk", "sr_hdemo_sk": "sr_hdemo_sk",
                      "sr_addr_sk": "sr_addr_sk", "sr_store_sk": "sr_store_sk",
                      "sr_reason_sk": "sr_reason_sk"},
    "store_sales": {"ss_sold_date_sk": "ss_sold_date_sk",
                    "ss_sold_time_sk": "ss_sold_time_sk", "ss_item_sk": "ss_item_sk",
                    "ss_customer_sk": "ss_customer_sk", "ss_cdemo_sk": "ss_cdemo_sk",
                    "ss_hdemo_sk": "ss_hdemo_sk", "ss_addr_sk": "ss_addr_sk",
                    "ss_store_sk": "ss_store_sk", "ss_promo_sk": "ss_promo_sk"},
    "time_dim": {"t_time_sk": "t_time_sk"},
    "warehouse": {"w_warehouse_sk": "w_warehouse_sk"},
    "web_page": {"wp_web_page_sk": "wp_web_page_sk",
                 "wp_creation_date_sk": "wp_creation_date_sk",
                 "wp_access_date_sk": "wp_access_date_sk",
                 "wp_customer_sk": "wp_customer_sk"},
    "web_returns": {"wr_returned_date_sk": "wr_returned_date_sk",
                    "wr_returned_time_sk": "wr_returned_time_sk",
                    "wr_item_sk": "wr_item_sk",
                    "wr_refunded_customer_sk": "wr_refunded_customer_sk",
                    "wr_refunded_cdemo_sk": "wr_refunded_cdemo_sk",
                    "wr_refunded_hdemo_sk": "wr_refunded_hdemo_sk",
                    "wr_refunded_addr_sk": "wr_refunded_addr_sk",
                    "wr_returning_customer_sk": "wr_returning_customer_sk",
                    "wr_returning_cdemo_sk": "wr_returning_cdemo_sk",
                    "wr_returning_hdemo_sk": "wr_returning_hdemo_sk",
                    "wr_returning_addr_sk": "wr_returning_addr_sk",
                    "wr_web_page_sk": "wr_web_page_sk",
                    "wr_reason_sk": "wr_reason_sk"},
    "web_sales": {"ws_sold_date_sk": "ws_sold_date_sk",
                  "ws_sold_time_sk": "ws_sold_time_sk",
                  "ws_ship_date_sk": "ws_ship_date_sk", "ws_item_sk": "ws_item_sk",
                  "ws_bill_customer_sk": "ws_bill_customer_sk",
                  "ws_bill_cdemo_sk": "ws_bill_cdemo_sk",
                  "ws_bill_hdemo_sk": "ws_bill_hdemo_sk",
                  "ws_bill_addr_sk": "ws_bill_addr_sk",
                  "ws_ship_customer_sk": "ws_ship_customer_sk",
                  "ws_ship_cdemo_sk": "ws_ship_cdemo_sk",
                  "ws_ship_hdemo_sk": "ws_ship_hdemo_sk",
                  "ws_ship_addr_sk": "ws_ship_addr_sk",
                  "ws_web_page_sk": "ws_web_page_sk",
                  "ws_web_site_sk": "ws_web_site_sk",
                  "ws_ship_mode_sk": "ws_ship_mode_sk",
                  "ws_warehouse_sk": "ws_warehouse_sk", "ws_promo_sk": "ws_promo_sk"},
    "web_site": {"web_site_sk": "web_site_sk", "web_open_date_sk": "web_open_date_sk",
                 "web_close_date_sk": "web_close_date_sk"},
}

# Each table's unique key (the *_sk it is unique on); None for fact tables that are
# not unique on any single surrogate key (sales / returns / inventory).
PRIMARY = {
    "call_center": "cc_call_center_sk", "catalog_page": "cp_catalog_page_sk",
    "catalog_returns": None, "catalog_sales": None, "customer": "c_customer_sk",
    "customer_address": "ca_address_sk", "customer_demographics": "cd_demo_sk",
    "date_dim": "d_date_sk", "household_demographics": "hd_demo_sk",
    "income_band": "ib_income_band_sk", "inventory": None, "item": "i_item_sk",
    "promotion": "p_promo_sk", "reason": "r_reason_sk", "ship_mode": "sm_ship_mode_sk",
    "store": "s_store_sk", "store_returns": None, "store_sales": None,
    "time_dim": "t_time_sk", "warehouse": "w_warehouse_sk", "web_page": "wp_web_page_sk",
    "web_returns": None, "web_sales": None, "web_site": "web_site_sk",
}

# datetime64 columns -> ordinal-day integers (NaT -> NaN).
DATE_COLS = {
    "cc_rec_end_date", "cc_rec_start_date", "d_date", "i_rec_end_date",
    "i_rec_start_date", "s_rec_end_date", "s_rec_start_date", "web_rec_end_date",
    "web_rec_start_date", "wp_rec_end_date", "wp_rec_start_date",
}

# string categoricals (after drops) that get integer-coded (NA -> -1).
CAT_COLS = {
    "c_birth_country", "c_preferred_cust_flag", "c_salutation", "ca_country",
    "ca_location_type", "ca_state", "ca_street_type", "cc_class", "cc_company_name",
    "cc_country", "cc_division_name", "cc_hours", "cc_manager", "cc_market_manager",
    "cc_mkt_class", "cc_mkt_desc", "cc_name", "cc_street_name", "cc_street_number",
    "cc_street_type", "cc_suite_number", "cd_credit_rating", "cd_education_status",
    "cd_gender", "cd_marital_status", "cp_type", "d_current_month", "d_current_quarter",
    "d_current_year", "d_day_name", "d_following_holiday", "d_holiday", "d_weekend",
    "hd_buy_potential", "i_brand", "i_category", "i_class", "i_color", "i_size",
    "i_units", "p_channel_dmail", "p_promo_name", "r_reason_desc", "s_city",
    "s_country", "s_hours", "s_manager", "s_market_desc", "s_market_manager",
    "s_state", "s_store_name", "s_street_name", "s_street_number", "s_street_type",
    "s_suite_number", "s_zip", "sm_carrier", "sm_code", "sm_contract", "sm_type",
    "t_am_pm", "t_meal_time", "t_shift", "t_sub_shift", "w_country", "w_street_name",
    "w_street_number", "w_street_type", "w_suite_number", "w_warehouse_name",
    "web_city", "web_company_name", "web_country", "web_manager", "web_market_manager",
    "web_mkt_class", "web_mkt_desc", "web_name", "web_street_name", "web_street_number",
    "web_street_type", "web_suite_number", "web_zip", "wp_autogen_flag", "wp_type",
}

# Columns excluded from the modeled non-key attributes (TPC-DS has no within-row
# line-counter like TPC-H's l_linenumber, so this is empty — kept for symmetry with
# the TPC-H data layer's EXCLUDE_ATTRS).
EXCLUDE_ATTRS: frozenset = frozenset()

# FK edge map, child -> [(fk_col, parent_table, parent_pk, [])], behind the heavy-key
# carve-out (top-500 parent keys by cross-table fan-out) and the rich / auto clustering
# features. Derived from KEYS: a non-primary *_sk column references the dimension its
# suffix names (cs_ship_date_sk -> date_dim.d_date_sk, wp_customer_sk -> customer, ...).
# Until 2026-11-08 this was empty, which switched both mechanisms off on TPC-DS only.
_SK_PARENT = {                      # suffix -> parent table; longest suffix wins
    "_date_sk": "date_dim", "_time_sk": "time_dim", "_item_sk": "item",
    "_customer_sk": "customer", "_cdemo_sk": "customer_demographics",
    "_hdemo_sk": "household_demographics", "_addr_sk": "customer_address",
    "_call_center_sk": "call_center", "_catalog_page_sk": "catalog_page",
    "_ship_mode_sk": "ship_mode", "_warehouse_sk": "warehouse", "_reason_sk": "reason",
    "_promo_sk": "promotion", "_store_sk": "store", "_web_page_sk": "web_page",
    "_web_site_sk": "web_site", "_income_band_sk": "income_band",
}


def _fk_feats() -> dict:
    out: dict = {}
    for child, cols in KEYS.items():
        for col in cols:
            if col == PRIMARY[child]:
                continue
            parent = next((p for suf, p in sorted(_SK_PARENT.items(), key=lambda kv: -len(kv[0]))
                           if col.endswith(suf)), None)
            if parent is None or parent == child:
                raise ValueError(f"tpcds: no FK parent for {child}.{col}")
            out.setdefault(child, []).append((col, parent, PRIMARY[parent], []))
    return out


FK_FEATS: dict = _fk_feats()

# Table prefixes, longest-first so the longest match wins (e.g. "cc_" before "c_",
# "web_"/"ws_"/"wr_"/"wp_" before "w_"). Drives col_table().
_PREFIXES = sorted({
    "cc_": "call_center", "cp_": "catalog_page", "cr_": "catalog_returns",
    "cs_": "catalog_sales", "ca_": "customer_address", "cd_": "customer_demographics",
    "c_": "customer", "d_": "date_dim", "hd_": "household_demographics",
    "ib_": "income_band", "inv_": "inventory", "i_": "item", "p_": "promotion",
    "r_": "reason", "sm_": "ship_mode", "sr_": "store_returns", "ss_": "store_sales",
    "s_": "store", "t_": "time_dim", "w_": "warehouse", "wp_": "web_page",
    "wr_": "web_returns", "ws_": "web_sales", "web_": "web_site",
}.items(), key=lambda kv: -len(kv[0]))

DATE0 = np.datetime64("1990-01-01")


def col_table(col: str) -> str:
    """Map a column to its table by longest matching prefix."""
    for pre, tbl in _PREFIXES:
        if col.startswith(pre):
            return tbl
    raise KeyError(col)


def encode_date(s: str) -> int:
    return int((np.datetime64(s) - DATE0) / np.timedelta64(1, "D"))


def _encode_dates(s: pd.Series) -> np.ndarray:
    """datetime64 column -> ordinal float days from DATE0 (NaT -> NaN)."""
    days = (pd.to_datetime(s) - pd.Timestamp(DATE0)) / np.timedelta64(1, "D")
    return days.to_numpy(dtype=np.float64)


class TPCDS:
    """Loaded, encoded TPC-DS. ``tables[name]`` is a DataFrame; categorical maps in ``cat_map``."""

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
        for t in names or list(KEYS):
            df = pd.read_parquet(f"{self.data_dir}/{t}.parquet")
            df = df.drop(columns=[c for c in DROP_COLS.get(t, []) if c in df.columns])
            for c in df.columns:
                if c in DATE_COLS:
                    df[c] = _encode_dates(df[c])
                elif c in CAT_COLS:
                    cats = pd.Categorical(df[c])
                    self.cat_map[c] = {str(v): i for i, v in enumerate(cats.categories)}
                    df[c] = cats.codes.astype(np.int64)          # NA -> -1
                else:
                    df[c] = df[c].astype(np.float64)             # NA -> NaN
            self.tables[t] = df
        return self

    def encode_value(self, col: str, raw: str):
        raw = raw.strip()
        if col in DATE_COLS:
            return encode_date(raw.replace("DATE", "").replace("date", "").strip().strip("'"))
        if col in CAT_COLS:
            return self.cat_map.get(col, {}).get(raw.strip().strip("'"), -1)
        return float(raw)
