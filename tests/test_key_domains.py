"""Clustering kind detected from the join graph; the generic JOB-light parser; legacy upgrade."""
from __future__ import annotations

from types import SimpleNamespace

from flocore.data import imdb, stats, tpcds, tpch
from flocore.data.joingraph import clustering_kind, hubs, key_domains
from flocore.data.workload import parse_imdb
from flocore.selector import upgrade_legacy


def tp(keys, primary=None, fk=None):
    return SimpleNamespace(KEYS=keys, PRIMARY=primary or {}, FK_FEATS=fk or {})


def test_one_domain_with_hub_is_keydomain():
    t = tp({"hub": {"id": "d"}, "a": {"hid": "d"}, "b": {"hid": "d"}}, primary={"hub": "id"})
    assert len(key_domains(t)) == 1 and hubs(t, key_domains(t)[0]) == ["hub"]
    assert clustering_kind(t) == "keydomain"


def test_one_domain_without_hub_is_table():
    t = tp({"a": {"k": "d"}, "b": {"k": "d"}})
    assert len(key_domains(t)) == 1 and clustering_kind(t) == "table"


def test_two_domains_is_table():
    t = tp({"hub": {"id": "d"}, "a": {"hid": "d", "oid": "e"}, "o": {"id": "e"}}, primary={"hub": "id", "o": "id"})
    assert len(key_domains(t)) == 2 and clustering_kind(t) == "table"


def test_fk_edge_joins_differently_named_columns():
    t = tp({"p": {"p_sk": "p_sk"}, "c": {"c_p_sk": "c_p_sk"}}, primary={"p": "p_sk"}, fk={"c": [("c_p_sk", "p", "p_sk", [])]})
    assert len(key_domains(t)) == 1 and clustering_kind(t) == "keydomain"


def test_real_schemas():
    assert len(key_domains(tpch)) == 6 and clustering_kind(tpch) == "table"
    assert len(key_domains(stats)) == 2 and clustering_kind(stats) == "table"
    assert len(key_domains(tpcds)) == 17 and clustering_kind(tpcds) == "table"
    assert len(key_domains(imdb)) == 1 and hubs(imdb, key_domains(imdb)[0]) == ["title"]
    assert clustering_kind(imdb) == "keydomain"


def test_parse_imdb_resolves_aliases_and_joins():
    q = parse_imdb("select count(*) from movie_companies as imdb_mc, title as imdb_t, movie_info_idx as imdb_mii "
                   "where imdb_t.id = imdb_mc.movie_id and imdb_t.id = imdb_mii.movie_id and imdb_mii.info_type_id = 112 "
                   "and imdb_mc.company_type_id = 2;||715||61||@0-0@", imdb)
    assert q.aliases == ["movie_companies", "movie_info_idx", "title"] and q.true == 715
    assert sorted(q.edges) == [("movie_companies", "movie_id", "title", "id"), ("movie_info_idx", "movie_id", "title", "id")]
    assert q.preds == {"movie_info_idx": {"info_type_id": (112, 112)}, "movie_companies": {"company_type_id": (2, 2)}}
    q = parse_imdb("/* (imdb_mc, imdb_mii) */ SELECT COUNT(*) FROM movie_companies imdb_mc, movie_info_idx imdb_mii WHERE "
                   "(imdb_mc.movie_id = imdb_mii.movie_id) AND (imdb_mii.info_type_id > 100) AND (imdb_mii.info_type_id <= 112);||7||3||", imdb)
    assert q.edges == [("movie_companies", "movie_id", "movie_info_idx", "movie_id")]
    assert q.preds == {"movie_info_idx": {"info_type_id": (101, 112)}}
    assert parse_imdb("not a query", imdb) is None


def test_upgrade_legacy_renames_tables_and_fills_schema():
    m = {"kind": "imdb", "tables": {"imdb_mc": {"keys": [1], "pairs": []}, "imdb_t": {"keys": [1], "pairs": []}}}
    upgrade_legacy(m)
    assert m["kind"] == "keydomain" and set(m["tables"]) == {"movie_companies", "title"}
    assert m["tables"]["movie_companies"]["key"] == "movie_id" and m["tables"]["movie_companies"]["attrs"] == ["company_type_id", "company_id"]
    assert m["tables"]["title"]["ordinal"] == ["production_year"] and m["tables"]["movie_companies"]["ordinal"] == []
    assert upgrade_legacy({"kind": "table", "tables": {}})["kind"] == "table"
