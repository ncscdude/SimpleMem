"""
Tests for the MCP server's MultiTenantVectorStore.

Runs against both copies of the server (MCP/server and
simplemem/integrations/server) so they cannot silently drift apart.
The store swallows exceptions and returns [] on error, so every search test
asserts on concrete results rather than just "no exception".
"""
import asyncio
import importlib
import os
import sys

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MCP_DIR = os.path.join(_REPO_ROOT, "MCP")
if _MCP_DIR not in sys.path:
    sys.path.insert(0, _MCP_DIR)

_SERVER_PACKAGES = ["server", "simplemem.integrations.server"]

DIM = 4


def run(coro):
    return asyncio.run(coro)


def vec(*values):
    return [float(v) for v in values]


@pytest.fixture(params=_SERVER_PACKAGES)
def server_modules(request):
    vector_store = importlib.import_module(f"{request.param}.database.vector_store")
    models = importlib.import_module(f"{request.param}.auth.models")
    return vector_store, models


@pytest.fixture
def store(server_modules, tmp_path):
    vector_store, _ = server_modules
    return vector_store.MultiTenantVectorStore(
        db_path=str(tmp_path / "lancedb"), embedding_dimension=DIM
    )


@pytest.fixture
def MemoryEntry(server_modules):
    return server_modules[1].MemoryEntry


@pytest.fixture
def seeded(store, MemoryEntry):
    entries = [
        MemoryEntry(
            entry_id="alice-meeting",
            lossless_restatement="Alice met Bob at Starbucks on 2025-01-15 to discuss the budget",
            keywords=["Alice", "Bob", "Starbucks", "budget"],
            timestamp="2025-01-15T14:00:00",
            location="Starbucks, Shanghai",
            persons=["Alice", "Bob"],
            entities=["budget"],
            topic="Budget meeting",
        ),
        MemoryEntry(
            entry_id="charlie-launch",
            lossless_restatement="Charlie announced the Apollo launch on 2025-02-01",
            keywords=["Charlie", "Apollo", "launch"],
            timestamp="2025-02-01T09:00:00",
            location="Houston",
            persons=["Charlie"],
            entities=["Apollo"],
            topic="Product launch",
        ),
        MemoryEntry(
            entry_id="bare",
            lossless_restatement="A note that mentions apollo only in its text",
        ),
    ]
    embeddings = [vec(1, 0, 0, 0), vec(0, 1, 0, 0), vec(0, 0, 1, 0)]
    assert run(store.add_entries("user_a", entries, embeddings)) == 3
    return store


def ids(entries):
    return [entry.entry_id for entry in entries]


# --- add / count / stats -------------------------------------------------


def test_add_entries_counts_and_stats(seeded):
    assert run(seeded.count_entries("user_a")) == 3
    assert seeded.get_stats("user_a") == {
        "table_name": "user_a",
        "entry_count": 3,
        "embedding_dimension": DIM,
    }


def test_add_entries_rejects_mismatched_embeddings(store, MemoryEntry):
    with pytest.raises(ValueError):
        run(store.add_entries("user_a", [MemoryEntry(lossless_restatement="x")], []))


def test_add_entries_empty_is_noop(store):
    assert run(store.add_entries("user_a", [], [])) == 0
    assert run(store.count_entries("user_a")) == 0


def test_round_trip_preserves_fields_and_normalises_empty_values(seeded):
    by_id = {entry.entry_id: entry for entry in run(seeded.get_all_entries("user_a"))}
    assert set(by_id) == {"alice-meeting", "charlie-launch", "bare"}

    alice = by_id["alice-meeting"]
    assert alice.keywords == ["Alice", "Bob", "Starbucks", "budget"]
    assert alice.persons == ["Alice", "Bob"]
    assert alice.entities == ["budget"]
    assert alice.location == "Starbucks, Shanghai"
    assert alice.timestamp == "2025-01-15T14:00:00"
    assert alice.topic == "Budget meeting"

    bare = by_id["bare"]
    assert (bare.keywords, bare.persons, bare.entities) == ([], [], [])
    assert (bare.timestamp, bare.location, bare.topic) == (None, None, None)


# --- semantic search -----------------------------------------------------


def test_semantic_search_returns_nearest_first(seeded):
    results = run(seeded.semantic_search("user_a", vec(0, 0.9, 0.1, 0), top_k=2))
    assert ids(results) == ["charlie-launch", "bare"]


def test_semantic_search_on_empty_table(store):
    assert run(store.semantic_search("nobody", vec(1, 0, 0, 0))) == []


# --- keyword search ------------------------------------------------------


def test_keyword_search_ranks_keyword_list_above_text_match(seeded):
    # "Apollo" is in charlie's keyword list (2 pts) and text (1 pt);
    # "bare" only mentions it in text (1 pt). Matching is case-insensitive.
    results = run(seeded.keyword_search("user_a", ["APOLLO"], top_k=5))
    assert ids(results) == ["charlie-launch", "bare"]


def test_keyword_search_respects_top_k_and_skips_non_matches(seeded):
    assert ids(run(seeded.keyword_search("user_a", ["apollo"], top_k=1))) == [
        "charlie-launch"
    ]
    assert run(seeded.keyword_search("user_a", ["nonexistent"])) == []


# --- structured search ---------------------------------------------------


def test_structured_search_by_persons_is_case_insensitive(seeded):
    assert ids(run(seeded.structured_search("user_a", persons=["bob"]))) == [
        "alice-meeting"
    ]


def test_structured_search_by_location_substring(seeded):
    assert ids(run(seeded.structured_search("user_a", location="shanghai"))) == [
        "alice-meeting"
    ]


def test_structured_search_by_entities(seeded):
    assert ids(run(seeded.structured_search("user_a", entities=["apollo"]))) == [
        "charlie-launch"
    ]


def test_structured_search_by_timestamp_range(seeded):
    results = run(
        seeded.structured_search(
            "user_a",
            timestamp_start="2025-01-20T00:00:00",
            timestamp_end="2025-02-28T00:00:00",
        )
    )
    # Entries without a timestamp are not excluded by a range filter.
    assert set(ids(results)) == {"charlie-launch", "bare"}


def test_structured_search_combines_filters(seeded):
    assert run(
        seeded.structured_search("user_a", persons=["Alice"], location="Houston")
    ) == []


def test_structured_search_respects_top_k(seeded):
    results = run(
        seeded.structured_search("user_a", timestamp_start="2000-01-01", top_k=2)
    )
    assert len(results) == 2


# --- multi-tenancy and lifecycle -----------------------------------------


def test_tables_are_isolated_per_tenant(seeded, MemoryEntry):
    run(
        seeded.add_entries(
            "user_b",
            [MemoryEntry(entry_id="b-only", lossless_restatement="Bob's private note")],
            [vec(1, 0, 0, 0)],
        )
    )
    assert ids(run(seeded.get_all_entries("user_b"))) == ["b-only"]
    assert "b-only" not in ids(run(seeded.get_all_entries("user_a")))
    assert ids(run(seeded.keyword_search("user_b", ["Alice"]))) == []


def test_reopening_store_sees_existing_table(seeded, server_modules):
    vector_store, _ = server_modules
    reopened = vector_store.MultiTenantVectorStore(
        db_path=seeded.db_path, embedding_dimension=DIM
    )
    assert run(reopened.count_entries("user_a")) == 3


def test_clear_table_empties_but_keeps_table_usable(seeded, MemoryEntry):
    assert run(seeded.clear_table("user_a")) is True
    assert run(seeded.count_entries("user_a")) == 0
    run(
        seeded.add_entries(
            "user_a", [MemoryEntry(lossless_restatement="fresh")], [vec(1, 1, 0, 0)]
        )
    )
    assert run(seeded.count_entries("user_a")) == 1


def test_delete_table_removes_data(seeded, server_modules):
    vector_store, _ = server_modules
    assert run(seeded.delete_table("user_a")) is True
    assert not vector_store._table_exists(seeded.db, "user_a")
    assert run(seeded.delete_table("never_created")) is True


# --- _table_exists compatibility -----------------------------------------


class _Listing:
    def __init__(self, tables, page_token=None):
        self.tables = tables
        self.page_token = page_token


class _LocalDBWithoutTableExists:
    """Mimics LanceDB 0.41: table_exists raises on local connections."""

    def __init__(self, pages):
        self._pages = pages

    def table_exists(self, table_id):
        raise NotImplementedError("Namespace operations are not supported")

    def list_tables(self, page_token=None):
        return self._pages[page_token]


class _LegacyDB:
    """Mimics old LanceDB: only table_names()."""

    def table_names(self):
        return ["legacy"]


def test_table_exists_falls_back_to_paginated_list_tables(server_modules):
    vector_store, _ = server_modules
    db = _LocalDBWithoutTableExists(
        {None: _Listing(["a"], page_token="p2"), "p2": _Listing(["b"])}
    )
    assert vector_store._table_exists(db, "b") is True
    assert vector_store._table_exists(db, "missing") is False


def test_table_exists_falls_back_to_table_names(server_modules):
    vector_store, _ = server_modules
    assert vector_store._table_exists(_LegacyDB(), "legacy") is True
    assert vector_store._table_exists(_LegacyDB(), "other") is False
