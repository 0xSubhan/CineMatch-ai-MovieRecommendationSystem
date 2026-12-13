"""Tests for poster URL fallback and batch resolver."""

from cinematch.posters import _resize_imdb_url, resolve_posters_batch


def test_resize_imdb_url() -> None:
    raw = "https://m.media-amazon.com/images/M/MV5BTEST._V1_.jpg"
    assert _resize_imdb_url(raw) == "https://m.media-amazon.com/images/M/MV5BTEST._V1_UX300.jpg"


def test_resolve_posters_batch_empty() -> None:
    assert resolve_posters_batch([]) == []
