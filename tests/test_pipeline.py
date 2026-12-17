from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlparse

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "langchain"))

import lc_config
import pipeline
from evaluate import keyword_recall


def _sitemap_response(xml: str) -> Mock:
    response = Mock()
    response.text = xml
    response.raise_for_status = Mock()
    return response


def test_fetch_sitemap_urls_filters_by_prefix_and_caps_max_urls() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset>
      <url><loc>https://docs.pytorch.org/docs/stable/a.html</loc></url>
      <url><loc>https://docs.pytorch.org/tutorials/b.html</loc></url>
      <url><loc>https://docs.pytorch.org/docs/stable/c.html</loc></url>
      <url><loc>https://docs.pytorch.org/docs/stable/d.html</loc></url>
    </urlset>
    """
    with patch.object(pipeline.requests, "get", return_value=_sitemap_response(xml)) as get:
        urls = pipeline.fetch_sitemap_urls(
            sitemap_url="https://docs.pytorch.org/docs/stable/sitemap.xml",
            max_urls=2,
            url_prefixes=["https://docs.pytorch.org/docs/stable"],
            timeout=5,
        )

    assert urls == [
        "https://docs.pytorch.org/docs/stable/a.html",
        "https://docs.pytorch.org/docs/stable/c.html",
    ]
    get.assert_called_once_with(
        "https://docs.pytorch.org/docs/stable/sitemap.xml", timeout=5
    )


def test_default_sitemap_and_prefix_share_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SITEMAP_URL", raising=False)
    monkeypatch.delenv("URL_PREFIXES", raising=False)

    with patch.object(lc_config, "load_dotenv"):
        config = lc_config.load_config()

    assert urlparse(config.sitemap_url).netloc == "docs.pytorch.org"
    assert len(config.url_prefixes) == 1
    assert urlparse(config.url_prefixes[0]).netloc == "docs.pytorch.org"


def test_ingest_documents_raises_when_no_urls_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SITEMAP_URL", raising=False)
    monkeypatch.delenv("URL_PREFIXES", raising=False)

    with patch.object(lc_config, "load_dotenv"):
        config = lc_config.load_config()

    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset>
      <url><loc>https://example.com/other.html</loc></url>
    </urlset>
    """
    with patch.object(pipeline.requests, "get", return_value=_sitemap_response(xml)):
        with pytest.raises(ValueError) as exc_info:
            pipeline.ingest_documents(config)

    assert "SITEMAP_URL" in str(exc_info.value)
    assert "URL_PREFIXES" in str(exc_info.value)


def test_keyword_recall() -> None:
    assert keyword_recall("anything", []) == 0.0
    assert keyword_recall("A Module is a base class", ["module", "base class"]) == 1.0
    assert keyword_recall("PyTorch module", ["module", "base class", "missing"]) == pytest.approx(
        1 / 3
    )
