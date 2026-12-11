from unittest.mock import patch

import httpx
import pytest

from src.acquisition.download import compute_sha256, download_pdf


def test_pdf_validation_and_sha(tmp_path):
    dummy_pdf = tmp_path / "test.pdf"
    content = b"%PDF-1.4 sample pdf content for testing validation exceeding ten kilobytes " + b"x" * 10500
    dummy_pdf.write_bytes(content)

    assert content.startswith(b"%PDF-")
    assert len(content) > 10240

    sha = compute_sha256(dummy_pdf)
    assert isinstance(sha, str)
    assert len(sha) == 64


def test_download_pdf_success(tmp_path):
    valid_pdf_bytes = b"%PDF-1.4 valid pdf content " + b"a" * 11000
    dest = tmp_path / "downloaded.pdf"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=valid_pdf_bytes)

    transport = httpx.MockTransport(handler)
    with patch("httpx.Client", return_value=httpx.Client(transport=transport)):
        download_pdf("https://example.com/test.pdf", dest)

    assert dest.exists()
    assert dest.read_bytes().startswith(b"%PDF-")


def test_download_pdf_invalid_pdf(tmp_path):
    invalid_bytes = b"Not a PDF " + b"x" * 11000
    dest = tmp_path / "invalid.pdf"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=invalid_bytes)

    transport = httpx.MockTransport(handler)
    with patch("httpx.Client", return_value=httpx.Client(transport=transport)):
        with pytest.raises(ValueError, match="not a valid PDF"):
            download_pdf("https://example.com/invalid.pdf", dest)


def test_atomic_download_replacement(tmp_path):
    valid_pdf_bytes = b"%PDF-1.4 atomic download test content " + b"b" * 11000
    dest = tmp_path / "atomic.pdf"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=valid_pdf_bytes)

    transport = httpx.MockTransport(handler)
    with patch("httpx.Client", return_value=httpx.Client(transport=transport)):
        download_pdf("https://example.com/atomic.pdf", dest)

    assert dest.exists()
    assert not (tmp_path / "atomic.tmp").exists()
    assert dest.read_bytes().startswith(b"%PDF-")
