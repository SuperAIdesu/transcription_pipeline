from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

import pytest

from transcription_pipeline import transfer


class _Handler(BaseHTTPRequestHandler):
    objects: ClassVar[dict[str, bytes]] = {}
    puts: ClassVar[list[dict]] = []

    def do_GET(self) -> None:
        key = urlsplit(self.path).path
        body = self.objects.get(key)
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_PUT(self) -> None:
        key = urlsplit(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if self.headers.get("If-None-Match") == "*" and key in self.objects:
            self.send_response(412)
            self.end_headers()
            self.wfile.write(b"exists")
            return
        self.objects[key] = body
        self.puts.append(
            {
                "key": key,
                "body": body,
                "content_type": self.headers.get("Content-Type"),
                "if_none_match": self.headers.get("If-None-Match"),
            }
        )
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, format: str, *args) -> None:
        pass


@pytest.fixture
def server_url():
    _Handler.objects = {}
    _Handler.puts = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_download_file_uses_presigned_url(tmp_path: Path, server_url: str) -> None:
    _Handler.objects["/bucket/input/meeting.mp3"] = b"audio"

    destination = transfer.download_file(
        f"{server_url}/bucket/input/meeting.mp3?X-Amz-Signature=secret",
        tmp_path / "input" / "meeting.mp3",
    )

    assert destination.read_bytes() == b"audio"


def test_put_file_and_bytes_use_presigned_urls(
    tmp_path: Path,
    server_url: str,
) -> None:
    source = tmp_path / "transcript.txt"
    source.write_text("hello")

    transfer.put_file(
        f"{server_url}/bucket/transcript.txt?X-Amz-Signature=secret",
        source,
        content_type="text/plain",
    )
    transfer.put_bytes(
        f"{server_url}/bucket/_artifacts.json?X-Amz-Signature=secret",
        b'{"ok": true}',
        content_type="application/json",
        if_none_match=True,
    )

    assert _Handler.objects["/bucket/transcript.txt"] == b"hello"
    assert _Handler.objects["/bucket/_artifacts.json"] == b'{"ok": true}'
    assert _Handler.puts[0]["content_type"] == "text/plain"
    assert _Handler.puts[1]["if_none_match"] == "*"


def test_put_bytes_reports_conditional_failure_without_url(server_url: str) -> None:
    _Handler.objects["/bucket/_artifacts.json"] = b"existing"

    with pytest.raises(transfer.PresignedTransferError, match="HTTP 412") as error:
        transfer.put_bytes(
            f"{server_url}/bucket/_artifacts.json?X-Amz-Signature=do-not-log",
            b'{"ok": true}',
            if_none_match=True,
        )

    assert "X-Amz-Signature" not in str(error.value)


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"hello")

    digest, size = transfer.sha256_file(path)

    assert digest == hashlib.sha256(b"hello").hexdigest()
    assert size == 5
