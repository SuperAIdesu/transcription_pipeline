from __future__ import annotations

import hashlib
import http.client
import shutil
import ssl
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import SplitResult, urlsplit
from urllib.request import Request, urlopen

TIMEOUT_S = 120.0
RETRY_ATTEMPTS = 3
RETRY_DELAY_S = 1.0


class PresignedTransferError(RuntimeError):
    """A presigned transfer failed without exposing the URL in the message."""


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _ssl_context(verify_tls: bool) -> ssl.SSLContext | None:
    if verify_tls:
        return None
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def _describe_error(error: BaseException) -> str:
    if isinstance(error, HTTPError):
        return f"HTTP {error.code} {error.reason}"
    if isinstance(error, URLError):
        return f"network error: {error.reason}"
    return f"{type(error).__name__}: {error}"


def _request_target(parts: SplitResult) -> str:
    target = parts.path or "/"
    if parts.query:
        target = f"{target}?{parts.query}"
    return target


def download_file(
    url: str,
    destination: Path,
    *,
    verify_tls: bool = True,
) -> Path:
    """Download a presigned URL to ``destination``.

    Error messages deliberately omit the URL: presigned URLs are bearer
    capabilities and job logs are often readable by other cluster users.
    """
    destination = destination.expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: BaseException | None = None
    for attempt in range(RETRY_ATTEMPTS):
        try:
            request = Request(url, method="GET")
            with (
                urlopen(
                    request,
                    timeout=TIMEOUT_S,
                    context=_ssl_context(verify_tls),
                ) as response,
                destination.open("wb") as handle,
            ):
                shutil.copyfileobj(response, handle, 1024 * 1024)
            return destination
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            last_error = error
            destination.unlink(missing_ok=True)
            if attempt + 1 == RETRY_ATTEMPTS:
                break
            time.sleep(RETRY_DELAY_S * (attempt + 1))
    raise PresignedTransferError(
        f"Could not download the staged input: {_describe_error(last_error)}"
    ) from last_error


class _PutFailed(Exception):
    def __init__(self, status: int, reason: str, body: bytes) -> None:
        super().__init__(f"HTTP {status} {reason}")
        self.status = status
        self.reason = reason
        self.body = body


def _put_once(
    url: str,
    *,
    data: bytes | None,
    path: Path | None,
    verify_tls: bool,
    content_type: str | None,
    if_none_match: bool,
) -> None:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise PresignedTransferError("Presigned upload URL must be http(s)")

    if parts.scheme == "https":
        connection: http.client.HTTPConnection = http.client.HTTPSConnection(
            parts.hostname,
            parts.port,
            timeout=TIMEOUT_S,
            context=_ssl_context(verify_tls),
        )
    else:
        connection = http.client.HTTPConnection(
            parts.hostname,
            parts.port,
            timeout=TIMEOUT_S,
        )

    try:
        connection.putrequest(
            "PUT",
            _request_target(parts),
            skip_host=True,
            skip_accept_encoding=True,
        )
        connection.putheader("Host", parts.netloc)
        size = len(data) if data is not None else path.stat().st_size
        connection.putheader("Content-Length", str(size))
        if content_type:
            connection.putheader("Content-Type", content_type)
        if if_none_match:
            connection.putheader("If-None-Match", "*")
        connection.endheaders()

        if data is not None:
            connection.send(data)
        else:
            with path.open("rb") as handle:
                while block := handle.read(1024 * 1024):
                    connection.send(block)

        response = connection.getresponse()
        body = response.read()
        if not 200 <= response.status < 300:
            raise _PutFailed(response.status, str(response.reason), body)
    finally:
        connection.close()


def _put_with_retries(
    url: str,
    *,
    data: bytes | None = None,
    path: Path | None = None,
    verify_tls: bool,
    content_type: str | None,
    if_none_match: bool,
) -> None:
    transport_error = False
    last_error: BaseException | None = None
    for attempt in range(RETRY_ATTEMPTS):
        try:
            _put_once(
                url,
                data=data,
                path=path,
                verify_tls=verify_tls,
                content_type=content_type,
                if_none_match=if_none_match,
            )
            return
        except _PutFailed as error:
            # A create-once upload can fail with 412 if a previous attempt
            # committed but its response was lost. The driver verifies the
            # manifest and artifact checksums, so treating that as success is
            # safe and avoids failing a long job after a network hiccup.
            if error.status == 412 and if_none_match and transport_error:
                return
            last_error = error
            retryable = error.status in {408, 429} or 500 <= error.status < 600
            if not retryable or attempt + 1 == RETRY_ATTEMPTS:
                break
            time.sleep(RETRY_DELAY_S * (attempt + 1))
        except (OSError, TimeoutError, http.client.HTTPException) as error:
            transport_error = True
            last_error = error
            if attempt + 1 == RETRY_ATTEMPTS:
                break
            time.sleep(RETRY_DELAY_S * (attempt + 1))

    if isinstance(last_error, _PutFailed):
        detail = last_error.body[:200].decode("utf-8", "replace")
        raise PresignedTransferError(
            f"Presigned upload failed: HTTP {last_error.status} "
            f"{last_error.reason}: {detail}"
        ) from last_error
    raise PresignedTransferError(
        f"Presigned upload failed: {_describe_error(last_error)}"
    ) from last_error


def put_file(
    url: str,
    path: Path,
    *,
    verify_tls: bool = True,
    content_type: str | None = None,
    if_none_match: bool = False,
) -> None:
    """PUT ``path`` to a presigned URL."""
    _put_with_retries(
        url,
        path=path.expanduser(),
        verify_tls=verify_tls,
        content_type=content_type,
        if_none_match=if_none_match,
    )


def put_bytes(
    url: str,
    data: bytes,
    *,
    verify_tls: bool = True,
    content_type: str | None = None,
    if_none_match: bool = False,
) -> None:
    """PUT an in-memory payload to a presigned URL."""
    _put_with_retries(
        url,
        data=data,
        verify_tls=verify_tls,
        content_type=content_type,
        if_none_match=if_none_match,
    )
