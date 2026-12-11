from __future__ import annotations

import json
import mimetypes
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .artifacts import utc_now
from .transfer import sha256_file


def _as_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


MAX_PRESIGN_TTL_S = 604800


def _presign_ttl(value: str | None, default: int = 86400) -> int:
    if value is None or not value.strip():
        return default
    try:
        ttl = int(value)
    except ValueError as error:
        raise RuntimeError(
            "TRANSCRIPTION_S3_PRESIGN_TTL must be an integer number of seconds"
        ) from error
    if not 1 <= ttl <= MAX_PRESIGN_TTL_S:
        raise RuntimeError(
            f"TRANSCRIPTION_S3_PRESIGN_TTL must be between 1 and "
            f"{MAX_PRESIGN_TTL_S} seconds"
        )
    return ttl


@dataclass(frozen=True, slots=True)
class S3Config:
    bucket: str
    prefix: str = "transcription"
    endpoint_url: str | None = None
    region: str | None = None
    access_key_id: str | None = None
    secret_access_key: str | None = None
    session_token: str | None = None
    verify: bool = True
    presign_ttl: int = 86400

    @classmethod
    def from_env(cls) -> S3Config:
        load_dotenv()
        bucket = os.getenv("TRANSCRIPTION_S3_BUCKET") or os.getenv("S3_BUCKET")
        if not bucket:
            raise RuntimeError(
                "S3 is not configured. Set TRANSCRIPTION_S3_BUCKET (and optionally "
                "TRANSCRIPTION_S3_PREFIX, TRANSCRIPTION_S3_ENDPOINT_URL, "
                "AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)."
            )
        prefix = os.getenv("TRANSCRIPTION_S3_PREFIX", "transcription").strip("/")
        endpoint_url = (
            os.getenv("TRANSCRIPTION_S3_ENDPOINT_URL")
            or os.getenv("AWS_ENDPOINT_URL_S3")
            or os.getenv("S3_ENDPOINT_URL")
            or None
        )
        region = (
            os.getenv("AWS_DEFAULT_REGION")
            or os.getenv("AWS_REGION")
            or ("us-east-1" if endpoint_url else None)
        )
        return cls(
            bucket=bucket,
            prefix=prefix or "transcription",
            endpoint_url=endpoint_url,
            region=region,
            access_key_id=os.getenv("AWS_ACCESS_KEY_ID") or None,
            secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY") or None,
            session_token=os.getenv("AWS_SESSION_TOKEN") or None,
            verify=_as_bool(os.getenv("TRANSCRIPTION_S3_VERIFY"), True),
            presign_ttl=_presign_ttl(os.getenv("TRANSCRIPTION_S3_PRESIGN_TTL")),
        )


class S3ArtifactStore:
    """Small S3/MinIO helper for job artifacts.

    Key layout::

        <prefix>/jobs/<job_id>/_artifacts.json
        <prefix>/jobs/<job_id>/manifest.json
        <prefix>/jobs/<job_id>/transcript.json
        ...
    """

    def __init__(self, config: S3Config) -> None:
        self.config = config
        self._client_instance = None

    @classmethod
    def from_env(cls) -> S3ArtifactStore:
        return cls(S3Config.from_env())

    @property
    def client(self):
        if self._client_instance is None:
            try:
                import boto3
                from botocore.config import Config
            except ImportError as error:  # pragma: no cover - dependency check
                raise RuntimeError(
                    "boto3 is required for S3 artifact transfer. "
                    "Install the project dependencies."
                ) from error
            self._client_instance = boto3.client(
                "s3",
                endpoint_url=self.config.endpoint_url,
                region_name=self.config.region,
                aws_access_key_id=self.config.access_key_id,
                aws_secret_access_key=self.config.secret_access_key,
                aws_session_token=self.config.session_token,
                verify=self.config.verify,
                # With a custom endpoint and us-east-1, boto3 falls back to
                # SigV2 presigning unless v4 is requested explicitly.
                config=Config(signature_version="s3v4"),
            )
        return self._client_instance

    def job_prefix(self, job_id: str) -> str:
        prefix = self.config.prefix.strip("/")
        return f"{prefix}/jobs/{job_id}" if prefix else f"jobs/{job_id}"

    def key_for(self, job_id: str, relative_path: str) -> str:
        return f"{self.job_prefix(job_id)}/{relative_path.lstrip('/')}"

    def presign_get(self, key: str, *, expires_in: int | None = None) -> str:
        """Create a short-lived read URL for one object."""
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.config.bucket, "Key": key},
            ExpiresIn=expires_in or self.config.presign_ttl,
        )

    def presign_put(
        self,
        key: str,
        *,
        expires_in: int | None = None,
        if_none_match: bool = False,
    ) -> str:
        """Create a short-lived upload URL for one object.

        ``if_none_match`` makes the upload create-once, so a leaked URL cannot
        silently replace an artifact after the job has written it.
        """
        params: dict[str, Any] = {
            "Bucket": self.config.bucket,
            "Key": key,
        }
        if if_none_match:
            params["IfNoneMatch"] = "*"
        return self.client.generate_presigned_url(
            "put_object",
            Params=params,
            ExpiresIn=expires_in or self.config.presign_ttl,
        )

    def presign_uploads(
        self,
        job_id: str,
        relative_paths: Iterable[str],
        *,
        expires_in: int | None = None,
    ) -> dict[str, str]:
        """Presign every artifact key the cluster job may write."""
        paths = set(relative_paths)
        paths.add("_artifacts.json")
        ttl = expires_in or self.config.presign_ttl
        return {
            relative: self.presign_put(
                self.key_for(job_id, relative),
                expires_in=ttl,
                if_none_match=relative == "_artifacts.json",
            )
            for relative in sorted(paths)
        }

    def upload_input(self, job_id: str, path: Path) -> dict[str, Any]:
        path = path.expanduser().resolve()
        filename = path.name or "input"
        key = self.key_for(job_id, f"input/{filename}")
        sha256, size = sha256_file(path)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.client.upload_file(
            str(path),
            self.config.bucket,
            key,
            ExtraArgs={"ContentType": content_type},
        )
        return {
            "key": key,
            "filename": filename,
            "sha256": sha256,
            "size": size,
            "content_type": content_type,
        }

    def download_key(self, key: str, destination: Path) -> Path:
        destination = destination.expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(
            self.config.bucket,
            key,
            str(destination),
        )
        return destination

    def upload_run(self, job_id: str, run_dir: Path) -> dict[str, Any]:
        run_dir = run_dir.resolve()
        artifacts: list[dict[str, Any]] = []
        for path in sorted(run_dir.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(run_dir).as_posix()
            key = self.key_for(job_id, relative)
            sha256, size = sha256_file(path)
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.client.upload_file(
                str(path),
                self.config.bucket,
                key,
                ExtraArgs={"ContentType": content_type},
            )
            artifacts.append(
                {
                    "path": relative,
                    "key": key,
                    "sha256": sha256,
                    "size": size,
                    "content_type": content_type,
                }
            )

        manifest = {
            "job_id": job_id,
            "bucket": self.config.bucket,
            "prefix": self.job_prefix(job_id),
            "uploaded_at": utc_now(),
            "artifacts": artifacts,
        }
        self.client.put_object(
            Bucket=self.config.bucket,
            Key=self.key_for(job_id, "_artifacts.json"),
            Body=json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        return manifest

    def get_manifest(self, job_id: str) -> dict[str, Any]:
        response = self.client.get_object(
            Bucket=self.config.bucket,
            Key=self.key_for(job_id, "_artifacts.json"),
        )
        return json.loads(response["Body"].read().decode("utf-8"))

    def download_job(
        self,
        job_id: str,
        local_dir: Path,
        *,
        include: set[str] | None = None,
        verify: bool = True,
    ) -> dict[str, Any]:
        manifest = self.get_manifest(job_id)
        local_dir = local_dir.resolve()
        local_dir.mkdir(parents=True, exist_ok=True)
        selected: list[dict[str, Any]] = []
        for artifact in manifest.get("artifacts", []):
            relative = str(artifact["path"])
            if include is not None and relative not in include:
                continue
            destination = (local_dir / relative).resolve()
            if not destination.is_relative_to(local_dir):
                raise RuntimeError(
                    f"Refusing to write outside the output directory: {relative}"
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            self.client.download_file(
                self.config.bucket,
                str(artifact["key"]),
                str(destination),
            )
            if verify:
                sha256, size = sha256_file(destination)
                if sha256 != artifact["sha256"] or size != artifact["size"]:
                    destination.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Checksum mismatch for downloaded artifact: {relative}"
                    )
            selected.append(artifact)
        return {**manifest, "artifacts": selected}

    def delete_job(self, job_id: str) -> None:
        prefix = self.job_prefix(job_id) + "/"
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.config.bucket, Prefix=prefix):
            objects = [{"Key": item["Key"]} for item in page.get("Contents", [])]
            if objects:
                self.client.delete_objects(
                    Bucket=self.config.bucket,
                    Delete={"Objects": objects, "Quiet": True},
                )


def default_download_artifacts() -> set[str]:
    """Artifacts normally pulled back to the local machine.

    The canonical WAV and chunk WAVs are intentionally excluded; they stay in
    the cluster job directory and are deleted with it.
    """
    return {
        "manifest.json",
        "diarization.json",
        "diarization.rttm",
        "chunks.jsonl",
        "asr.jsonl",
        "alignment.jsonl",
        "transcript.json",
        "transcript.txt",
        "transcript.srt",
        "transcript.vtt",
    }
