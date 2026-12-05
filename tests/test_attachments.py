from __future__ import annotations

from pathlib import Path

import pytest

from pydantic_ai_photon import PhotonToolError
from pydantic_ai_photon._attachments import MAX_ATTACHMENT_BYTES, AttachmentPolicy, read_attachment


def code_of(call: object) -> str:
    assert isinstance(call, PhotonToolError)
    return call.code


def refused(policy: AttachmentPolicy, value: str) -> str:
    with pytest.raises(PhotonToolError) as raised:
        policy.select(value)
    return raised.value.code


def test_a_file_inside_the_roots_is_allowed(tmp_path: Path) -> None:
    file = tmp_path / "a.png"
    file.write_bytes(b"png")
    assert AttachmentPolicy([tmp_path]).select(str(file)) == file.resolve()


def test_no_roots_means_no_local_files(tmp_path: Path) -> None:
    file = tmp_path / "a.png"
    file.write_bytes(b"png")
    assert refused(AttachmentPolicy([]), str(file)) == "ATTACHMENT_SOURCE_REFUSED"


def test_a_file_outside_the_roots_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    assert refused(AttachmentPolicy([root]), str(outside)) == "ATTACHMENT_SOURCE_REFUSED"
    assert refused(AttachmentPolicy([root]), str(root / ".." / "secret.txt")) == "ATTACHMENT_SOURCE_REFUSED"


def test_a_symlink_leading_outside_the_roots_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    (root / "link.txt").symlink_to(outside)
    assert refused(AttachmentPolicy([root]), str(root / "link.txt")) == "ATTACHMENT_SOURCE_REFUSED"


def test_urls_are_refused(tmp_path: Path) -> None:
    assert refused(AttachmentPolicy([tmp_path]), "https://example.com/a.png") == "ATTACHMENT_SOURCE_REFUSED"


def test_a_missing_file_can_be_fixed_by_the_model(tmp_path: Path) -> None:
    assert refused(AttachmentPolicy([tmp_path]), str(tmp_path / "none.png")) == "FILE_NOT_FOUND"


def test_a_file_over_the_limit_is_refused(tmp_path: Path) -> None:
    big = tmp_path / "big.bin"
    with big.open("wb") as file:
        file.truncate(MAX_ATTACHMENT_BYTES + 1)
    with pytest.raises(PhotonToolError) as raised:
        read_attachment(big)
    assert raised.value.code == "ATTACHMENT_TOO_LARGE"


def test_reading_guesses_the_type_and_hashes_the_bytes(tmp_path: Path) -> None:
    file = tmp_path / "a.png"
    file.write_bytes(b"png")
    prepared = read_attachment(file)
    assert prepared.content_type == "image/png"
    assert prepared.filename == "a.png"
    assert len(prepared.digest) == 64
