"""Exercise the Redis archive cache without downloading or building Redis."""
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile

import pytest

from scripts import setup_local_redis as setup


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as stream:
        directory = tarfile.TarInfo(f"redis-{setup.VERSION}/")
        directory.type = tarfile.DIRTYPE
        stream.addfile(directory)
    payload = buffer.getvalue()
    monkeypatch.setattr(setup, "SHA256", hashlib.sha256(payload).hexdigest())
    return tmp_path / ".tools" / f"redis-{setup.VERSION}.tar.gz", payload


@pytest.mark.parametrize("failure", ["interrupted", "corrupt"])
def test_failed_download_can_be_retried_and_reused(archive, monkeypatch, failure):
    cache, payload = archive
    downloads = []

    def run(command, **kwargs):
        if command[0] == "curl":
            destination = Path(command[command.index("-o") + 1])
            downloads.append(destination)
            if len(downloads) == 1:
                destination.write_bytes(b"incomplete")
                if failure == "interrupted":
                    raise subprocess.CalledProcessError(28, command)
                return
            destination.write_bytes(payload)
        else:
            assert cache.read_bytes() == payload

    monkeypatch.setattr(setup.subprocess, "run", run)
    error = subprocess.CalledProcessError if failure == "interrupted" else ValueError
    with pytest.raises(error):
        setup.main()
    assert not cache.exists()
    assert not downloads[0].exists()

    setup.main()
    assert cache.read_bytes() == payload
    assert (cache.parent / f"redis-{setup.VERSION}").is_dir()
    setup.main()
    assert len(downloads) == 2


def test_invalid_existing_archive_is_preserved(archive, monkeypatch):
    cache, _ = archive
    cache.parent.mkdir()
    cache.write_bytes(b"old partial download")
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected command"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        setup.main()
    assert cache.read_bytes() == b"old partial download"
