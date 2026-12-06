from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def repo_root() -> Path:
    for candidate in (Path(__file__).resolve().parents[1], Path.cwd(), *Path.cwd().parents):
        if (candidate / "configs").is_dir() and (candidate / "data").is_dir():
            return candidate
    raise FileNotFoundError(
        "CAI repository files (configs/, data/) not found; install editable with 'pip install -e .' "
        "from a repository clone or run commands from inside the checkout"
    )


def derive_seed(*parts: object) -> int:
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


def rng_for(*parts: object) -> np.random.Generator:
    import numpy as np
    return np.random.default_rng(derive_seed(*parts))


KEY_FILE_ENV = "CAI_MEDIATOR_KEY_FILE"


def key_path() -> Path:
    env = os.environ.get(KEY_FILE_ENV)
    return Path(env) if env else (repo_root() / ".cai_mediator.key")


def _check_key_file(target: Path) -> bytes:
    if target.stat().st_mode & 0o077:
        raise PermissionError(f"{target} must be readable by its owner only (chmod 600)")
    key = target.read_bytes()
    if len(key) != 32:
        raise ValueError(f"{target} must hold exactly 32 bytes")
    return key


def ensure_key(path: Path | None = None) -> Path:
    target = path or key_path()
    if target.exists():
        _check_key_file(target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{os.urandom(8).hex()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        try:
            os.write(fd, os.urandom(32))
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp, target)
        except FileExistsError:
            _check_key_file(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def secret_key(path: Path | None = None, create: bool = False) -> bytes:
    target = path or key_path()
    if not target.exists():
        if not create:
            raise FileNotFoundError(
                f"mediator key not found at {target}; run 'cai prep --steps mediator_key' first "
                f"(or set {KEY_FILE_ENV})"
            )
        ensure_key(target)
    return _check_key_file(target)


def key_fingerprint(key: bytes | None = None) -> str:
    raw = secret_key() if key is None else key
    return hmac.new(raw, b"cai-mediator-key-fingerprint", hashlib.sha256).hexdigest()[:16]


def secret_rng_for(key: bytes, *parts: object) -> np.random.Generator:
    import numpy as np
    mac = hmac.new(key, "\x1f".join(map(str, parts)).encode(), hashlib.sha256).digest()
    return np.random.default_rng(int.from_bytes(mac, "little"))
