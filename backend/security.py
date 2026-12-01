import os
from cryptography.fernet import Fernet

try:
    from slowapi import Limiter
    from slowapi.util import get_remote_address
except Exception:  # pragma: no cover - fallback for minimal deployments
    class Limiter:  # type: ignore[override]
        def __init__(self, *args, **kwargs):
            pass

        def limit(self, *args, **kwargs):
            def decorator(func):
                return func
            return decorator

    def get_remote_address(*args, **kwargs):
        return "local"

# Must be a fixed key from the environment. A random fallback key would change on every
# restart and make all previously stored training data impossible to decrypt.
ENCRYPTION_KEY = os.getenv("ENCRYPTION_KEY")
if not ENCRYPTION_KEY or ENCRYPTION_KEY == "REPLACE_WITH_FERNET_KEY":
    raise RuntimeError(
        "ENCRYPTION_KEY is not set. Generate one with: "
        "python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
    )

_fernet = Fernet(ENCRYPTION_KEY.encode())


def encrypt_bytes(data: bytes) -> bytes:
    return _fernet.encrypt(data)


def decrypt_bytes(token: bytes) -> bytes:
    return _fernet.decrypt(token)


# Rate limiter keyed by client IP — applied per-route in main.py.
limiter = Limiter(key_func=get_remote_address)
