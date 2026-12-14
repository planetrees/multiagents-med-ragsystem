import pytest

from src.services.kv import set_kv


@pytest.fixture(autouse=True)
def isolated_kv():
    """Each test starts with an empty cache, session store and rate-limit window."""
    set_kv(None)
    yield
    set_kv(None)
