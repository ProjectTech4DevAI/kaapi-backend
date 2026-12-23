import pytest
import os

# Set environment before importing ANYTHING else
os.environ["ENVIRONMENT"] = "testing"

from fastapi.testclient import TestClient
from filelock import FileLock
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter
from sqlmodel import Session
from sqlalchemy import event
from typing import Any, Generator

# Now import after setting environment
from app.core import cache, rate_limit
from app.core.config import settings
from app.core.db import engine
from app.api.deps import get_db
from app.main import app
from app.tests.utils.user import authentication_token_from_email
from app.tests.utils.utils import get_superuser_token_headers
from app.tests.utils.auth import (
    get_superuser_test_auth_context,
    get_user_test_auth_context,
    TestAuthContext,
)
from app.tests.seed_data.seed_data import seed_database


@pytest.fixture(scope="function")
def db() -> Generator[Session, None, None]:
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection)

    nested = session.begin_nested()

    @event.listens_for(session, "after_transaction_end")
    def restart_savepoint(sess, trans):
        if trans.nested and not trans._parent.nested:
            sess.begin_nested()

    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture(scope="session", autouse=True)
def seed_baseline(
    tmp_path_factory: pytest.TempPathFactory, worker_id: str
) -> Generator[None, None, None]:
    """
    Seeds the database with baseline test data including credentials.

    This fixture runs automatically before any tests and ensures:
    - Organizations, users, projects are created
    - OpenAI credentials are created for all test projects
    - Langfuse credentials are created for all test projects
    - All test fixtures can rely on credentials existing

    Under pytest-xdist, seed_database wipes and re-inserts shared rows, so
    exactly one worker may run it; the others block on the lock and skip.
    """
    if worker_id == "master":  # not running under xdist
        with Session(engine) as session:
            seed_database(session)
        yield
        return

    root_tmp = tmp_path_factory.getbasetemp().parent
    with FileLock(root_tmp / "seed.lock"):
        seeded_flag = root_tmp / "seeded"
        if not seeded_flag.exists():
            with Session(engine) as session:
                seed_database(session)
            seeded_flag.touch()
    yield


@pytest.fixture(autouse=True)
def isolated_rate_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fresh in-memory limiter per test, so route tests sharing one org never trip 429 or touch real Redis."""
    monkeypatch.setattr(
        rate_limit, "_limiter", MovingWindowRateLimiter(MemoryStorage())
    )


class _MemoryRedis:
    """Dict-backed stand-in for the cache's Redis client."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value

    def delete(self, *keys: str) -> None:
        for key in keys:
            self.store.pop(key, None)


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch: pytest.MonkeyPatch) -> _MemoryRedis:
    """Fresh in-memory cache per test, so no test sees another's entries or touches real Redis."""
    memory = _MemoryRedis()
    monkeypatch.setattr(cache, "_redis", memory)
    return memory


@pytest.fixture
def aws_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dummy AWS creds for moto. setenv (not os.environ) so they unwind after the test."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_SECURITY_TOKEN", "testing")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", settings.AWS_DEFAULT_REGION)


@pytest.fixture
def no_retry_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tenacity binds nap.sleep at import (incl. nested decorators), so patch time.sleep."""
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _seconds: None)


@pytest.fixture(autouse=True)
def no_webhook_log(monkeypatch: pytest.MonkeyPatch) -> None:
    """send_callback writes webhook_log via its own Session(engine), outside the
    db fixture's rollback. test_send_callback_webhook_log.py overrides this."""
    monkeypatch.setattr("app.utils._save_webhook_log", lambda **_kwargs: None)


@pytest.fixture(scope="function")
def client(db: Session) -> Generator[TestClient, None, None]:
    app.dependency_overrides[get_db] = lambda: db
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="function")
def superuser_token_headers(client: TestClient) -> dict[str, str]:
    return get_superuser_token_headers(client)


@pytest.fixture(scope="function")
def normal_user_token_headers(client: TestClient, db: Session) -> dict[str, str]:
    return authentication_token_from_email(
        client=client, email=settings.EMAIL_TEST_USER, db=db
    )


@pytest.fixture
def superuser_api_key_header(db: Session) -> dict[str, str]:
    auth_ctx = get_superuser_test_auth_context(db)
    return {"X-API-KEY": auth_ctx.key}


@pytest.fixture
def user_api_key_header(db: Session) -> dict[str, str]:
    auth_ctx = get_user_test_auth_context(db)
    return {"X-API-KEY": auth_ctx.key}


@pytest.fixture
def superuser_api_key(db: Session) -> TestAuthContext:
    auth_ctx = get_superuser_test_auth_context(db)
    return auth_ctx


@pytest.fixture
def user_api_key(db: Session) -> TestAuthContext:
    auth_ctx = get_user_test_auth_context(db)
    return auth_ctx
