import pytest

from app.core.config import Settings


class TestSentryConfigDefaults:
    @pytest.mark.parametrize(
        ("field", "expected"),
        [
            ("SENTRY_TRACES_SAMPLE_RATE", 1.0),
            ("SENTRY_SEND_DEFAULT_PII", False),
            ("SENTRY_ERROR_SAMPLE_RATE", 1.0),
        ],
    )
    def test_declared_default(
        self, field: str, expected: float | str | bool | None
    ) -> None:
        assert Settings.model_fields[field].default == expected


class TestDbPool:
    @pytest.mark.parametrize(
        ("field", "expected"),
        [("DB_POOL_SIZE", 5), ("DB_MAX_OVERFLOW", 10), ("DB_POOL_TIMEOUT", 30)],
    )
    def test_declared_default(self, field: str, expected: int) -> None:
        assert Settings.model_fields[field].default == expected

    def test_engine_uses_pool_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from app.core import db
        from app.core.config import settings

        monkeypatch.setattr(settings, "DB_POOL_SIZE", 7)
        monkeypatch.setattr(settings, "DB_MAX_OVERFLOW", 0)
        monkeypatch.setattr(settings, "DB_POOL_TIMEOUT", 15)
        captured: dict[str, object] = {}
        monkeypatch.setattr(
            db, "create_engine", lambda _url, **kwargs: captured.update(kwargs)
        )

        db.get_engine()

        assert (
            captured["pool_size"],
            captured["max_overflow"],
            captured["pool_timeout"],
        ) == (7, 0, 15)
