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
        ("environment", "expected"),
        [
            ("staging", (3, 4, 15)),
            ("production", (5, 10, 30)),
            ("development", (5, 10, 30)),
        ],
    )
    def test_engine_uses_environment_pool(
        self,
        monkeypatch: pytest.MonkeyPatch,
        environment: str,
        expected: tuple[int, int, int],
    ) -> None:
        from app.core import db
        from app.core.config import settings

        monkeypatch.setattr(settings, "ENVIRONMENT", environment)
        captured: dict[str, object] = {}
        monkeypatch.setattr(
            db, "create_engine", lambda _url, **kwargs: captured.update(kwargs)
        )

        db.get_engine()

        assert (
            captured["pool_size"],
            captured["max_overflow"],
            captured["pool_timeout"],
        ) == expected
