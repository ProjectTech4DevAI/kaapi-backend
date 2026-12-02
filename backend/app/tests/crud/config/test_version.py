from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session

from app.crud.config import ConfigVersionCrud
from app.models import ConfigBlob, ConfigVersionUpdate
from app.models.config.config import ConfigTag
from app.models.llm.request import NativeCompletionConfig
from app.tests.utils.test_data import (
    create_test_config,
    create_test_project,
    create_test_version,
)
from app.tests.utils.utils import make_integrity_error


@pytest.fixture
def example_config_blob():
    return ConfigBlob(
        completion=NativeCompletionConfig(
            provider="openai-native",
            type="text",
            params={
                "model": "gpt-4",
                "temperature": 0.8,
                "max_tokens": 1500,
            },
        )
    )


def test_create_version(db: Session, example_config_blob: ConfigBlob) -> None:
    """Test creating a new version for an existing configuration."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    config_blob = example_config_blob.model_dump()
    version_update = ConfigVersionUpdate(
        config_blob=config_blob,
        commit_message="Updated model and parameters",
    )

    version = version_crud.create_or_raise(version_update)

    assert version.id is not None
    assert version.config_id == config.id
    assert version.version == 2  # Should be 2 since config creation creates version 1
    assert version.config_blob == config_blob
    assert version.commit_message == "Updated model and parameters"
    assert version.deleted_at is None


def test_create_version_auto_increment(
    db: Session, example_config_blob: ConfigBlob
) -> None:
    """Test that version numbers auto-increment correctly."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    # Create multiple versions
    version2 = version_crud.create_or_raise(
        ConfigVersionUpdate(
            config_blob=example_config_blob.model_dump(), commit_message="Version 2"
        )
    )
    version3 = version_crud.create_or_raise(
        ConfigVersionUpdate(
            config_blob=example_config_blob.model_dump(), commit_message="Version 3"
        )
    )
    version4 = version_crud.create_or_raise(
        ConfigVersionUpdate(
            config_blob=example_config_blob.model_dump(), commit_message="Version 4"
        )
    )

    assert version2.version == 2
    assert version3.version == 3
    assert version4.version == 4


def test_create_version_config_not_found(db: Session) -> None:
    """Test creating a version for a non-existent config raises HTTPException."""
    project = create_test_project(db)
    non_existent_config_id = uuid4()

    # Tag is inherited from the parent config, so a missing config is rejected at
    # construction time.
    with pytest.raises(
        HTTPException, match=f"config with id '{non_existent_config_id}' not found"
    ):
        ConfigVersionCrud(
            session=db, project_id=project.id, config_id=non_existent_config_id
        )


def test_read_one_version(db: Session, example_config_blob: ConfigBlob) -> None:
    """Test reading a specific version by its version number."""
    config = create_test_config(db)
    version = create_test_version(
        db,
        config_id=config.id,
        project_id=config.project_id,
        config_blob=example_config_blob,
        commit_message="Test version",
    )

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    fetched_version = version_crud.read_one(version.version)

    assert fetched_version is not None
    assert fetched_version.id == version.id
    assert fetched_version.version == version.version
    assert fetched_version.config_id == config.id
    assert fetched_version.config_blob == example_config_blob.model_dump()


def test_read_one_version_not_found(db: Session) -> None:
    """Test reading a non-existent version returns None."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    non_existent_version = 999
    fetched_version = version_crud.read_one(non_existent_version)

    assert fetched_version is None


def test_read_one_version_deleted(db: Session) -> None:
    """Test reading a deleted version returns None."""
    config = create_test_config(db)
    version = create_test_version(db, config_id=config.id, project_id=config.project_id)

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    # Delete the version
    version_crud.delete_or_raise(version.version)

    # Try to read deleted version
    fetched_version = version_crud.read_one(version.version)

    assert fetched_version is None


def test_read_all_versions(db: Session) -> None:
    """Test reading all versions for a configuration."""
    config = create_test_config(db)

    # Create additional versions (config already has version 1)
    version2 = create_test_version(
        db,
        config_id=config.id,
        project_id=config.project_id,
        commit_message="Version 2",
    )
    version3 = create_test_version(
        db,
        config_id=config.id,
        project_id=config.project_id,
        commit_message="Version 3",
    )

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )
    versions = version_crud.read_all()

    assert len(versions) == 3
    version_numbers = [v.version for v in versions]
    assert 1 in version_numbers
    assert version2.version in version_numbers
    assert version3.version in version_numbers


def test_read_all_versions_pagination(db: Session) -> None:
    """Test reading versions with pagination."""
    config = create_test_config(db)

    # Create 4 additional versions
    for i in range(4):
        create_test_version(
            db,
            config_id=config.id,
            project_id=config.project_id,
            commit_message=f"Version {i + 2}",
        )

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    # Test skip and limit
    versions_page1 = version_crud.read_all(skip=0, limit=2)
    versions_page2 = version_crud.read_all(skip=2, limit=2)

    assert len(versions_page1) == 2
    assert len(versions_page2) == 2
    assert versions_page1[0].id != versions_page2[0].id


def test_read_all_versions_ordered_by_version_desc(db: Session) -> None:
    """Test that versions are ordered by version number in descending order."""
    config = create_test_config(db)

    # Create additional versions
    version2 = create_test_version(
        db,
        config_id=config.id,
        project_id=config.project_id,
        commit_message="Version 2",
    )
    version3 = create_test_version(
        db,
        config_id=config.id,
        project_id=config.project_id,
        commit_message="Version 3",
    )

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )
    versions = version_crud.read_all()

    # Versions should be in descending order (3, 2, 1)
    assert versions[0].version == version3.version
    assert versions[1].version == version2.version
    assert versions[2].version == 1


def test_read_all_versions_excludes_blob(db: Session) -> None:
    """Test that read_all returns ConfigVersionItems without config_blob."""
    config = create_test_config(db)
    create_test_version(
        db,
        config_id=config.id,
        project_id=config.project_id,
    )

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )
    versions = version_crud.read_all()

    # Verify versions are ConfigVersionItems (should not have config_blob field)
    for version in versions:
        assert hasattr(version, "id")
        assert hasattr(version, "version")
        assert hasattr(version, "commit_message")
        # ConfigVersionItems should not include config_blob
        assert not hasattr(version, "config_blob")


def test_read_all_versions_excludes_deleted(db: Session) -> None:
    """Test that read_all excludes deleted versions."""
    config = create_test_config(db)

    version2 = create_test_version(
        db,
        config_id=config.id,
        project_id=config.project_id,
        commit_message="Version 2",
    )
    version3 = create_test_version(
        db,
        config_id=config.id,
        project_id=config.project_id,
        commit_message="Version 3",
    )

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    # Delete version 2
    version_crud.delete_or_raise(version2.version)

    versions = version_crud.read_all()

    version_numbers = [v.version for v in versions]
    assert version2.version not in version_numbers
    assert 1 in version_numbers
    assert version3.version in version_numbers


def test_delete_version(db: Session) -> None:
    """Test soft deleting a version."""
    config = create_test_config(db)
    version = create_test_version(db, config_id=config.id, project_id=config.project_id)

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    version_crud.delete_or_raise(version.version)

    # Verify soft delete (deleted_at is set)
    db.refresh(version)
    assert version.deleted_at is not None


def test_delete_version_not_found(db: Session) -> None:
    """Test deleting a non-existent version raises HTTPException."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    non_existent_version = 999

    with pytest.raises(
        HTTPException,
        match=f"Version with number '{non_existent_version}' not found for config '{config.id}'",
    ):
        version_crud.delete_or_raise(non_existent_version)


def test_exists_version(db: Session) -> None:
    """Test that exists returns the version when it exists."""
    config = create_test_config(db)
    version = create_test_version(db, config_id=config.id, project_id=config.project_id)

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    existing_version = version_crud.exists_or_raise(version.version)

    assert existing_version.id == version.id
    assert existing_version.version == version.version


def test_exists_version_not_found(db: Session) -> None:
    """Test that exists raises HTTPException when version doesn't exist."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    non_existent_version = 999

    with pytest.raises(
        HTTPException,
        match=f"Version with number '{non_existent_version}' not found for config '{config.id}'",
    ):
        version_crud.exists_or_raise(non_existent_version)


def test_exists_version_deleted(db: Session) -> None:
    """Test that exists raises HTTPException for deleted versions."""
    config = create_test_config(db)
    version = create_test_version(db, config_id=config.id, project_id=config.project_id)

    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    # Delete the version
    version_crud.delete_or_raise(version.version)

    # exists should raise HTTPException
    with pytest.raises(
        HTTPException,
        match=f"Version with number '{version.version}' not found for config '{config.id}'",
    ):
        version_crud.exists_or_raise(version.version)


def test_create_version_different_configs(
    db: Session, example_config_blob: ConfigBlob
) -> None:
    """Test that version numbers are independent across different configs."""
    project = create_test_project(db)

    # Create two configs
    config1 = create_test_config(db, project_id=project.id, name="config-1")
    config2 = create_test_config(db, project_id=project.id, name="config-2")

    # Create versions for config1
    version_crud1 = ConfigVersionCrud(
        session=db, project_id=project.id, config_id=config1.id
    )
    version2_config1 = version_crud1.create_or_raise(
        ConfigVersionUpdate(
            config_blob=example_config_blob.model_dump(), commit_message="V2"
        )
    )

    # Create versions for config2
    version_crud2 = ConfigVersionCrud(
        session=db, project_id=project.id, config_id=config2.id
    )
    version2_config2 = version_crud2.create_or_raise(
        ConfigVersionUpdate(
            config_blob=example_config_blob.model_dump(), commit_message="V2"
        )
    )

    # Both should have version 2 (independent numbering)
    assert version2_config1.version == 2
    assert version2_config2.version == 2
    assert version2_config1.config_id == config1.id
    assert version2_config2.config_id == config2.id


def test_validate_immutable_fields_legacy_config_allows_text_update(
    db: Session, example_config_blob: ConfigBlob
) -> None:
    """Test that a legacy config (no type field) allows updates with type='text'."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    # Simulate a legacy config_blob without 'type' in completion
    legacy_blob = {
        "completion": {
            "provider": "openai-native",
            "params": {
                "model": "gpt-4",
                "temperature": 0.7,
                "max_tokens": 1000,
            },
        }
    }
    merged_blob = {
        "completion": {
            "provider": "openai-native",
            "type": "text",
            "params": {
                "model": "gpt-4",
                "temperature": 0.8,
                "max_tokens": 1500,
            },
        }
    }

    # Should NOT raise — legacy configs default to "text"
    version_crud._validate_immutable_fields(legacy_blob, merged_blob)


def test_validate_immutable_fields_legacy_config_rejects_non_text_update(
    db: Session, example_config_blob: ConfigBlob
) -> None:
    """Test that a legacy config (no type field) rejects updates with type != 'text'."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    legacy_blob = {
        "completion": {
            "provider": "openai-native",
            "params": {
                "model": "gpt-4",
                "temperature": 0.7,
            },
        }
    }
    merged_blob = {
        "completion": {
            "provider": "openai-native",
            "type": "stt",
            "params": {
                "model": "gpt-4",
                "temperature": 0.8,
            },
        }
    }

    with pytest.raises(
        HTTPException,
        match="Cannot change config type from 'text' to 'stt'",
    ):
        version_crud._validate_immutable_fields(legacy_blob, merged_blob)


def test_read_all_versions_config_not_found(db: Session) -> None:
    """Test reading versions for a non-existent config raises HTTPException."""
    project = create_test_project(db)
    non_existent_config_id = uuid4()

    with pytest.raises(
        HTTPException, match=f"config with id '{non_existent_config_id}' not found"
    ):
        ConfigVersionCrud(
            session=db, project_id=project.id, config_id=non_existent_config_id
        )


def test_read_all_versions_without_tag_uses_default_scope(
    db: Session,
) -> None:
    """Test omitted tag scope allows default config versions."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db,
        project_id=config.project_id,
        config_id=config.id,
    )

    versions = version_crud.read_all()

    assert len(versions) == 1
    assert versions[0].version == 1


def test_read_all_versions_with_explicit_default_tag_allows_default_config(
    db: Session,
) -> None:
    """Test explicit default tag scope allows default config versions."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db,
        project_id=config.project_id,
        config_id=config.id,
        tag=ConfigTag.DEFAULT,
    )

    versions = version_crud.read_all()

    assert len(versions) == 1
    assert versions[0].version == 1


def test_read_all_versions_with_explicit_tag_allows_matching_config(
    db: Session,
) -> None:
    """Test explicit tag scope allows matching tagged config versions."""
    config = create_test_config(db, tag=ConfigTag.DEFAULT)
    version_crud = ConfigVersionCrud(
        session=db,
        project_id=config.project_id,
        config_id=config.id,
        tag=ConfigTag.DEFAULT,
    )

    versions = version_crud.read_all()

    assert len(versions) == 1
    assert versions[0].version == 1


class TestStripUnsupportedParams:
    """Coverage for `ConfigVersionCrud._strip_unsupported_params`.

    The method gates the temperature-pop on `is_reasoning_model`, which
    queries `model_config`. These tests mock that lookup so we can exercise
    every branch without seeding the model_config table.
    """

    def _crud(self) -> ConfigVersionCrud:
        instance = ConfigVersionCrud.__new__(ConfigVersionCrud)
        instance.session = MagicMock()
        return instance

    def test_strips_temperature_for_reasoning_model(self) -> None:
        """gpt-5 family: temperature must be removed from the merged blob."""
        crud = self._crud()
        merged = {
            "completion": {
                "provider": "openai",
                "type": "text",
                "params": {"model": "gpt-5", "temperature": 0.7},
            }
        }
        with patch("app.crud.config.version.is_reasoning_model", return_value=True):
            crud._strip_unsupported_params(merged)
        assert "temperature" not in merged["completion"]["params"]
        assert merged["completion"]["params"]["model"] == "gpt-5"

    def test_preserves_temperature_for_standard_model(self) -> None:
        """Standard chat model: temperature must remain in the merged blob."""
        crud = self._crud()
        merged = {
            "completion": {
                "provider": "openai",
                "type": "text",
                "params": {"model": "gpt-4o", "temperature": 0.7},
            }
        }
        with patch("app.crud.config.version.is_reasoning_model", return_value=False):
            crud._strip_unsupported_params(merged)
        assert merged["completion"]["params"]["temperature"] == 0.7

    def test_skips_native_provider_without_db_lookup(self) -> None:
        """Native provider configs bypass the kaapi param curation entirely."""
        crud = self._crud()
        merged = {
            "completion": {
                "provider": "openai-native",
                "type": "text",
                "params": {"model": "gpt-5", "temperature": 0.7},
            }
        }
        with patch("app.crud.config.version.is_reasoning_model") as mock_is_reasoning:
            crud._strip_unsupported_params(merged)
        # native should short-circuit before the is_reasoning_model call
        mock_is_reasoning.assert_not_called()
        assert merged["completion"]["params"]["temperature"] == 0.7

    def test_noop_when_model_missing(self) -> None:
        """No model field → no-op, no DB lookup, no mutation."""
        crud = self._crud()
        merged = {"completion": {"provider": "openai", "type": "text", "params": {}}}
        with patch("app.crud.config.version.is_reasoning_model") as mock_is_reasoning:
            crud._strip_unsupported_params(merged)
        mock_is_reasoning.assert_not_called()
        assert merged["completion"]["params"] == {}

    def test_does_not_mutate_shared_params_dict(self) -> None:
        """`_deep_merge` is shallow — if the merged blob and the prior
        version's blob share the same `params` dict object (because the
        caller's patch didn't touch params), stripping from merged must
        leave the prior blob's params untouched.
        """
        crud = self._crud()
        shared_params = {"model": "gpt-5", "temperature": 0.7}
        prior_blob = {
            "completion": {
                "provider": "openai",
                "type": "text",
                "params": shared_params,
            }
        }
        merged = {
            "completion": {
                "provider": "openai",
                "type": "text",
                "params": shared_params,  # same reference as prior_blob
            }
        }
        with patch("app.crud.config.version.is_reasoning_model", return_value=True):
            crud._strip_unsupported_params(merged)

        # merged has temperature stripped
        assert "temperature" not in merged["completion"]["params"]
        # prior_blob must NOT have been mutated through the shared reference
        assert prior_blob["completion"]["params"]["temperature"] == 0.7
        assert shared_params["temperature"] == 0.7


def test_create_version_concurrent_duplicate_propagates(
    db: Session, example_config_blob: ConfigBlob, monkeypatch
) -> None:
    """A commit-time unique violation reaches the central DB handler (409)."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )

    def _fail_commit() -> None:
        raise make_integrity_error("23505")

    monkeypatch.setattr(db, "commit", _fail_commit)

    with pytest.raises(IntegrityError):
        version_crud.create_or_raise(
            ConfigVersionUpdate(config_blob=example_config_blob.model_dump())
        )


def test_create_version_http_exception_propagates(
    db: Session, example_config_blob: ConfigBlob, monkeypatch
) -> None:
    """A typed HTTPException inside the write keeps its status, not a 500."""
    config = create_test_config(db)
    version_crud = ConfigVersionCrud(
        session=db, project_id=config.project_id, config_id=config.id
    )
    monkeypatch.setattr(
        version_crud,
        "_get_next_version",
        MagicMock(side_effect=HTTPException(status_code=503, detail="unavailable")),
    )

    with pytest.raises(HTTPException) as exc:
        version_crud.create_or_raise(
            ConfigVersionUpdate(config_blob=example_config_blob.model_dump())
        )

    assert exc.value.status_code == 503


class TestReadLatest:
    def test_returns_highest_version(self, db: Session) -> None:
        config = create_test_config(db)
        create_test_version(db, config_id=config.id, project_id=config.project_id)
        create_test_version(db, config_id=config.id, project_id=config.project_id)
        version_crud = ConfigVersionCrud(
            session=db, project_id=config.project_id, config_id=config.id
        )

        latest = version_crud.read_latest()

        assert latest is not None
        assert latest.version == 3

    def test_skips_soft_deleted_versions(self, db: Session) -> None:
        config = create_test_config(db)
        create_test_version(db, config_id=config.id, project_id=config.project_id)
        version_crud = ConfigVersionCrud(
            session=db, project_id=config.project_id, config_id=config.id
        )
        version_crud.delete_or_raise(2)

        latest = version_crud.read_latest()

        assert latest is not None
        assert latest.version == 1

    def test_returns_none_when_every_version_deleted(self, db: Session) -> None:
        config = create_test_config(db)
        version_crud = ConfigVersionCrud(
            session=db, project_id=config.project_id, config_id=config.id
        )
        version_crud.delete_or_raise(1)

        assert version_crud.read_latest() is None

    def test_config_in_other_project_raises_404(self, db: Session) -> None:
        config = create_test_config(db)
        other_project = create_test_project(db)
        # An explicit tag skips the constructor's lookup, so the scope check
        # inside read_latest is the one that has to reject the foreign config.
        version_crud = ConfigVersionCrud(
            session=db,
            project_id=other_project.id,
            config_id=config.id,
            tag=ConfigTag.DEFAULT,
        )

        with pytest.raises(HTTPException) as exc_info:
            version_crud.read_latest()

        assert exc_info.value.status_code == 404


def test_deep_merge_drops_nulls_inside_a_new_dict(db: Session) -> None:
    # An explicit tag skips the parent-config lookup; _deep_merge needs no rows.
    crud = ConfigVersionCrud(
        session=db, config_id=uuid4(), project_id=0, tag=ConfigTag.DEFAULT
    )

    merged = crud._deep_merge(
        {"params": {"model": "gpt-4o"}},
        {"params": {"metadata": {"obsolete": None, "topic": "school"}}},
    )

    assert merged == {"params": {"model": "gpt-4o", "metadata": {"topic": "school"}}}
