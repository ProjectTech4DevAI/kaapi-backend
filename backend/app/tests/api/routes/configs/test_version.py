from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.core.config import settings
from app.models import ConfigBlob
from app.models.config.config import ConfigTag
from app.models.llm.request import NativeCompletionConfig
from app.tests.utils.auth import TestAuthContext
from app.models.config.assessment_blob import AssessmentConfigBlob
from app.models.config.config import ConfigTag
from app.tests.api.routes.configs.test_config import _ASSESSMENT, _PRE_FILTERS
from app.tests.utils.test_data import (
    build_decision_config_blob,
    create_test_config,
    create_test_project,
    create_test_version,
    OPENAI_DEFAULT_MODEL,
    OPENAI_NON_REASONING_MODEL,
)


def test_create_version_success(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test creating a new version with partial config update."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="test-config",
    )

    # Only send the fields we want to update (partial update)
    version_data = {
        "config_blob": {
            "completion": {
                "params": {
                    "model": OPENAI_DEFAULT_MODEL,
                    "temperature": 0.9,
                    "max_tokens": 3000,
                },
            }
        },
        "commit_message": "Updated model to gpt-4o-mini",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 201
    data = response.json()
    assert data["success"] is True
    assert "data" in data
    assert (
        data["data"]["version"] == 2
    )  # First version created with config, this is second
    assert data["data"]["commit_message"] == version_data["commit_message"]
    assert data["data"]["config_id"] == str(config.id)

    # Verify params were updated
    config_blob = data["data"]["config_blob"]
    assert config_blob["completion"]["params"]["model"] == OPENAI_DEFAULT_MODEL
    assert config_blob["completion"]["params"]["temperature"] == 0.9

    # Verify type was inherited from existing config
    assert config_blob["completion"]["type"] == "text"


def test_create_version_nonexistent_config(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test creating a version for a non-existent config returns 404."""
    fake_uuid = uuid4()
    version_data = {
        "config_blob": {
            "completion": {
                "provider": "openai",
                "params": {"model": OPENAI_DEFAULT_MODEL},
            }
        },
        "commit_message": "Test",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{fake_uuid}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 404


def test_create_version_different_project_fails(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that creating a version for a config in a different project fails."""
    other_project = create_test_project(db)
    config = create_test_config(
        db=db,
        project_id=other_project.id,
        name="other-project-config",
    )

    version_data = {
        "config_blob": {
            "completion": {
                "provider": "openai",
                "params": {"model": OPENAI_DEFAULT_MODEL},
            }
        },
        "commit_message": "Should fail",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 404


def test_create_version_auto_increments(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that version numbers are automatically incremented."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="test-config",
    )

    # Create multiple versions and verify they increment
    for i in range(2, 5):
        version_data = {
            "config_blob": {
                "completion": {
                    "provider": "openai",
                    "params": {"model": OPENAI_DEFAULT_MODEL},
                }
            },
            "commit_message": f"Version 4o",
        }

        response = client.post(
            f"{settings.API_V1_STR}/configs/{config.id}/versions",
            headers={"X-API-KEY": user_api_key.key},
            json=version_data,
        )
        assert response.status_code == 201
        data = response.json()
        assert data["data"]["version"] == i


def test_list_versions(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test listing all versions for a config."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="test-config",
    )

    # Create additional versions
    for i in range(3):
        create_test_version(
            db=db,
            config_id=config.id,
            project_id=user_api_key.project_id,
            commit_message=f"Version {i + 2}",
        )

    response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert isinstance(data["data"], list)
    assert len(data["data"]) == 4  # 1 initial + 3 created

    # Verify versions are ordered by version number descending
    versions = data["data"]
    for i in range(len(versions) - 1):
        assert versions[i]["version"] > versions[i + 1]["version"]


def test_list_versions_with_pagination(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test listing versions with pagination parameters."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="test-config",
    )

    for i in range(5):
        create_test_version(
            db=db,
            config_id=config.id,
            project_id=user_api_key.project_id,
        )

    response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        params={"skip": 0, "limit": 3},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert len(data["data"]) == 3

    response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        params={"skip": 3, "limit": 3},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert len(data["data"]) == 3


def test_list_versions_nonexistent_config(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test listing versions for a non-existent config returns 404."""
    fake_uuid = uuid4()

    response = client.get(
        f"{settings.API_V1_STR}/configs/{fake_uuid}/versions",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 404


def test_list_versions_different_project_fails(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that listing versions for a config in a different project fails."""
    other_project = create_test_project(db)
    config = create_test_config(
        db=db,
        project_id=other_project.id,
        name="other-project-config",
    )

    response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 404


def test_list_versions_with_explicit_default_tag_allows_implicit_default_config(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test explicit default tag scope allows configs created without an explicit tag."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="implicit-default-version-config",
    )

    response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        params={"tag": ConfigTag.DEFAULT.value},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert len(data["data"]) == 1
    assert data["data"][0]["version"] == 1


def test_list_versions_with_explicit_default_tag_allows_default_config(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test explicit tag query allows version listing for matching tagged config."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="default-version-config",
        tag=ConfigTag.DEFAULT,
    )

    response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        params={"tag": ConfigTag.DEFAULT.value},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert len(data["data"]) == 1
    assert data["data"][0]["version"] == 1


def test_get_version_by_number(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test retrieving a specific version by version number."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="test-config",
    )

    version = create_test_version(
        db=db,
        config_id=config.id,
        project_id=user_api_key.project_id,
        config_blob=ConfigBlob(
            completion=NativeCompletionConfig(
                provider="openai-native",
                type="text",
                params={"model": OPENAI_DEFAULT_MODEL, "temperature": 0.5},
            )
        ),
        commit_message="Updated config",
    )

    response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions/{version.version}",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["version"] == version.version
    assert data["data"]["config_blob"] == version.config_blob
    assert data["data"]["commit_message"] == version.commit_message
    assert data["data"]["config_id"] == str(config.id)


def test_get_version_nonexistent(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test retrieving a non-existent version returns 404."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="test-config",
    )

    response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions/999",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 404


def test_get_version_from_different_project_fails(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that users cannot access versions from configs in other projects."""
    other_project = create_test_project(db)
    config = create_test_config(
        db=db,
        project_id=other_project.id,
        name="other-project-config",
    )

    response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions/1",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 404


def test_delete_version(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test deleting a version (soft delete)."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="test-config",
    )

    version = create_test_version(
        db=db,
        config_id=config.id,
        project_id=user_api_key.project_id,
    )

    response = client.delete(
        f"{settings.API_V1_STR}/configs/{config.id}/versions/{version.version}",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "deleted successfully" in data["data"]["message"].lower()

    get_response = client.get(
        f"{settings.API_V1_STR}/configs/{config.id}/versions/{version.version}",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert get_response.status_code == 404


def test_delete_version_nonexistent(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test deleting a non-existent version returns 404."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="test-config",
    )

    response = client.delete(
        f"{settings.API_V1_STR}/configs/{config.id}/versions/999",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 404


def test_delete_version_from_different_project_fails(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that users cannot delete versions from configs in other projects."""
    other_project = create_test_project(db)
    config = create_test_config(
        db=db,
        project_id=other_project.id,
        name="other-project-config",
    )

    # Try to delete the initial version
    response = client.delete(
        f"{settings.API_V1_STR}/configs/{config.id}/versions/1",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 404


def test_versions_isolated_by_project(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that versions are properly isolated between projects."""
    # Create config in user's project with additional versions
    user_config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="user-config",
    )
    for i in range(2):
        create_test_version(
            db=db,
            config_id=user_config.id,
            project_id=user_api_key.project_id,
        )

    # Create config in different project with versions
    other_project = create_test_project(db)
    other_config = create_test_config(
        db=db,
        project_id=other_project.id,
        name="other-config",
    )
    for i in range(3):
        create_test_version(
            db=db,
            config_id=other_config.id,
            project_id=other_project.id,
        )

    # User should only see versions from their project's config
    response = client.get(
        f"{settings.API_V1_STR}/configs/{user_config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["data"]) == 3  # 1 initial + 2 created

    # User should NOT be able to access other project's versions
    response = client.get(
        f"{settings.API_V1_STR}/configs/{other_config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
    )
    assert response.status_code == 404


def test_create_version_cannot_change_type_from_text_to_stt(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that config type cannot be changed from 'text' to 'stt' in a new version."""
    from app.models.llm.request import TextLLMParams, build_kaapi_completion_config

    # Create initial config with type='text'
    config_blob = ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="openai",
            type="text",
            params={"model": OPENAI_DEFAULT_MODEL, "temperature": 0.7},
        )
    )
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="text-config",
        config_blob=config_blob,
    )

    # Try to create a new version with type='stt'
    version_data = {
        "config_blob": {
            "completion": {
                "provider": "openai",
                "type": "stt",
                "params": {
                    "model": "whisper-1",
                    "instructions": "Transcribe audio",
                    "temperature": 0.2,
                },
            }
        },
        "commit_message": "Attempting to change type to stt",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 400
    error_detail = response.json().get("error", "")
    assert "cannot change config type" in error_detail.lower()
    assert "text" in error_detail
    assert "stt" in error_detail


def test_create_version_same_type_succeeds(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that creating a new version with the same type succeeds."""
    from app.models.llm.request import build_kaapi_completion_config

    # Create initial config with type='text'
    config_blob = ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="openai",
            type="text",
            params={
                "model": OPENAI_DEFAULT_MODEL,
                "temperature": 0.7,
            },
        )
    )
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="text-config",
        config_blob=config_blob,
    )

    # Create a new version with the same type='text'
    version_data = {
        "config_blob": {
            "completion": {
                "provider": "openai",
                "type": "text",
                "params": {
                    "model": OPENAI_DEFAULT_MODEL,
                    "temperature": 0.9,
                },
            }
        },
        "commit_message": "Updated to gpt-4o-mini with same type",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 201
    data = response.json()
    assert data["success"] is True
    assert data["data"]["version"] == 2
    assert data["data"]["config_blob"]["completion"]["type"] == "text"


def test_create_version_partial_update_params_only(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test partial update - only updating params, inheriting provider and type."""
    from app.models.llm.request import build_kaapi_completion_config

    # Create initial config
    config_blob = ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="openai",
            type="text",
            params={
                "model": OPENAI_NON_REASONING_MODEL,
                "temperature": 0.7,
            },
        )
    )
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="partial-update-test",
        config_blob=config_blob,
    )

    # Only send params update - provider and type will be inherited
    version_data = {
        "config_blob": {
            "completion": {
                "params": {
                    "model": OPENAI_NON_REASONING_MODEL,
                    "temperature": 0.9,
                },
            }
        },
        "commit_message": "Only updating model and temperature",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 201
    data = response.json()
    assert data["success"] is True
    assert data["data"]["version"] == 2

    config_blob_result = data["data"]["config_blob"]
    # Provider and type should be inherited
    assert config_blob_result["completion"]["provider"] == "openai"
    assert config_blob_result["completion"]["type"] == "text"
    # Params should be updated
    assert (
        config_blob_result["completion"]["params"]["model"]
        == OPENAI_NON_REASONING_MODEL
    )
    assert config_blob_result["completion"]["params"]["temperature"] == 0.9


def test_create_version_cannot_change_type_from_stt_to_tts(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that config type cannot be changed from 'stt' to 'tts' in a new version."""
    from app.models.llm.request import build_kaapi_completion_config

    config_blob = ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="google",
            type="stt",
            params={"model": "gemini-2.5-pro"},
        )
    )
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="google-stt-config",
        config_blob=config_blob,
    )

    version_data = {
        "config_blob": {
            "completion": {
                "provider": "google",
                "type": "tts",
                "params": {"model": "gemini-2.5-flash-preview-tts", "voice": "Kore"},
            }
        },
        "commit_message": "Attempting to change type from stt to tts",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 400
    error_detail = response.json().get("error", "")
    assert "cannot change config type" in error_detail.lower()
    assert "stt" in error_detail
    assert "tts" in error_detail


def test_create_version_cannot_change_type_from_tts_to_text(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test that config type cannot be changed from 'tts' to 'text' in a new version."""
    from app.models.llm.request import build_kaapi_completion_config

    config_blob = ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="google",
            type="tts",
            params={"model": "gemini-2.5-flash-preview-tts", "voice": "Kore"},
        )
    )
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="google-tts-config",
        config_blob=config_blob,
    )

    version_data = {
        "config_blob": {
            "completion": {
                "provider": "openai",
                "type": "text",
                "params": {"model": OPENAI_DEFAULT_MODEL, "temperature": 0.7},
            }
        },
        "commit_message": "Attempting to change type from tts to text",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 400
    error_detail = response.json().get("error", "")
    assert "cannot change config type" in error_detail.lower()
    assert "tts" in error_detail
    assert "text" in error_detail


def test_create_version_with_kaapi_stt_provider_success(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test creating a new STT version with tweaked params succeeds."""
    from app.models.llm.request import build_kaapi_completion_config

    config_blob = ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="google",
            type="stt",
            params={"model": "gemini-2.5-pro"},
        )
    )
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="google-stt-version-config",
        config_blob=config_blob,
    )

    version_data = {
        "config_blob": {
            "completion": {
                "provider": "google",
                "type": "stt",
                "params": {"model": "gemini-2.5-pro", "temperature": 0.3},
            }
        },
        "commit_message": "Tweak temperature for STT",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 201
    data = response.json()
    assert data["success"] is True
    assert data["data"]["version"] == 2
    assert data["data"]["config_blob"]["completion"]["type"] == "stt"
    assert data["data"]["config_blob"]["completion"]["provider"] == "google"


def test_create_version_with_kaapi_tts_provider_success(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test creating a new TTS version switching model and voice succeeds."""
    from app.models.llm.request import build_kaapi_completion_config

    config_blob = ConfigBlob(
        completion=build_kaapi_completion_config(
            provider="google",
            type="tts",
            params={"model": "gemini-2.5-flash-preview-tts", "voice": "Kore"},
        )
    )
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="google-tts-version-config",
        config_blob=config_blob,
    )

    version_data = {
        "config_blob": {
            "completion": {
                "provider": "google",
                "type": "tts",
                "params": {"model": "gemini-2.5-pro-preview-tts", "voice": "Orus"},
            }
        },
        "commit_message": "Switch to pro TTS model with Orus voice",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json=version_data,
    )
    assert response.status_code == 201
    data = response.json()
    assert data["success"] is True
    assert data["data"]["version"] == 2
    assert data["data"]["config_blob"]["completion"]["type"] == "tts"
    assert (
        data["data"]["config_blob"]["completion"]["params"]["model"]
        == "gemini-2.5-pro-preview-tts"
    )
    assert data["data"]["config_blob"]["completion"]["params"]["voice"] == "Orus"


def test_create_config_with_kaapi_provider_success(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
) -> None:
    """Test creating a config with Kaapi provider (openai) works correctly."""
    config_data = {
        "name": "kaapi-text-config",
        "description": "A Kaapi configuration for text completion",
        "config_blob": {
            "completion": {
                "provider": "openai",
                "type": "text",
                "params": {
                    "model": OPENAI_DEFAULT_MODEL,
                    "temperature": 0.7,
                },
            }
        },
        "commit_message": "Initial Kaapi configuration",
    }

    response = client.post(
        f"{settings.API_V1_STR}/configs",
        headers={"X-API-KEY": user_api_key.key},
        json=config_data,
    )
    assert response.status_code == 201
    data = response.json()
    assert data["success"] is True
    assert data["data"]["name"] == config_data["name"]
    assert data["data"]["version"]["config_blob"]["completion"]["provider"] == "openai"
    assert data["data"]["version"]["config_blob"]["completion"]["type"] == "text"


@pytest.mark.parametrize(
    ("stages", "expected_status"),
    [
        ({"pre_filters": _PRE_FILTERS}, 201),
        ({}, 422),
    ],
    ids=["pre_filter_only", "neither"],
)
def test_create_assessment_version_needs_a_stage(
    db: Session,
    client: TestClient,
    user_api_key: TestAuthContext,
    stages: dict,
    expected_status: int,
) -> None:
    """A new ASSESSMENT version is held to the same at-least-one-stage rule as create."""
    config = create_test_config(
        db=db,
        project_id=user_api_key.project_id,
        name="assessment-config",
        config_blob=AssessmentConfigBlob.model_validate(
            {"input_schema": {"q": {"type": "text"}}, "assessment": _ASSESSMENT}
        ),
        tag=ConfigTag.ASSESSMENT,
    )

    response = client.post(
        f"{settings.API_V1_STR}/configs/{config.id}/versions",
        headers={"X-API-KEY": user_api_key.key},
        json={"config_blob": {"input_schema": {"q": {"type": "text"}}, **stages}},
    )

    assert response.status_code == expected_status, response.text
    if expected_status == 201:
        assert response.json()["data"]["config_blob"]["assessment"] is None


class TestDecisionConfigVersions:
    @pytest.fixture
    def decision_config(self, db: Session, user_api_key: TestAuthContext):
        return create_test_config(
            db,
            project_id=user_api_key.project_id,
            config_blob=build_decision_config_blob(),
            tag=ConfigTag.DECISION,
        )

    @pytest.fixture
    def noul_config(self, db: Session, user_api_key: TestAuthContext):
        return create_test_config(
            db,
            project_id=user_api_key.project_id,
            config_blob=build_decision_config_blob(
                provider="google-aistudio",
                model="gemini-decision-1",
                decision_type="noul",
            ),
            tag=ConfigTag.DECISION,
        )

    def _new_version(
        self, client: TestClient, user_api_key: TestAuthContext, config_id, params: dict
    ):
        return client.post(
            f"{settings.API_V1_STR}/configs/{config_id}/versions",
            headers={"X-API-KEY": user_api_key.key},
            json={
                "config_blob": {"completion": {"params": params}},
                "commit_message": "Edit choices",
            },
        )

    def _choices(self, response) -> dict[str, str]:
        assert response.status_code == 201, response.text
        return response.json()["data"]["config_blob"]["completion"]["params"]["choices"]

    def test_map_patch_adds_a_choice(self, client, user_api_key, decision_config):
        response = self._new_version(
            client,
            user_api_key,
            decision_config.id,
            {"choices": {"group discussion": "Students talking in small groups."}},
        )

        assert set(self._choices(response)) == {
            "watching video",
            "students working",
            "uncertain",
            "group discussion",
        }

    def test_null_deletes_a_choice(self, client, user_api_key, decision_config):
        response = self._new_version(
            client, user_api_key, decision_config.id, {"choices": {"uncertain": None}}
        )

        assert set(self._choices(response)) == {"watching video", "students working"}

    def test_list_replaces_all_choices(self, client, user_api_key, decision_config):
        response = self._new_version(
            client,
            user_api_key,
            decision_config.id,
            {
                "choices": [
                    {"value": "indoor", "description": "Inside a classroom."},
                    {"value": "outdoor", "description": "On the playground."},
                ]
            },
        )

        assert self._choices(response) == {
            "indoor": "Inside a classroom.",
            "outdoor": "On the playground.",
        }

    def test_decision_type_cannot_change(self, client, user_api_key, decision_config):
        response = self._new_version(
            client, user_api_key, decision_config.id, {"decision_type": "noul"}
        )

        assert response.status_code == 400
        assert "decision_type" in response.json()["error"]

    @pytest.mark.parametrize(
        "choices",
        [{"no": None}, {"maybe": "Unsure."}],
        ids=["delete_one_label", "add_third_label"],
    )
    def test_noul_needs_exactly_two_choices(
        self, client, user_api_key, noul_config, choices: dict
    ):
        response = self._new_version(
            client, user_api_key, noul_config.id, {"choices": choices}
        )

        assert response.status_code == 422
