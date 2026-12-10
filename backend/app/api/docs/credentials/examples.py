"""Request-body examples for the Credentials routes.


"""

from app.api.openapi_docs import Examples

CREDENTIALS_CREATE_EXAMPLES: Examples = {
    "basic": (
        "Store OpenAI and Langfuse credentials",
        {
            "is_active": True,
            "credential": {
                "openai": {"api_key": "sk-proj-xxxxxxxx"},
                "langfuse": {
                    "public_key": "pk-lf-xxxxxxxx",
                    "secret_key": "sk-lf-xxxxxxxx",
                    "host": "https://cloud.langfuse.com",
                },
            },
        },
    ),
    "google_gcp_platform": (
        "Google GCP on the platform service account (bills this GCP project)",
        {
            "is_active": True,
            "credential": {"google-gcp": {"project_id": "kaapi-client-acme"}},
        },
    ),
    "google_gcp_api_key": (
        "Google GCP with your own Vertex express API key (bills the key's project)",
        {
            "is_active": True,
            "credential": {"google-gcp": {"api_key": "AQ.xxxxxxxx"}},
        },
    ),
    "google_gcp_byo": (
        "Google GCP with your own service account and bucket",
        {
            "is_active": True,
            "credential": {
                "google-gcp": {
                    "project_id": "acme-gcp-project",
                    "location": "us-central1",
                    "gcs_bucket": "acme-kaapi-bucket",
                    "sa_key": {
                        "type": "service_account",
                        "project_id": "acme-gcp-project",
                        "private_key_id": "xxxxxxxx",
                        "private_key": "-----BEGIN PRIVATE KEY-----\nxxxxxxxx\n-----END PRIVATE KEY-----\n",
                        "client_email": "kaapi@acme-gcp-project.iam.gserviceaccount.com",
                    },
                }
            },
        },
    ),
}

CREDENTIALS_UPDATE_EXAMPLES: Examples = {
    "basic": (
        "Update the OpenAI credential",
        {
            "provider": "openai",
            "credential": {"api_key": "sk-proj-xxxxxxxx"},
            "is_active": True,
        },
    ),
}
