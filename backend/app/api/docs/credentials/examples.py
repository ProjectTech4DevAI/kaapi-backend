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
    "google_gcp": (
        "Google GCP with your service account and bucket (project_id optional; location is a GCP region, default global)",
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
