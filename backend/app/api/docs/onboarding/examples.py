"""Request-body examples for the Onboarding routes.


"""

from app.api.openapi_docs import Examples

ONBOARDING_CREATE_EXAMPLES: Examples = {
    "basic": (
        "Onboard an organization, project and user",
        {
            "organization_name": "Acme Health Foundation",
            "project_name": "WhatsApp Helpline Bot",
            "email": "jane.doe@example.com",
            "password": "ChangeMe123!",
            "user_name": "Jane Doe",
            "credentials": [
                {"openai": {"api_key": "sk-proj-xxxxxxxx"}},
                {
                    "google-gcp": {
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
            ],
        },
    ),
}
