# Domain Map

Entities and their edges. Use for **blast-radius** analysis (procedure at bottom).

Edges are generated from `foreign_key=` declarations in `backend/app/models/`; edges with no FK are marked `(logical)`.

## Tenancy spine

Every multi-tenant table carries `organization_id` + `project_id`.

```
Organization ─< Project ─< (almost everything below)
User ─< UserProject >─ Project        # membership + role
APIKey → Organization, Project, User  # programmatic access
```

## Entities and edges

| Entity (table) | Model file | Belongs to / references | Consumed by |
|---|---|---|---|
| Organization | organization.py | — | Project, APIKey, Credential, FeatureFlag, and every tenant-scoped table |
| Project | project.py | Organization | nearly all tables; unit of permissioning |
| User | user.py | — | UserProject, APIKey, Notification |
| APIKey | api_key.py | Organization, Project, User | auth dependency on every API route (logical) |
| Credential | credentials.py | Organization, Project | provider clients: OpenAI/Gemini/Anthropic calls (logical); bucket providers (`google-gcp` → GCS signing, logical) |
| Config | config/config.py | Project | ConfigVersion; LLM call path (`DEFAULT` tag); Decision call path (`DECISION` tag, `POST /decisions/call`); ChatbotFlowVersion agent nodes (`data.config_id`, logical); Assessment; EvaluationRun (`config_id`) |
| ConfigVersion | config/version.py | Config | resolved by `LLMCallConfig` saved references and chatbot flow agent nodes (`data.config_id`/`data.config_version`, pinned at publish, logical) |
| LlmCall | llm/request.py | Job, LlmChain, Org, Project | Langfuse traces (logical); analytics |
| LlmChain | llm/request.py | Org, Project | LlmCall |
| Job | job.py | Project | LlmCall; Assessment (RESPONSE method); Celery job execution (logical); evaluation prompt improvement (`JobType.PROMPT_IMPROVEMENT`, logical); Decision calls (`JobType.DECISION`, logical) |
| BatchJob | batch_job.py | Org, Project | EvaluationRun, Assessment; batch polling cron (logical) |
| EvaluationDataset | evaluation.py | Org, Project, Language | EvaluationRun, STTSample (via stt_evaluation) |
| AssessmentSubmission | assessment/submission.py | Org, Project | Assessment (`submission_id`); assessment BATCH `submission_doc_id` requests (logical) |
| EvaluationRun | evaluation.py | Dataset, Config, BatchJob, Org, Project, Language | STTResult, TTSResult; Langfuse scores (logical); console UI (logical) |
| EvaluationIterationRun | evaluation_iteration.py | Dataset, Config, Org, Project | EvaluationRun, Job (referenced only inside the LangGraph checkpoint state, not FK columns on this table, logical); callback_url caller (logical) |
| STTSample / STTResult | stt_evaluation.py | Dataset, Run, File, Language | human annotation UI (logical) |
| TTSResult | tts_evaluation.py | Run, Org, Project | human annotation UI (logical) |
| Assessment / AssessmentRun | assessment.py | Config, AssessmentSubmission, BatchJob, Job, Org, Project | console UI (logical); webhook consumers (logical) |
| Document | document.py | Project, Document (parent) | DocumentCollection, DocTransformationJob, FineTuning, ModelEvaluation |
| Collection | collection.py | Project | DocumentCollection, CollectionJob; provider vector stores (logical); rag chatbot turns search OpenAI collections by `knowledge_base_id` from the config (logical) |
| DocumentCollection | document_collection.py | Document, Collection | RAG lookups (logical) |
| CollectionJob | collection_job.py | Collection, Project | async collection create/delete (logical) |
| DocTransformationJob | doc_transformation_job.py | Document | doctransform service (logical) |
| File | file.py | Org, Project | STT samples; object storage keys (logical) |
| FineTuning | fine_tuning.py | Document, Org, Project | ModelEvaluation |
| ModelEvaluation | model_evaluation.py | FineTuning, Document, Org, Project | console UI (logical) |
| Assistant | assistants.py | Org, Project | OpenAI assistants API (logical) |
| OpenAIConversation | openai_conversation.py | Org, Project | response service (logical) |
| OpenAIThread | threads.py | — | thread results read path (logical) |
| Language | language.py (`global.languages`) | — | EvaluationDataset, EvaluationRun, STT |
| FeatureFlag | feature_flag.py | Org, Project | route gating (logical) |
| Notification | notification.py | Project, User | notification service |
| WebhookLog | webhook_log.py | Org, Project (both nullable, CASCADE) | written by `send_callback`; `resource_type` + `resource_id` point logically at any callback-emitting resource (llm_call, jobs, evaluations, assessments, chatbot sessions) |
| Chatbot | chatbot.py | Org, Project | ChatbotFlowVersion, ChatbotSession; soft-deleted (`deleted_at`) because sessions reference it |
| ChatbotFlowVersion | chatbot.py | Chatbot (CASCADE) | ChatbotSession (`flow_version_id`, RESTRICT); React Flow editor in kaapi-frontend (logical); Config/ConfigVersion via node `data` (logical) |
| ChatbotSession | chatbot.py | Chatbot (RESTRICT), ChatbotFlowVersion (RESTRICT) | ChatbotSessionMessage; Celery turn worker; caller webhook (logical) |
| ChatbotSessionMessage | chatbot.py | ChatbotSession (CASCADE) | turn history for the coordinator, onboarding and rag agents (logical) |

## External consumers (always check in blast radius)

- **Langfuse** — every LLM call and evaluation run writes traces/scores. A change to run scoring or trace shape ripples here.
- **kaapi-frontend console** — reads run results, annotation queues, config CRUD. A response-shape change ripples here.
- **Provider Batch APIs** (OpenAI, Gemini, Anthropic in `core/batch/`) — eval/assessment payload shape changes ripple here.
- **kaapi-guardrails service** — `/llm/call`, `/llm/chain` **and fast evaluation runs** call it inline (`services/llm/guardrails.py`). A validator or ban-list change therefore moves eval scores, not just live traffic; see [modules/guardrails.md](modules/guardrails.md).
- **Object storage** (`core/cloud/storage.py` S3; `services/buckets/` GCS signed URLs) — files, dataset artifacts, gs:// attachments.

## Blast-radius procedure

1. Name the primary entity(ies) the feature changes, in this file's vocabulary.
2. Collect 1-hop and 2-hop `consumed by` surfaces (tables AND logical/external consumers).
3. For every surface the spec does not address: ask the user — in scope / deferred / out of scope. Never silently include or exclude.
4. Record the decisions in the SRD (Assumptions out-of-scope bullets or a small table).
