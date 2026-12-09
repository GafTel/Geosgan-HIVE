# M8 scoped local memory API

Install the API extra and set a random operator token in
`HIVE_API_OPERATOR_TOKEN`. Set a separate random client token in
`HIVE_API_CLIENT_TOKEN` for conversation messages and ordinary scoped changes.
Run `geosgan-hive --serve --enable-memory`. The built-in profile uses the
existing zero-cost gate and localhost Ollama. The listener binds to
`127.0.0.1:8377` by default. Generate distinct tokens locally with
`python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Send tokens in the Authorization header. Avoid URLs and logs.

Optional flags `--enable-consolidation` and `--enable-sensitive-notes`
enable the corresponding M6 and M7 actions. Both require `--enable-memory`.
Only an operator can import or consolidate. Client project and memory
visibility follows the repository policy. The API applies existing body,
authentication, origin, rate and response controls. User data and credentials
are not echoed in error payloads.

| Route | Operations |
| --- | --- |
| `/v1/projects` | List and create projects. Fetch an authorized project by ID. |
| `/v1/conversations` | List and create conversations. Fetch paginated message history and append idempotent user messages through `/{id}/messages`. |
| `/v1/memories` | List, add, get and edit records. Search with `/search` and use `/{id}/transition` for archive, forget or delete. |
| `/v1/memories/export`, `/v1/memories/import` | Scoped JSON export and operator import. Existing body limits still apply. |
| `/v1/memories/consolidation/*` | Operator preview and application of an exact reviewed proposal. |
| `/v1/memories/sensitive` | Consent-gated creation and explicit owner access by ID. |

New memory, project and conversation ownership is bound to the configured
credential slot. Rotating a token in the same slot preserves ownership.
Assigning a slot to a different person grants that slot's prior role and
data access, so provision a distinct slot for each principal. Legacy v0.9 run
ownership remains token-digest-bound.

When memory is enabled, the active conversation owner can send
`POST /v1/conversations/{conversation_id}/turns` with
`{"message":{"content":"..."}, "idempotency_key":"..."}`. The API returns
HTTP 202 and a run ID. Use `GET /v1/runs/{run_id}` for progress and
`GET /v1/conversations/{conversation_id}/messages` for the stored result.
The browser workspace exposes this operation as **Run turn**. **Add note**
stores a message without model execution.

The supervisor receives bounded, framed history from before the new message.
Specialists receive the normal collaboration transcript. A supervisor can
still relay information in its own output, so this is not a data-loss
prevention boundary. The turn uses the existing model policy and lease
checks. Sending the same key and payload with the same credential returns
the original run ID. A changed payload with that key is rejected. Stored
assistant replies are lease-fenced and saved before the run reports success.
Interrupted turns lack a resumable execution transcript. Review the saved
history and run state before submitting a fresh turn. Project memory
retrieval is separate from this endpoint.
