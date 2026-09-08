# QAgent

QAgent is a Python framework for building conversational agents and exposing them through an HTTP API.

## Quick start

### 1. Install

QAgent requires Python 3.12 or newer. From the repository root, create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

### 2. Create an agent folder

The following command creates a new agent in `check` without starting the server:

```powershell
.\.venv\Scripts\python.exe -m qagent.main --path .\check --create-only
```

It generates this structure:

```text
check/
|-- config/
|   |-- agent_settings.json
|   |-- dependency_format.json
|   `-- run_settings.json
|-- dependencies/
|   |-- event_listeners/
|   `-- tools/
`-- sessions/
```

### 3. Configure the model

Edit `check/config/agent_settings.json`. At minimum, give the agent a name, description, and a model supported by Pydantic AI:

```json
{
  "agent_name": "Quick Start Agent",
  "agent_description": "A helpful conversational assistant",
  "model_definitions": {
    "models": [
      {
        "provider": "openai",
        "name": "gpt-4o-mini"
      }
    ]
  }
}
```

Set the environment variable required by your chosen provider. For the example above:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
```

`model_definitions.models` is ordered. If you add more models, QAgent uses them as fallbacks.

### 4. Declare session dependencies (optional)

`check/config/dependency_format.json` defaults to an empty object:

```json
{}
```

To allow dependency values, add a dictionary of names and JSON Schema property definitions:

```json
{
  "customer_id": {
    "type": "string"
  },
  "plan": {
    "type": "string",
    "enum": ["free", "pro"]
  }
}
```

QAgent treats this as a JSON Schema Draft 2020-12 object and rejects undeclared properties. Declared properties are optional.

### 5. Start the server

Run this command from the repository root:

```powershell
.\.venv\Scripts\python.exe -m qagent.main --path .\check
```

The API starts at `http://localhost:5000`. Open `http://localhost:5000/docs` for the interactive API documentation.

### 6. Start a conversation

Create a session with `POST /session`. With no dependencies, the request body is:

```json
{}
```

The response contains the new session ID:

```json
{
  "session_id": "<session-id>"
}
```

Send a prompt with:

```text
POST /session/<session-id>/message?message=Hello
```

Message processing runs in the background. Read the conversation with:

```text
GET /session/<session-id>/conversation
```

Sessions are persisted as formatted JSON files under `check/sessions/`.

## API reference

The default base URL is `http://localhost:5000`. Requests and responses use JSON unless noted otherwise. FastAPI also publishes interactive OpenAPI documentation at `/docs` and `/redoc`.

### Create a session

```http
POST /session
Content-Type: application/json
```

The request body is an object containing the session dependencies allowed by `config/dependency_format.json`. Send `{}` when the agent has no dependencies.

Example request:

```json
{
  "customer_id": "customer-123",
  "plan": "pro"
}
```

Successful response — `201 Created`:

```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

The session is immediately persisted under `sessions/<session_id>.json`.

Errors:

| Status | Meaning |
| --- | --- |
| `400` | The dependencies failed Pydantic or JSON Schema validation. |
| `422` | FastAPI could not parse the request body. |

A `400` response has one of these forms:

```json
{
  "error": "Invalid dependencies",
  "details": "Additional properties are not allowed"
}
```

```json
{
  "error": "Invalid dependencies",
  "details": []
}
```

### Get the dependency schema

```http
GET /session/required_dependencies
```

Returns the complete runtime JSON Schema assembled from `dependency_format.json`.

Successful response — `200 OK`:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {
    "customer_id": {
      "type": "string"
    }
  },
  "additionalProperties": false
}
```

### Get a session

```http
GET /session/{session_id}
```

Path parameters:

| Name | Type | Description |
| --- | --- | --- |
| `session_id` | string | UUID returned when the session was created. |

Successful response — `200 OK`: the complete persisted session, including its ID, creation time, dependencies, settings, messages, tools, listeners, and state snapshots.

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "created_at": 1788062400.0,
  "tools": [],
  "messages": [],
  "agent_state": [],
  "listeners": [],
  "dependencies": {},
  "agent_settings": {},
  "run_settings": {}
}
```

The shortened objects above illustrate the response shape; actual settings and initial state contain their configured fields.

Errors:

| Status | Meaning |
| --- | --- |
| `400` | The persisted session is invalid. |
| `404` | The session does not exist. |

### Get conversation messages

```http
GET /session/{session_id}/conversation?index=0
```

Parameters:

| Name | Location | Type | Required | Description |
| --- | --- | --- | --- | --- |
| `session_id` | path | string | yes | Session UUID. |
| `index` | query | integer | no | First message to return; defaults to `0`. |

Successful response — `200 OK`:

```json
{
  "messages": [
    {
      "timestamp": "2026-08-30 12:00:00",
      "id": "b51de138-9b85-4c89-b922-df54ce58eb6e",
      "user_message": "Hello",
      "message_type": "user_message"
    }
  ],
  "index": 0
}
```

`index` in the response is the index of the latest message in the complete conversation. Use it to track progress when polling. If the requested index is negative or beyond the conversation, `messages` is empty and the current latest index is still returned.

A structurally invalid persisted session returns `400`. Message fields vary by `message_type`.

Agent setup and unexpected background failures are returned as JSON-safe message
summaries. They never include a raw Python exception object:

```json
{
  "timestamp": "2026-08-30 12:00:00",
  "id": "b51de138-9b85-4c89-b922-df54ce58eb6e",
  "error": {
    "error_type": "RuntimeError",
    "message": "Unable to construct agent"
  },
  "message_type": "pulling_agent_error_message"
}
```

| Message type | Meaning |
| --- | --- |
| `pulling_agent_error_message` | Constructing the model agent from the session state failed. The failure is handled and is not re-raised to the app boundary. |
| `general_error_message` | An unexpected exception reached the app's background-processing boundary. It has the same `error` summary shape shown above. |

Both error messages roll back model context to immediately before the latest
user message. The failed user turn and any partial responses from that turn
remain in the persisted conversation log but are excluded from subsequent
model requests.

### Get session state

```http
GET /session/{session_id}/state
```

Path parameters:

| Name | Type | Description |
| --- | --- | --- |
| `session_id` | string | UUID returned when the session was created. |

Successful response — `200 OK`:

```json
{
  "state": "waiting"
}
```

Possible state values:

| State | Meaning |
| --- | --- |
| `running` | The session is currently active. |
| `waiting` | The session exists and is not currently active. |
| `error` | The persisted session is invalid. |
| `none` | The session does not exist. |

### Send a message

```http
POST /session/{session_id}/message
```

Parameters:

| Name | Location | Type | Required | Description |
| --- | --- | --- | --- | --- |
| `session_id` | path | string | yes | Session UUID. |

The request body is a string containing the message to send.

```json
{
  "message": "Hello"
}
```

Successful response — `200 OK`:

```json
{
  "response": "Message sent"
}
```

This endpoint queues model processing and returns before the model run finishes. Poll the conversation endpoint to retrieve new messages.

Errors:

| Status | Meaning |
| --- | --- |
| `400` | The persisted session is invalid. |
| `404` | The session does not exist. |
| `409` | The session is already processing another message. |
| `422` | The required `message` query parameter is missing or invalid. |

### Delete a session

```http
DELETE /session/{session_id}
```

Successful response — `200 OK`:

```json
{
  "response": "Success"
}
```

Deletion waits for any active model run on that session to finish and then removes its JSON file.

Errors:

| Status | Meaning |
| --- | --- |
| `404` | The session does not exist. |

### Refresh session agent settings

```http
PATCH /sessions/agent_settings
```

Reloads `config/agent_settings.json`, applies the resulting settings to every
valid existing session, and immediately persists each updated session. Invalid
sessions are skipped. New sessions already read their settings directly from
the configuration file when they are created.

Successful response — `200 OK`:

```json
{
  "status": "OK"
}
```

This operation updates session-owned agent settings only. It does not reload
the dependency schema, tools, or event listeners; use `GET /config/refresh` for
those resources.

### Reload configuration

```http
GET /config/refresh
```

Reloads the dependency format, event listeners, and tools without restarting the server. Existing sessions are revalidated against the new dependency schema.

Successful response — `200 OK`:

```json
{
  "message": "Config refreshed"
}
```

Failure response — `500 Internal Server Error`:

```json
{
  "error": "<error description>"
}
```

The refresh is transactional for the active dependency format, listeners, and tools: if loading or validation fails, the previous runtime configuration remains active.

## Command-line reference

```text
python -m qagent.main --path PATH [--create-only]
```

| Option | Short form | Required | Description |
| --- | --- | --- | --- |
| `--path PATH` | `-p PATH` | yes | Agent folder to create or load. Relative paths resolve from the current directory. |
| `--create-only` | `-c` | no | Create missing folders and default configuration, then exit without starting the API. |
