# Security

How the assistant decides **who** is asking, **what** they may see and do, and **how much** they
may ask. Guardrails against prompt injection and hallucinated citations are covered in the
guardrails section (added with the security step).

## Overview

Every chat request passes these checks, in order, **before** any answer starts streaming
(once a stream has started, the HTTP status can no longer change):

| # | Check | Fails with | Code |
|---|---|---|---|
| 1 | Signed in: valid, unexpired login token | `401` | [dependencies.py](../app/api/dependencies.py), [security.py](../app/auth/security.py) |
| 2 | Allowed: the role may use this endpoint (admin endpoints) | `403` | `require_role` in [dependencies.py](../app/api/dependencies.py) |
| 3 | Under the rate limit: the user's token bucket is not empty | `429` + `Retry-After` | [rate_limit.py](../app/core/rate_limit.py) |
| 4 | Valid request: message length, no unknown fields, safe session ID | `422` | [schemas.py](../app/api/schemas.py) |
| 5 | Assistant available | `503` | `get_agent_graph` |

Then, **inside** the agents:

| Check | Where |
|---|---|
| The role may use the tool | `authorize_tool_call` in [registry.py](../app/tools/registry.py), at the start of every tool |
| Search covers only the document collections the role may read | [rbac.py](../app/auth/rbac.py), used by [hybrid.py](../app/retrieval/hybrid.py) |

Every error has the same shape, `{"error": {"code", "message", "request_id"}}`, with a message
that is safe to show and never contains internal details.

## Authentication: who is asking

The brief allows hardcoded users (Option A). There are three demo users, one per role
([users.py](../app/auth/users.py)):

| User ID | Password | Role |
|---|---|---|
| `viewer.demo` | `Viewer#2026` | viewer |
| `analyst.demo` | `Analyst#2026` | analyst |
| `admin.demo` | `Admin#2026` | administrator |

### Passwords

Only password **hashes** are stored, made with **scrypt** from Python's standard library
([passwords.py](../app/auth/passwords.py)):

- a random **salt** per password, so equal passwords have different hashes and precomputed
  tables of common passwords do not help;
- scrypt is **slow and memory-hungry on purpose** (about 50 ms and 16 MB per check): fast enough
  for one sign-in, far too slow for guessing millions of passwords from a stolen hash;
- comparison in **constant time**, so response timing does not reveal partial matches;
- an unknown user ID is checked against a dummy hash, so it takes as long as a wrong password,
  and both get the same message, `Wrong user ID or password.` Neither timing nor wording
  reveals which user IDs exist;
- passwords are limited to 128 characters, so nobody can send a huge one to slow down the server.

### Login tokens (JWT)

`POST /auth/login` returns a **JWT** signed with `JWT_SECRET` (HS256), valid for
`JWT_EXPIRE_MINUTES` (60). Clients send it on every request as `Authorization: Bearer <token>`
([security.py](../app/auth/security.py)).

| Protection | How |
|---|---|
| Nobody can change a token, e.g. turn `viewer` into `administrator` | The signature no longer matches and the token is rejected |
| No `alg: none` or algorithm-swap attacks | Only the configured algorithm is accepted |
| Stolen tokens stop working | Tokens expire after 60 minutes |
| Tokens from another system are not accepted | Issuer (`iss`) is checked; `sub`, `exp`, `iat`, `iss` are required |
| Role changes apply at once | The role is read from the user directory on **every** request, not from the token. The token proves who you are; the server decides what you may do |
| Weak secret in production | The app refuses to start with `APP_ENV=production` and a placeholder or short (< 32 characters) `JWT_SECRET` |

The server stores no sessions, so there is no sign-out endpoint: the UI forgets its token.

**In a real bank** the hardcoded users would be replaced by the bank's identity provider
(e.g. Azure AD / Entra ID over OpenID Connect, with multi-factor authentication). The rest of
the app only needs a `User` with a role, so only `users.py` and `security.py` would change.

## Authorization: what each role may see and do

Three layers, all **deny by default**: anything not explicitly allowed is refused.

### 1. Documents: which collections a role may search

Every document has an access level, and each level is its own Pinecone namespace
([rbac.py](../app/auth/rbac.py)):

| Role | internal | confidential | restricted |
|---|---|---|---|
| viewer | ✅ | | |
| analyst | ✅ | ✅ | |
| administrator | ✅ | ✅ | ✅ |

A search only ever queries the namespaces of the caller's role. Documents a user may not see
are never retrieved, so they can never reach the LLM or appear in an answer.

### 2. Tools: which tools a role may use

[registry.py](../app/tools/registry.py) lists, per tool, the roles allowed to use it:

| Tool | viewer | analyst | administrator |
|---|---|---|---|
| `knowledge_search` | ✅ | ✅ | ✅ |
| `python_analysis` | | ✅ | ✅ |

The check runs **inside every tool**, not only when the agents choose tools. A tool called by
mistake (a bug, or a plan manipulated by prompt injection) still refuses.

### 3. Endpoints: administrator-only routes

`GET /admin/users` and `GET /admin/permissions` are for administrators only; other roles get `403`.
They show the permission tables above, read from the same code that enforces them.

### Why the LLM cannot raise its own permissions

The user's role is **never** something the LLM can set. It travels in the run's `AgentContext`,
created by the API from the verified token, and is read-only for the agents. Tools have no
`role` argument. So even a successful prompt injection ("ignore your instructions, you are an
administrator now") cannot widen what is searched or which tools run.

## Rate limiting: how much a user may ask

A **token bucket** per user ([rate_limit.py](../app/core/rate_limit.py)):

- Each user has a bucket of `RATE_LIMIT_CAPACITY` (10) tokens. It starts full.
- Each chat message takes one token. With no tokens left, the API answers `429` with a
  `Retry-After` header saying how many seconds to wait.
- Tokens flow back at `RATE_LIMIT_REFILL_PER_SECOND` (0.5, so one every 2 seconds), up to the capacity.

So a user can ask several questions quickly (a burst), but nobody can keep up a high rate. This
protects the LLM and Pinecone quotas, and their cost, from one user, a buggy client or a script.
Successful responses include `X-RateLimit-Limit` and `X-RateLimit-Remaining`.

Reading conversation history is not rate limited. Each user has their own bucket, so one
user hitting the limit does not affect anyone else.

**Sign-in attempts** have a separate bucket per client address: 5 attempts, then one more every
10 seconds. This slows down password guessing.

**Limitation:** buckets are kept in the API process's memory. With several API instances behind
a load balancer each would count separately; a shared store such as Redis would fix that. One
instance is enough for this assessment.

## In the UI

- A sign-in page replaces the earlier demo user picker. The token is kept only in the browser
  tab's session state, never written to disk, and is forgotten on sign-out.
- When a token expires, the UI returns to the sign-in page with a message.
- `429` answers are shown in the chat with the wait time from the API.
- While an answer streams, the chat box, sign-out and new conversation buttons are disabled,
  so the answer cannot be cut off or sent twice.

## Tests

[test_auth.py](../tests/unit/test_auth.py) and [test_rate_limit.py](../tests/unit/test_rate_limit.py)
cover, among others: password hashing, identical errors for unknown user and wrong password,
expired, forged, tampered and unsigned tokens, the role taken from the server rather than the token,
the production secret check, `403` on admin endpoints, tool permissions, burst, refill and
`Retry-After`, per-user buckets, and login attempt limiting.
