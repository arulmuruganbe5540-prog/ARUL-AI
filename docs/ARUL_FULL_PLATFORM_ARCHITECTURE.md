# ARUL AI — Full Platform Architecture (Existing Project)

This document extends the existing ARUL AI repository and model work. It does **not** create a second project or replace the v17 checkpoint, corpus pipeline, Kaggle workflow, Cloud Lab, or current runtime.

## Product target

Build one coherent, Tamil-first AI website with the familiar completeness of a modern AI assistant:
- responsive desktop/mobile workspace and accessible Tamil-first interface;
- text conversations, conversation history, streaming responses, copy/retry/regenerate, and file/knowledge workflows;
- voice conversation (microphone input and spoken responses);
- model/training status, evaluation, version history, and clear capability labels;
- later, a user-directed website agent that can plan and perform explicitly authorized actions.

A polished interface must never imply that an unavailable model, GPU, voice engine, or agent action is working. Every capability is marked as planned, available, running, or verified only from actual backend evidence.

## Ownership and compatibility constraints

1. Keep ARUL's own randomly initialized model and its checkpoints. Do not silently substitute a third-party pretrained model or external AI API.
2. Keep v17 source checkpoint immutable. Fine-tuning creates a separate candidate checkpoint and promotion requires held-out evaluation and explicit versioning.
3. Reuse the current repository, GitHub Pages frontend, FastAPI runtime, Kaggle training route, and rights-reviewed corpus preparation pipeline where suitable.
4. Never put runtime bearer tokens, private corpus contents, or user secrets in browser storage, source control, logs, or public Pages assets.
5. Keep the lightweight Render runtime for control/API duties only unless measured resources prove it can host inference safely. Its current free-tier memory, sleep, ephemeral storage, and CPU constraints make it unsuitable for assuming durable GPU training.
6. Browser-native speech facilities, if offered, must be clearly disclosed as browser/device services, not represented as ARUL-owned speech models. Do not transmit audio to an external provider without explicit user consent. The long-term owned voice path is a separately trained and evaluated ARUL speech stack.

## Logical architecture

\`\`\`text
ARUL Web Workspace (Tamil-first, responsive)
  ├── Chat UI / conversation history / uploads
  ├── Voice UI (mic permission, recording state, playback)
  ├── Knowledge and model/training workspace
  └── Agent activity, approvals, and audit history
          │ HTTPS, authenticated user session
          ▼
ARUL API (FastAPI; typed request/response contracts)
  ├── Conversation service ──> ARUL model adapter
  ├── Knowledge service ─────> rights-reviewed user/project data
  ├── Voice adapter ─────────> browser/device or future ARUL-owned speech
  ├── Agent planner ─────────> policy/permission gate ──> approved tools
  ├── Training control ──────> fixed Kaggle/runtime jobs
  └── Audit and evaluation ──> durable metadata/checkpoint registry
          │
          ▼
ARUL model + tokenizer + approved datasets + versioned checkpoints
\`\`\`

The diagram is a target design, not a claim that these services are implemented.

## Conversation and model-serving contract

- Use a provider-neutral internal model adapter, but the only production model provider is ARUL's own checkpoint.
- Keep conversation messages structured with role, content, timestamps, and attachment references. Do not expose internal chain-of-thought; return user-facing answers and concise action summaries.
- Stream output when the serving backend supports it; otherwise show a truthful waiting state.
- Preserve user-visible conversation history only with an explicit storage design and user controls. Do not assume browser local storage is safe for secrets.
- Return model/version metadata and an honest unavailable response when no compatible checkpoint is loaded.
- Treat the present v17 6-layer/256-width/1024-vocabulary checkpoint as an experimental small model, not as a capable commercial assistant. Test response quality before making it the default.

Suggested future API contract (implement only with tests and authentication):
- \`POST /v1/chat/completions\`: validated messages, optional conversation ID, streaming/non-streaming mode.
- \`GET /v1/chat/conversations\` and \`GET /v1/chat/conversations/{id}\`: authenticated history.
- \`POST /v1/voice/transcribe\` and \`POST /v1/voice/speak\`: only when a disclosed and permitted speech engine exists.
- \`GET /v1/models/active\`: active checkpoint, tokenizer fingerprint, evaluation status, and availability.

## Voice interaction

- Ask for microphone permission only after the user presses the microphone control.
- Show recording, processing, playback, and error states; allow cancel, mute, replay, and text fallback.
- Do not keep raw audio longer than required. Explain any retention before enabling it.
- Initial browser/device speech support is optional and must be labelled as device/browser-provided. It is not an owned ARUL model and must not silently call an external AI API.
- Long-term ARUL-owned speech recognition and speech synthesis require lawful audio datasets, consent/rights records, independent model training, quality tests for Tamil and English, and adequate compute. Keep this as a separate research milestone.

## Website-control agent: authorization-first design

The user will define the websites and actions later. Until then, build only the safe architecture; do not guess target sites or create broad permissions.

Every future action must pass this sequence:
1. Parse the user's goal and produce a short, inspectable plan.
2. Identify the exact site, account/session, and narrowly scoped action.
3. Check a per-site/per-action allowlist and current permission.
4. Ask for confirmation before irreversible, sensitive, financial, public-posting, account/security, or data-deleting actions.
5. Execute through a constrained tool/browser adapter; never accept arbitrary uploaded code or arbitrary shell commands.
6. Verify the resulting page/state and report success, failure, or uncertainty honestly.
7. Record an audit entry with timestamp, site, action, approval, and outcome while excluding passwords, tokens, and sensitive page contents.

Default-deny rules:
- No password/OTP extraction, credential sharing, security bypass, hidden surveillance, or unauthorized access.
- No purchase, payment, message/post submission, deletion, or account/security change without explicit confirmation at the point of action.
- Stop if the target site, identity, action scope, or result cannot be verified.
- A plan is not an execution; never claim an action succeeded before checking its outcome.

## Training, data, and model promotion

- Keep the current rights/provenance gate. Candidate QA data remains unapproved until owner and subject review.
- Continue from v17 weights into a separate output directory; do not overwrite the source ZIP/checkpoint.
- Maintain disjoint train, validation, and untouched final test sets; detect leakage and report sample counts.
- Evaluate Tamil, English, maths, code, instruction following, refusal/safety, and old-topic retention. Use human review for usefulness and factuality; loss alone is insufficient.
- Schedule training only through a provider-supported scheduler or workflow with explicit quota limits, checkpoint persistence, failure notification, and no quota circumvention.
- Promote a candidate only after all required checks pass; retain rollback to the prior checkpoint.

## Delivery phases (same ARUL project)

1. **Stabilize existing foundation:** resolve the open corpus/curriculum PRs, verify workflows, inspect v17 continuation pipeline, and finish an end-to-end training/evaluation path.
2. **Chat experience:** implement the responsive chat workspace against a real ARUL inference endpoint; add history and attachment handling only with secure storage.
3. **Voice:** add permission-based microphone and spoken response UI with clear engine disclosure; later replace/augment with ARUL-owned speech models when feasible.
4. **Agent foundation:** implement plan/approval/audit abstractions and a fake-tool-free test harness. Add actual site adapters only after the owner specifies sites and actions.
5. **Integration and release:** security review, mobile/desktop tests, failure-path tests, load/resource checks, and live verification.

## Acceptance checklist

- [ ] Existing ARUL repository and v17 work remain intact.
- [ ] Chat UI only reports model-ready when a compatible ARUL checkpoint is loaded.
- [ ] Text responses work end-to-end against the ARUL model backend.
- [ ] Voice permission, recording, playback, cancellation, and text fallback are tested; provider disclosure is visible.
- [ ] No audio is sent to an external service without explicit consent.
- [ ] Agent defaults to deny; approvals and audit trail are tested.
- [ ] High-impact actions require point-of-action confirmation and post-action verification.
- [ ] Training checkpoint source is immutable; candidate promotion is gated by held-out tests.
- [ ] Secrets never enter public frontend assets, source control, or logs.
- [ ] All claims of live/working capability are backed by a real integration test.

---
Status: architecture and delivery requirements only. This document does not itself implement chat inference, voice processing, website automation, or scheduled GPU training.
