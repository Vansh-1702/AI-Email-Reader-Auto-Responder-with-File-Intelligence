# Placement assistant: implementation and next steps

## Problem and behavior

Students ask eligibility questions across general college policies, changing recruitment notices, and their academic details. A single retrieval result may contain an outdated notice, and a language model may calculate a threshold incorrectly or fill in a missing backlog count.

This project uses the existing RAG code for document search and grounded generation, a versioned notice catalog for the applicable rules, and Python for the eligibility calculations. The original email script can use the same tools to prepare replies for review.

This is an applied engineering project. Similar assistants exist publicly. Describe the concrete implementation, decisions, tests, and measured limitations as your contribution.

## What was reused and added

| Area | Existing implementation | Upgrade |
|---|---|---|
| Retrieval | Heading-aware chunks; Gemini/hash embeddings; NumPy store; BM25+dense fusion; MMR | Active-notice filtering, index checks, portable JSON vectors and built-in math, optional NumPy acceleration and cross-encoder reranker |
| Generation | Groq adapter and grounded prompts | Bounded model-selected tool loop; citation checks for its document-answer tool |
| Student data | No structured eligibility profile store | SQLite mock profiles, read-only parameterized lookups |
| Eligibility | General advisory text | Seven deterministic checks with pass/fail/unknown outcomes |
| Notices | Ordinary Markdown files | Effective dates, versions, supersedes links, deadlines, source hashes |
| Email | IMAP, draft generation, manual confirmation, SMTP | Optional placement-tool draft bridge; no profile lookup based on email claims |
| Interface | Terminal scripts | Local web UI and placement CLI |
| Evaluation | Retrieval evaluator; stale sample-specific tests | 30 retrieval questions, 15 rule cases, three version cases, offline regression tests |

## Architecture

```mermaid
flowchart TD
    U["Local web UI or CLI"] --> M{"Execution mode"}
    M -->|"Offline demo"| D["Deterministic workflow"]
    M -->|"Online"| A["LLM tool planner"]
    D --> T["Validated tools"]
    A --> T
    T --> R["Existing RAG search"]
    T --> N["Versioned notice catalog"]
    T --> E["Python eligibility checks"]
    S["Selected SQLite profile"] --> E
    N --> E
    T --> F["Evidence, checks, and draft"]
```

The online planner receives a question, whether a profile is selected, a selected company, and previous tool outputs. It returns one JSON tool selection at a time. It cannot run arbitrary Python or SQL, select a different profile through tool arguments, or send messages. Repeated calls and a seven-step cap bound execution. The final eligibility wording is rendered from the rule result rather than freely invented by the planner.

There is one planner, not a multi-agent system. Offline mode has no LLM planner. Both modes exercise the same notice, profile, and eligibility tools.

## Code map

| File | Responsibility |
|---|---|
| `placement_app.py` | Loopback HTTP app, JSON endpoints, input validation |
| `placement/ui.html` | Responsive local interface, rules table, sources, editable draft |
| `placement_cli.py` | Terminal entry point and JSON export |
| `placement_setup.py` | Build the selected index and prepare demo profiles |
| `placement/runtime.py` | Shared offline/online configuration |
| `placement/agent.py` | JSON planner, tool validation, bounded execution, evidence rendering |
| `placement/students.py` | Demo seeding and SQLite read operations |
| `placement/eligibility.py` | Seven explicit checks and application-window calculation |
| `placement/email.py` | Draft bridge used by the original email responder |
| `rag/notices.py` | Curated rules and notice version selection |
| `rag/loaders.py` | Document loading with superseded/future notice exclusions |
| `rag/pipeline.py` | Existing ingestion/retrieval/generation plus stale-index checks |
| `rag/reranking.py` | Optional learned relevance ranking |
| `eval_rag.py` | Dense/BM25/hybrid retrieval comparison |
| `eval_placement.py` | Synthetic rule and version checks |

## Notice versioning

The structured registry is `knowledge_base/notice_registry.json`. Each notice points to a source Markdown file and includes its SHA-256 hash. The catalog verifies source integrity and the required schema. Source changes require reviewing the curated criteria and refreshing the hash. Hash matching detects changes; it does not prove that the structured criteria were extracted correctly.

For each drive, selection considers published/effective dates and chooses the latest applicable version. Old and future versions are excluded from normal ingestion. The version-comparison tool may read the prior version explicitly and labels it as historical evidence.

The index records the registry hash and selected notice IDs. A changed registry, removed registry, or new active version causes retrieval to request re-ingestion. This prevents a silently stale notice index. A change in chunking configuration or embedding model also rebuilds the index.

Application deadlines and rule eligibility are separate. A student can meet the criteria after the application deadline. That result must show that applications are closed.

## Curating your own documents

1. Obtain notices and policies you are authorized to use. Keep official titles, dates, versions, scope, and source attribution.
2. Replace the general demonstration Markdown files with your actual college policies. Do not index identity documents or private inbox attachments automatically.
3. Add each company notice as a separate file under `knowledge_base/notices/`. Preserve older versions for comparison.
4. Add its reviewed metadata and rules to `notice_registry.json`. Use a new unique ID, the same `drive_id` for a revision, a higher integer version, and `supersedes` pointing to the previous notice ID.
5. Explicitly curate CGPA, backlog count, branch, graduation year, Class 10/Class 12 percentages, and academic gap. Use `null` for any rule that is unclear or missing; the checker will require review. This model does not automatically understand additional requirements.
6. Compute the source hash after saving the exact notice bytes:

```powershell
python -c "import hashlib,pathlib; print(hashlib.sha256(pathlib.Path('knowledge_base/notices/my_notice.md').read_bytes()).hexdigest())"
```

7. Copy the hash into `source_sha256`, verify the JSON, and rebuild with `python placement_setup.py --offline` or `--online`.
8. Replace the evaluation questions and expected sources. Add tests for changed rules, missing fields, conflicting documents, and unanswerable questions.

The registry is deliberately human-reviewed. Automatic PDF extraction and rule extraction are future work, not implemented features. Do not enter real student records into the shared demo JSON. The current app lacks production login, permissions, and a profile-management workflow.

## How to explain the checks

- Minimum values pass when the recorded value is at least the required value.
- Maximum values pass when the recorded value is at most the allowed value.
- Branch and graduation year must belong to the stated list.
- Missing, invalid, or unspecified data is `unknown`, not zero and not a guessed pass.
- Any known failure gives `ineligible`. Otherwise, any unknown gives `needs_review`. Only all passing checks gives `eligible`.
- `eligible` covers the seven curated rules and never means selected or hired.

## Evaluation and its limits

The bundled evaluation is a synthetic development set, not a held-out benchmark. The same questions and active document corpus are used for the dense/BM25/hybrid comparison. This is a retrieval-method comparison, not a measured before/after comparison against the entire original project.

`Hit@3` asks whether the expected document appears in the first three retrieved chunks. `MRR` uses the rank of the first chunk from that document. Neither measures the factual correctness of a generated answer.

The local hashing embedder is lexical. Its measurements do not predict Gemini semantic retrieval quality or LLM-agent reliability. A model-selected workflow can choose the wrong tool, and model-based checks/citations can still be incorrect. Trace output shows tool activity, not hidden model reasoning.

The reports include threshold misses. They do not claim that a similarity threshold eliminates hallucinations. Live API cost and latency, generated-answer quality, reranker-model performance, and production-scale load were not measured.

## Suggested five-minute placement demo

1. Explain the problem: the applicable notice changed, and generic retrieval can surface stale text.
2. Select S001 + Atlas Systems. Show the active v2 notice, seven passing checks, and the three changed fields.
3. Select S001 + Northstar Analytics. Show the specific failed rules.
4. Select S004 + Atlas Systems. Explain why a missing backlog count needs review.
5. Generate and edit a clarification draft. Show that the app only prepares it.
6. Ask about required documents. Open the cited excerpts.
7. Show the measured retrieval results, threshold limitation, and tests. State which execution mode you used.

## Interview preparation

Be ready to explain why you combined BM25 with dense retrieval, how reciprocal-rank fusion differs from MMR, why MMR is not a learned cross-encoder, how the index detects changes, why eligibility uses Python, what makes the online loop agentic, and how missing evidence is handled.

Also understand the portable vector store's linear scan, SQLite parameterization, and the costs of extra planner calls. Read the functions and change a small rule yourself before claiming ownership in an interview.

## Next work, in order

1. Verify real college documents and create a separate evaluation set you do not use to tune the system.
2. Run the online mode with your accounts; evaluate tool selection, cited-answer correctness, refusal behavior, token usage, latency, and cost.
3. Add authenticated student identities and role-based access before using real profiles.
4. Add an admin review screen for importing and approving notice versions and additional rule types.
5. Compare the optional reranker on the same held-out questions; retain it only if its improvement justifies its latency.
6. Add job processing, monitoring, packaging, and an appropriate hosted database if the system needs multiple users.

The local HTTP app is a demonstration server. It binds to `127.0.0.1`; it is not a production deployment.

## Latest-Python compatibility update

The default numeric implementation uses Python lists, `math.fsum`, and JSON vectors. It does not import NumPy. Set `RAG_VECTOR_BACKEND=numpy` only after installing the optional `requirements-numpy.txt` and verifying that its native extension is allowed on your machine. This is an optional performance choice.

Existing `vectors.npy` indexes need rebuilding into `vectors.json`. Offline startup rebuilds its demo index automatically; rebuild an online index with `placement_setup.py --online`. Old `.npy` files are left untouched and are not loaded.

A subprocess regression test forbids all NumPy imports and exercises ingestion, notice selection, eligibility, and draft generation. A separate HTTP smoke check exercised web startup and an eligibility request with the same restriction. This verifies the removed dependency, not Windows 3.15 execution itself.

## Eligibility completion contract

For common personal questions such as “Am I eligible?” or “Can I apply?”, `check_eligibility` must complete before the planner may finish. A rejected early finish is recorded in Tool activity and returned to the planner as corrective feedback. The check uses the operator-bound company and profile; model-provided replacement identities are rejected. The guard recognizes common personal phrases and is not a universal intent classifier.

The online workflow remains model-selected. If the planner cannot complete the required tool within its budget, the interface reports incomplete execution rather than a document-evidence refusal. Malformed requests get one correction opportunity. Provider errors remain explicit. Call attempts and usable model responses are separate counters.

## Email presentation

`placement/email.py` uses a deterministic formatter for structured notice facts. Questions explicitly naming CGPA, backlogs, branches, graduation batch, school marks, gaps, or a deadline receive those fields in ordinary email wording. Broader notice questions receive the listed criteria. General generated document answers retain their evidence in reviewer metadata and omit internal numeric citation markers from the email body.

Internal file paths, tool traces, and application status summaries stay in the reviewer output. Public notice IDs and effective dates can remain in the message as readable references. The bridge never resolves a stored profile from a student ID written in an incoming email; personal eligibility requires verified details. Sending remains under the original manual confirmation.

## SQLite resource ownership

Every student-database operation closes its connection explicitly using `contextlib.closing`. Seeding uses a nested SQLite transaction context to commit or roll back before closing. Returning profile dictionaries and choice lists does not retain a database connection. Tests check closed handles directly because Unix can remove open database files while Windows normally refuses to do so.

## UPES public-source collection

`knowledge_base_upes/` contains nine short attributed summaries from eight official public UPES pages, checked on 17 November 2026. Their registry records provenance and content hashes. It is not the complete placement regulations and contains no real company drive notice. The original fictional collection is preserved separately.

`--dataset upes` selects a separate knowledge base and index. The UI hides mock-profile and company choices for this collection. Public-source links accompany retrieved evidence. General UPES answers require the model to use the search tool before finishing; personal eligibility requires a reviewed company notice. `PLACEMENT_DATASET=upes` can make this the online default. Offline mode without an explicit dataset remains the original demo.

The query-vector cache is bounded to 128 queries per retriever instance and resets after ingestion. It avoids duplicate embedding requests when comparing retrieval modes. It does not change the answer model or establish a generated-answer accuracy score. See `UPES_START_HERE.md` for setup and evaluation limits.
