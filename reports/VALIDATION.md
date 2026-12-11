# Validation of the placement upgrade

Updated: 17 November 2026. Notice snapshot: 16 November 2026.

## Automated checks

- **113 offline regression/integration tests passed** with `python -m unittest discover -s tests -v`.
- All source Python files compiled with `python -m compileall -q .`.
- The web interface JavaScript passed `node --check`.
- A local HTTP integration test loaded the HTML/config endpoints, submitted a missing-profile-field eligibility request, verified `needs_review`, and rejected a foreign-origin POST.
- **15/15** synthetic student/company rule outcomes matched the expected results.
- **3/3** notice-version cases selected the expected prior/current/future version for their specified dates.
- CLI output was exercised for S001 + Atlas Systems, including rule checks, changed fields, sources, and the clarification draft.
- Tests use fake model/planner responses to verify the online tool loop, malformed-output handling, citation-index validation, profile restrictions, and unavailable sending tools. These are interface/control-flow tests, not measured real-model reliability.

## Retrieval measurement

The refreshed report uses RAG_VECTOR_BACKEND=python (built-in math). The 30 questions are a synthetic development set shipped with the project. Five additional questions are designated unanswerable. Results below use the same active corpus, hashing embedder, top-three chunks, and no learned reranker.

| Method | Expected document in top 3 | MRR |
|---|---:|---:|
| Dense-style hashing vector search | 90.00% (27/30) | 0.789 |
| BM25 | 93.33% (28/30) | 0.883 |
| Hybrid RRF | 93.33% (28/30) | 0.822 |

BM25 and hybrid tie on Hit@3; BM25 has higher MRR in this particular lexical demo. These results do not establish that hybrid is universally better. Hashing vectors are lexical, not semantic embeddings. The comparison measures retrieval methods on the upgraded corpus, not an end-to-end before/after improvement over the original archive.

At the demo cosine threshold of 0.12, all 30 answerable questions passed the relevance threshold, while only **2/5 unanswerable questions were rejected**. The score ranges overlap. A similarity threshold alone does not establish answerability or factual correctness. Offline mode returns excerpts for general policy search instead of inventing a generated answer. Online answer-generation quality must be evaluated separately.

Machine-readable results, measured local latencies, and missed questions are in `retrieval_evaluation.json`. Rule results are in `placement_evaluation.json`. Local latencies are illustrative for this environment; no live API cost or latency was measured.

Additional compatibility checks:

- Whole CLI execution passed with every NumPy import deliberately forbidden.
- Web startup, configuration, and an eligibility HTTP request passed with every NumPy import forbidden.
- JSON-vector roundtrips, legacy-index rebuilding, invalid vectors, stable ranking, and unavailable optional acceleration are covered.
- Retrieval Hit@3/MRR and the 15 rule outcomes remain as shown after the arithmetic change.

## Environment and limits

Verified core runtime: Python 3.12 and python-dotenv 1.2.2. NumPy is not imported by the default backend. Optional acceleration was compared against NumPy 2.3.5 on 20 random vectors; ranks matched and score differences were below 1e-12. Python 3.15 and Windows execution remain unverified in this runtime. The tests use Python's built-in unittest runner; pytest is optional.

- Fresh installation from the package index could not be exercised in this restricted environment. The offline application and tests ran using the available core packages.
- Gemini embedding and Groq completion requests were not run; no user API keys were available. Model availability and account quotas must be checked in the user's accounts.
- The optional cross-encoder adapter was tested using a fake reranker. Its actual package/model weights were not loaded or benchmarked.
- Browser rendering could not be visually validated because Chromium startup was blocked by this environment's socket permissions. The HTML was served, JavaScript syntax was checked, and HTTP/API behavior was tested.
- No inbox was accessed, SMTP message sent, WhatsApp message sent, or original OCR workflow run during the upgrade.
- The local UI uses mock profile selection, not production authentication, permissions, or privacy controls for real student data.
- The curated registry must be reviewed by a person. Source hashing detects changed files; it does not validate rule interpretation or automatically extract rules from notices.

## Reproduce

```powershell
python -m unittest discover -s tests -v
python eval_rag.py --offline --json-out reports/retrieval_evaluation.json
python eval_placement.py
python placement_cli.py --offline --student S001 --company "Atlas Systems" --draft-email
```

## Live-test follow-up: eligibility completion

The user's screenshots showed a successful eligible result, a generic uncompleted second result, and a correct missing-backlog result. The second screenshot did not include its tool activity or selected company/profile, so its precise cause was not established.

A regression test reproduced a code path where the online planner chose `finish` before checking eligibility. The application now rejects that finish for recognized personal eligibility requests, feeds back the missing tool, and permits the planner to correct its choice within the existing seven-step budget. The planner still chooses and executes the tools itself; no hidden eligibility fallback substitutes for it.

Malformed planner/tool requests receive one bounded correction attempt. Planner output budget was increased to allow tool JSON alongside model reasoning. Uncompleted work, missing company selection, and execution errors now have distinct statuses and messages. The UI displays the bound selection and distinguishes call attempts from usable model responses. Failed eligibility rules and unknown fields are listed in the answer.

Six new regressions cover premature finish, reading a notice without a personal check, persistent early finish, malformed-response recovery, rejected profile overrides, and missing company selection. All 89 offline tests passed. Live Groq behavior still requires retesting on the user's machine; these tests used controlled planner responses.

## Email draft wording follow-up

The user's live inbox test produced a draft containing the expected Atlas v2 CGPA/backlog requirements. It also exposed application-oriented formatting in the reply body. The email bridge now formats the collected notice facts as ordinary email text, selects explicitly requested criteria, uses readable lists and dates, and retains internal source paths in reviewer metadata. This formatting step does not make an additional LLM call.

Nine new tests cover requested fields, branch lists, source separation, missing criteria, deadlines, document-answer citation markers, unverified personal eligibility, missing evidence, and planner errors. All 98 offline tests passed. A local draft-generation smoke test confirmed CGPA 7.0 and one backlog without internal file paths or Python list syntax in the reply. SMTP sending remains unverified; the user's shown run was still waiting for confirmation.

## Windows SQLite handle cleanup

The user's Windows/Python 3.15 run reported 98 tests with 43 errors. Every exception ending included in the pasted excerpt was a `PermissionError` for an open temporary `students.sqlite3` during cleanup; the excerpt did not contain all 43 error blocks.

The student module had used SQLite's connection context manager without explicitly closing the connection. That context manager commits/rolls back transactions but does not release the connection. The module now uses `contextlib.closing` for seeding and reads, with the transaction context nested inside closing for writes.

Six new regression tests retain strong references to every connection, then verify it is closed after successful seeding, profile lookup, listing, failed seeding, and failed reads. They also verify committed seed data and rollback of duplicate records. All six failed before the change and pass after it. All 104 offline tests now pass locally, along with the 15 rule cases and three version cases. The actual Windows/Python 3.15 rerun remains pending. No cleanup exceptions were suppressed and no database deletion was added to the application.

## UPES public-source collection

Added nine attributed summaries from eight official UPES public pages, checked 17 November 2026. Original documents were reviewed through web retrieval; source URLs, sections, checked dates, and summary hashes are recorded. The checked date is not a policy effective date. The collection is not an institutional endorsement or the full placement regulations. No company eligibility values, current drive deadline, private student data, or authenticated portal content was fabricated.

Eight new collection tests cover official source domains and integrity, separation from demo rules, separate indexes, changed-summary rejection, missing-notice handling, public attribution links, required search before finishing, and hiding mock choices. One additional test verifies query-embedding reuse across retrieval modes. All 113 offline tests passed locally; the prior 104-test version had also passed on the user's Windows/Python 3.15 setup. The expanded version needs a user-side rerun.

The UPES development set contains 22 answerable questions and five unsupported questions. The bundled lexical retrieval report has Hit@3 of 22/22 for each method. MRR is 0.947 for hashing-vector search and 1.000 for BM25/hybrid. These are small-corpus development measurements, not live Gemini retrieval or agent answer accuracy. At threshold 0.12, all 22 answerable questions were retained but only 1/5 unsupported questions was rejected. This overlap is recorded, not hidden.

Online UPES API generation and embedding calls were not run in this environment. The interface script syntax and HTTP collection config were checked; browser rendering remains unverified here.
