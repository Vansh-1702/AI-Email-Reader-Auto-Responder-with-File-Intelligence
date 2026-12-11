# Upgrade from the existing project ZIP

The implementation started from the saved `AI-Placement-Cell-Email-Assistant-RAG.zip`, whose root folder is `AI-Email-Reader-Auto-Responder`.

No existing source files were removed. Twenty-six existing non-cache files remain byte-for-byte unchanged. Generated `__pycache__` files were removed from the deliverable.

Changes to existing files:

- Extended `rag/config.py`, `loaders.py`, `pipeline.py`, and `retriever.py` with active-notice selection, version/index checks, chunk-configuration checks, and optional learned reranking.
- Added a placement mode to `autoresponse.py`. Client initialization is lazy so the module can be imported without credentials for testing. Sending still requires the original explicit confirmation.
- Changed score wording in `rag_chatbot.py` and the email reviewer display to avoid presenting cosine similarity as probability.
- Repaired tests that referred to deleted retail/refund fixtures. The offline suite now uses the actual placement corpus and Python's built-in unittest runner.
- Expanded the retrieval development set from 15 to 30 questions and made the evaluation export reproducible JSON.
- Updated `.env.example`, `.gitignore`, and `README.md` for the new modes and local data.

Added the `placement` package, browser/CLI/setup entry points, versioned fictional notice data, mock SQLite seed records, optional reranking adapter, split dependency files, rule evaluator, documentation, and reports.

The original document-processing and WhatsApp scripts remain available. They were not executed as part of verification. See `START_HERE.md`, `PROJECT_GUIDE.md`, and `reports/VALIDATION.md` before running the demo or describing its capabilities.

## Python 3.15 preference and Windows native-extension fix — 17 November 2026

Removed mandatory NumPy imports from embeddings, BM25, the vector store, and retrieval. Added built-in vector math, JSON-vector persistence, an explicit optional NumPy accelerator, and a minimal core requirements file. Existing NumPy-format indexes rebuild into JSON. Default operation never imports the blocked NumPy extension.

Added 11 regression tests, bringing the suite to 83 passing tests. Re-ran both evaluators and exercised the CLI and HTTP application with NumPy imports forbidden. Kept the existing online agent workflow and deterministic eligibility tools. Python 3.15 on the user's Windows machine still requires local testing. See `PYTHON315_FIX.md`.

## Live-test follow-up — 17 November 2026

Added an eligibility completion guard and bounded planner-format correction following the user's live screenshots. Improved missing-selection/error reporting, displayed the selected profile/company, and separated model-call attempts from usable responses. The precise cause of the user's second screenshot was not visible; a premature-finish path was independently reproduced and fixed. Six regression tests were added; 89 offline tests pass. Restart the app after replacing `placement/agent.py` and `placement/ui.html`; an index rebuild is not needed for these code changes.

## Reader-friendly email drafts — 17 November 2026

Following the first live inbox/draft test, separated reviewer evidence from the email body. Added human-readable criteria, lists, and dates; narrowed explicit field requests; retained a public notice reference; and clarified that email identity does not verify a student's academic profile. The structured formatter adds no model calls. Added nine regression tests, bringing the offline suite to 98 passing tests. Replace `placement/email.py` and `autoresponse.py` to update the email workflow.

## Windows database cleanup — 17 November 2026

Fixed leaked SQLite connections in `placement/students.py` that surfaced as WinError 32 during Windows test-folder cleanup. Database seeding now commits/rolls back and explicitly closes; profile and choice queries also close on success and failure. Added six resource-lifetime regressions. All 104 offline tests pass locally; the Windows rerun is pending. Replace `placement/students.py` and the tests folder to apply and verify this update.

## UPES public-source dataset — 17 November 2026

Added nine attributed summaries from eight official UPES pages with source metadata, integrity hashes, a separate collection/index selector, public source links, and 22 development questions plus five unsupported questions. The UI distinguishes UPES guidance from the fictional company demo and disables mock choices in the public-source collection. Company-specific eligibility remains unavailable without an approved recruitment notice.

Added bounded query-vector caching to avoid repeated embedding requests during retrieval comparisons. Added nine regression tests; 113 offline tests pass locally. See `UPES_START_HERE.md`.
