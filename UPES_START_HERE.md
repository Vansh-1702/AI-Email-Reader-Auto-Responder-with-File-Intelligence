# UPES public-source knowledge base

This collection was prepared for the UPES, Dehradun project on **17 November 2026**. It contains **nine attributed summaries checked against eight official UPES web pages**. These are project-authored summaries, not copies of original recruitment notices, the complete placement regulations, or an endorsement by UPES.

The original fictional placement demo remains in `knowledge_base/`. The public-source summaries are in `knowledge_base_upes/`. Their indexes are separate, and no fictional Atlas/Northstar/Cedar rules are included in the UPES collection.

## Run the UPES online assistant

Use the same Python 3.15 environment and API keys that are already working. Copy the updated project files from the ZIP into your project folder, preserving your local `.env` and `.venv`.

```powershell
.\.venv\Scripts\python.exe placement_setup.py --online --dataset upes
.\.venv\Scripts\python.exe placement_app.py --online --dataset upes
```

Open **http://127.0.0.1:8501**. The workspace should say **UPES public sources** and the mode badge should say **LLM AGENT**. The existing mock student/company selectors are disabled for this collection because no verified company drive has been added. Official source links appear beneath the answer.

Try:

- What does EDGE stand for, and what preparation does it offer?
- What general duration does UPES give for summer internships?
- What do Student Placement Representatives do?
- How can students arrange career coaching?
- What support does NEST describe for alumni?
- How should the School of Computer Science placement highlights be interpreted?

An application question such as “Am I eligible for TCS?” should request a verified recruitment notice. This public collection does not establish TCS/Infosys cutoffs, backlog rules, graduation-batch conditions, current drive dates, or individual selection outcomes.

## Included documents and sources

| Document | Public source |
|---|---|
| Career services and statistics scope | https://www.upes.ac.in/placements |
| Summer internship guidance | https://www.upes.ac.in/placements |
| EDGE preparation and counselling | https://www.upes.ac.in/capability-enhancement-and-development-schemes |
| Student placement representatives | https://www.upes.ac.in/student-space/student-committees |
| NEST alumni support | https://www.upes.ac.in/placement/alumni-connect |
| Published contacts and campus scope | https://www.upes.ac.in/contact |
| Placement assistance FAQ, with its BCA context preserved | https://www.upes.ac.in/admissions/bca |
| Computer Science curriculum and outcome-footnote context | https://www.upes.ac.in/school-of-computer-science |
| Industry links and international opportunities | https://www.upes.ac.in/faqs |

The source registry records the URL, relevant section, checked date, summary hash, and attribution status for each file. An undisclosed web-page publication date is recorded as unknown. A checked date is not a policy effective date. The package does not auto-monitor these websites; verify relevant changes before relying on time-sensitive details.

## Contact and policy limits

The contact page publishes `campusrecruitment@upes.ac.in`, but the entry does not explicitly call it the student placement helpdesk. The summary preserves that uncertainty. Admissions contact information is labelled separately and must not be treated as a verified placement-office address. No response-time commitment or placement-office working-day rule has been established.

The assistance-versus-guarantee statement is taken from a BCA admissions FAQ, and its context remains visible. Admissions or scholarship eligibility must never be converted into recruitment criteria for a different programme or company.

No private student records, inbox messages, resume grades, authentication-gated notices, or identity documents were added to this collection.

## Use this collection for email drafts

To make UPES the online default, update these entries in your local `.env` without duplicating them:

```dotenv
PLACEMENT_DATASET=upes
PLACEMENT_COMPANY=
EMAIL_ASSISTANT_MODE=placement
PLACEMENT_OFFLINE=false
RAG_VECTOR_BACKEND=python
```

`PLACEMENT_COMPANY` is blank because a verified company notice has not been added. Keep your existing Gmail and AI credentials private. Build the UPES index, then run the normal email responder. Drafts retain manual review before sending. This update did not access an inbox or send a message.

## Evaluation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe eval_rag.py --offline --dataset upes --json-out reports/upes_retrieval_evaluation.json
```

The new development set has **22 answerable questions and five questions whose requested facts are not established by the collection**. The bundled report measures retrieval with lexical hashing, not Gemini semantic retrieval or live answer correctness. It is not a held-out benchmark. The threshold diagnostic shows that lexical similarity alone does not reliably reject unsupported questions.

For an online retrieval comparison after building the UPES index:

```powershell
.\.venv\Scripts\python.exe eval_rag.py --online --dataset upes --json-out reports/upes_retrieval_online.json
```

This uses your embedding API account. Repeated query embeddings are cached within a run, so the dense/BM25/hybrid comparison reuses the same query vector. It does not cache generated answers or measure end-to-end agent correctness. Live Gemini/Groq results still need verification on your machine.

## Adding actual company eligibility notices

Obtain a current company drive notice or applicable placement policy you are authorized to use. The useful evidence includes its issuing authority, drive/company, role, published/effective dates, allowed batches/branches, academic conditions, backlog policy, and deadline with timezone.

Do not fill missing requirements or times by guessing. The current eligibility schema needs reviewed metadata and explicit unknown fields; it cannot automatically extract every policy condition from a PDF. We can curate each supplied notice and add source attribution and matching evaluation cases. A document received through a private portal can be labelled as a user-supplied official document; it should not be mislabelled as independently checked on a public website.

## Return to the fictional demo

```powershell
.\.venv\Scripts\python.exe placement_app.py --offline --dataset demo
```

Explicit collection selection keeps demonstrations reproducible even when UPES is your online default.
