# Start here: your upgraded placement assistant

This upgrade extends your existing AI Email Reader & Auto Responder project. Its original RAG package, Groq/Gemini adapters, email flow, and document-processing scripts remain in the project.

The added local web app demonstrates versioned recruitment notices, seven explainable eligibility checks, document search, tool activity, and editable email drafts.

**The default fictional demo uses demonstration companies, notices, profiles, policies, contacts, and schedules.** The separate UPES public-source collection is described in `UPES_START_HERE.md`; use `--dataset upes` to select it.

## Python version and NumPy

You can keep Python 3.15. The offline core uses Python built-ins for vector arithmetic and JSON for vector storage. NumPy is optional and is not imported by default. For the Windows Application Control issue and an existing Python 3.15 environment, follow `PYTHON315_FIX.md`.

Python 3.15 on Windows still needs local verification; the available validation runtime here is Python 3.12.

## 1. Run the offline demo on Windows

Extract the ZIP. Open PowerShell inside the extracted `AI-Email-Reader-Auto-Responder` folder, where `placement_app.py` is located.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe placement_app.py --offline
```

Open **http://127.0.0.1:8501** in your browser. Stop the server with Ctrl+C.

This uses no AI API keys and makes no model calls. It uses lexical hashing for retrieval and a deterministic tool workflow. It is a working demonstration of the tools and rules, not a demonstration of LLM reasoning. The notice snapshot is pinned to **16 November 2026** so that the sample results are reproducible.

The original OCR/WhatsApp dependencies are not needed for this demo.

## 2. Try these cases

| Profile | Company | Ask | Expected result at the demo snapshot |
|---|---|---|---|
| S001 | Atlas Systems | Am I eligible? What changed in the latest notice? | Eligible under v2; CGPA minimum changed from 7.5 to 7.0, allowed backlogs from 0 to 1, and deadline changed. |
| S001 | Northstar Analytics | Am I eligible? | Ineligible: fails CGPA and backlog requirements. |
| S004 | Atlas Systems | Am I eligible? | Needs review: backlog count is missing. |
| S002 | Cedar Labs | Am I eligible? Draft an email asking for clarification. | Eligible; editable clarification draft appears. |
| Any | General college questions | What are the placement office hours? | Retrieved excerpts from the demonstration contact document. |

The company and profile selectors are explicit local demo inputs. They are not authentication or authorization for a real student system.

## 3. Test and evaluate

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe eval_rag.py --offline --json-out reports/retrieval_evaluation.json
.\.venv\Scripts\python.exe eval_placement.py
```

The bundled reports separate retrieval measurements from rule checks. Read `reports/VALIDATION.md` for what was actually verified and what remains untested.

A terminal version is also available:

```powershell
.\.venv\Scripts\python.exe placement_cli.py --offline --student S001 --company "Atlas Systems" --draft-email
```

## 4. Enable the actual LLM agent

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-placement.txt
Copy-Item .env.example .env
```

Edit `.env`. Set your own `GROQ_API_KEY` and `GEMINI_API_KEY`, choose model IDs available to your accounts, and keep `EMBEDDING_PROVIDER=gemini`. Then run:

```powershell
.\.venv\Scripts\python.exe placement_setup.py --online
.\.venv\Scripts\python.exe placement_app.py --online
```

In online mode, the model chooses tools through a validated JSON loop. It can search, revise its search, read the chosen notice, compare versions, run the eligibility tool, and request a draft. Python controls the rule calculations, selected profile, selected company, and maximum seven tool steps. General document answers use your existing grounded-generation prompt and require valid citation markers. Citation validation alone does not prove factual correctness.

Online mode uses today's date in India unless you pass `--as-of 2026-11-16`. The offline and online vector indexes are separate. Use the same `--as-of` for setup and the app when selecting a historical snapshot. Pinned dates treat application deadlines at the beginning of that date in India; unpinned operation uses the current time.

Live Gemini/Groq calls were not run during the upgrade. Test them with your keys before presenting the online mode.

## 5. Optional learned reranking

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-reranker.txt
```

Set `RAG_RERANKER=cross_encoder` in `.env` and run online mode. First use downloads `cross-encoder/ms-marco-MiniLM-L6-v2`. Its scores reorder hybrid candidates; they are not confidence probabilities. The interface was tested with a fake reranker, but its real model weights were not downloaded or benchmarked here. Compare its quality and latency on your questions before deciding to keep it.

## 6. Use the original email responder

For the original OCR, WhatsApp, and email dependencies, install `requirements.txt` as before. For the optional placement-aware email mode, also install `requirements-placement.txt`, set `EMAIL_ASSISTANT_MODE=placement`, and set `PLACEMENT_COMPANY` to a recorded company. Keep `PLACEMENT_OFFLINE=false` for online generation.

`python autoresponse.py` still reads an unread email and shows a draft for explicit confirmation before sending. Personal profiles are not selected from incoming email text. Use a test inbox to verify this integration yourself; no real inbox was accessed and no email was sent during this upgrade.

## 7. Understand and extend the project

Read `PROJECT_GUIDE.md` for the architecture, code map, interview explanation, data-update procedure, known limits, and suggested next work.
