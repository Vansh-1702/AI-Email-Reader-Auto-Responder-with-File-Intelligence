# Keep Python 3.15: NumPy is now optional

The reported error was Windows Smart App Control refusing to load NumPy's `_multiarray_umath` compiled extension. That error does not establish that Python 3.15 is incompatible with the project.

The updated default retrieval code uses Python's built-in math and JSON vector storage. It does not import NumPy. Windows security settings remain unchanged.

## Update the existing Windows project

1. Download the updated project ZIP.
2. Copy the updated project files into your existing `AI-Email-Reader-Auto-Responder` folder and replace matching project files. Preserve your own `.env`, virtual environment, and personal data. The ZIP does not contain a `.env` or virtual environment.
3. Open PowerShell in the project folder.

Check your existing project interpreter:

```powershell
.\.venv\Scripts\python.exe --version
```

Your supplied traceback identified Python 3.15, and your installed-interpreter list included 3.15.2. You can continue using that environment. Run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
$env:RAG_VECTOR_BACKEND = "python"
.\.venv\Scripts\python.exe placement_app.py --offline
```

Open **http://127.0.0.1:8501**. You do not need to activate a different environment or uninstall NumPy. The explicit executable path avoids accidentally selecting the virtual environment listed inside Pylance.

Offline startup rebuilds an old NumPy-format demo index automatically. It uses the same fictional notice snapshot and tool workflow as before.

## Agentic RAG

Online mode still uses the model-selected tool loop. To enable it, configure your Groq/Gemini keys and models according to `START_HERE.md`, keep `RAG_VECTOR_BACKEND=python`, and run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-placement.txt
.\.venv\Scripts\python.exe placement_setup.py --online
.\.venv\Scripts\python.exe placement_app.py --online
```

Rebuilding the online index converts its vectors to JSON. Model SDKs and the optional learned reranker have their own dependencies; this change specifically removes the mandatory NumPy dependency from the retrieval core.

## Verification and limits

104 offline tests passed using the available Python 3.12 runtime. Whole CLI execution, web startup, and an HTTP eligibility request also passed with every NumPy import forbidden. The actual Windows 3.15 runtime is not available here; the next verification is running the commands on your computer. If another file is blocked, retain its exact traceback so that component can be diagnosed.
