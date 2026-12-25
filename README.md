# Research AI - Multi Agent Research Paper Assistant

From research question to literature review. Research AI is a multi-agent research paper assistant that searches seven scholarly databases, reads your PDFs, compares the papers, screens your idea against existing work and drafts a cited literature review. 

It uses a **Google Gemini API** (`gemini-3.5-flash-lite`) instead of a local model, so runs are much faster
and need no GPU.

## Key Features

- **Five Specialist Agents:** Five specialist agents working sequentially to perform research tasks.
- **Seven Research Sources:** arXiv, OpenAlex, Semantic Scholar, Crossref (enabled by default), PubMed, Europe PMC, and DBLP.
- **PDF Analysis:** Upload and analyze your own research papers (up to 20 MB total).
- **Novelty Screening:** TF-IDF cosine similarity and phrase-overlap checks to compare your research idea against retrieved papers.
- **Research Depth Presets:** Choose between Quick, Standard, and Deep research modes.
- **Multiple Citation Styles:** APA, IEEE, MLA, and Harvard.
- **Year Filter:** Filter research papers by publication year using the "Published Since" option.
- **Interactive Dashboard:** Progress tracker, live agent logs, ranked paper cards, individual agent reports, and insight charts (timeline, sources, and venues).
- **Multiple Export Options:** Export research results as Markdown, BibTeX, or print/save as PDF.
- **Saved Research Runs:** Completed runs are stored in the `outputs/` directory and can be reopened after restarting the application.
- **Light and Dark Themes:** Switch between light and dark interface themes.
- **Rate-Limit Friendly:** Request throttling using `MAX_RPM` and automatic retries to handle free-tier API limits.

## How it works
## Multi-Agent Architecture

1. **Literature Scout:** Queries the selected databases and builds a ranked source register.

2. **PDF & Paper Analyst:** Extracts problem, method, data, results, and limitations from research papers and uploaded PDFs.

3. **Synthesis Strategist:** Builds research themes, a comparison matrix, and evidence-backed research gaps.

4. **Novelty & Similarity Auditor:** Screens your research idea against the retrieved literature to identify similarities and potential novelty.

5. **Literature Review Writer:** Writes the final literature review with citations and a complete reference list.

## Working Structure 

```mermaid
flowchart TB
    A["👤 User"] --> B["🌐 Research Dashboard<br/>static/index.html"]
    B --> C["⚡ FastAPI Backend<br/>app/main.py"]

    C --> D["⚙️ Configuration<br/>app/config.py"]
    D --> E["🤖 CrewAI Multi-Agent System<br/>app/crew.py"]

    C --> F["🛠️ Research Tools<br/>app/tools.py"]

    F --> G["📚 Seven Scholarly Databases"]
    G --> G1["arXiv"]
    G --> G2["OpenAlex"]
    G --> G3["Semantic Scholar"]
    G --> G4["Crossref"]
    G --> G5["PubMed"]
    G --> G6["Europe PMC"]
    G --> G7["DBLP"]

    F --> H["📄 Uploaded PDF Papers"]

    E --> I["1. Literature Scout"]
    I --> J["2. PDF & Paper Analyst"]
    J --> K["3. Synthesis Strategist"]
    K --> L["4. Novelty & Similarity Auditor"]
    L --> M["5. Literature Review Writer"]

    G --> I
    H --> J

    M --> N["📑 Final Research Output"]
    N --> O["📝 Literature Review"]
    N --> P["📖 Citations & References"]
    N --> Q["🔍 Research Gaps & Novelty Results"]

    O --> R["💾 Save Research Run"]
    P --> R
    Q --> R

    R --> S["📂 outputs/"]
    S --> T["📊 Dashboard Results & Export"]
```


## Project structure

```text
ResearchAIAgent/
│
├── app/
│   ├── main.py              # FastAPI routes, job handling, saved runs
│   ├── crew.py              # Agents, tasks and crew definition
│   ├── tools.py             # Search sources, PDF reader, novelty check, BibTeX
│   └── config.py            # Settings, depth presets, citation styles
│
├── static/
│   └── index.html           # Dashboard UI
│
├── uploads/                 # Temporary uploaded PDFs
│
├── outputs/                 # Saved runs (JSON)
│
├── .env.example             # Environment variable template
│
└── requirements.txt         # Project dependencies
```

## Getting started
## Prerequisites
Python 3.10 to 3.12 (CrewAI may not install on newer versions)
A Gemini API key from Google AI Studio

## ⚙️ Installation & Setup
git clone https://github.com/chandana16-bit/ResearchAI
cd ResearchAI
### 1. Create a Virtual Environment

```bash
python -m venv .venv
```

### 2. Activate the Virtual Environment

**Windows PowerShell:**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

**Windows:**
```powershell
copy .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

### 5. Add Your Gemini API Key

Open the `.env` file and configure the following:

```env
MODEL=gemini/gemini-3.5-flash-lite
GEMINI_API_KEY=your_key_here
```

## Run
uvicorn app.main:app --reload
Open http://127.0.0.1:8000, enter a topic, pick a depth and sources, and click Start research.

## Using another provider
Change MODEL and set the matching key:

| Provider | Example MODEL | Key Variable |
|:---|:---|:---|
| Google Gemini | `gemini/gemini-3.5-flash-lite` | `GEMINI_API_KEY` |
| Groq | `groq/openai/gpt-oss-120b` | `GROQ_API_KEY` |
| Cerebras | `cerebras/gpt-oss-120b` | `CEREBRAS_API_KEY` |
| OpenRouter | `openrouter/openai/gpt-oss-120b:free` | `OPENROUTER_API_KEY` |

## Research depth

| Depth | Sources | Output Length | Best For |
|:---|:---:|:---:|:---|
| Quick | About 6–8 | Short | Fast overview, tight rate limits |
| Standard | About 10–12 | Medium | Everyday use |
| Deep | About 15–20 | Long | Fuller review |

## API Endpoints

| Method | Route | Purpose |
|:---:|:---|:---|
| `GET` | `/api/health` | Health check |
| `GET` | `/api/config` | Sources, depths, citation styles |
| `POST` | `/api/jobs` | Start a run (topic, draft, sources, depth, style, year_from, pdfs) |
| `GET` | `/api/jobs/{id}` | Job status, agent outputs and papers |
| `GET` | `/api/jobs/{id}/bibtex` | BibTeX file for the sources found |
| `GET` | `/api/history` | The ten most recent saved runs |

## Privacy and Security

- **Data Sharing:** Your research topic, idea text, and extracted text from uploaded PDFs are sent to Google Gemini for processing. Google may use prompts and outputs to improve its products, and human reviewers may review them. Do not submit confidential or personal material.
- **API Key Protection:** Keep your API key in `.env`. This file is listed in `.gitignore`; never commit it to GitHub. Commit only `.env.example`.
- **Local File Storage:** The `uploads/` and `outputs/` directories store your uploaded files and past research runs locally. Both directories are Git-ignored.

## Limitations

- **LLM Accuracy:** AI-generated output may contain errors. Verify every claim, citation, and DOI against the original source before academic use.
- **Match Percentage:** The match percentage displayed on paper cards represents keyword overlap with the research topic, not a paper quality score.
- **Similarity Screening:** Similarity results are screening indicators, not proof of originality or plagiarism.
- **Research Data Access:** Only abstracts and metadata returned by the selected databases are analyzed unless you upload the full-text PDF.
- **Concurrent Runs:** Only one research run is supported at a time per server instance. Free-tier API rate limits may slow down longer research runs.

## Troubleshooting

| Problem | Fix |
|:---|:---|
| `GEMINI_API_KEY` is missing | Put your real key in `.env` and restart the server |
| `429` or rate-limit errors | Use Quick depth, lower `MAX_RPM`, or wait a minute |
| `pip install` fails on CrewAI | Use Python 3.10 to 3.12 |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| Few or no papers from a source | A database may be rate-limiting; the run continues with the others |

## Acknowledgements
CrewAI, FastAPI, LiteLLM, and the open scholarly APIs of arXiv, OpenAlex, Semantic Scholar, Crossref, PubMed, Europe PMC and DBLP.
