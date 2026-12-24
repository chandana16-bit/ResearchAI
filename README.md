# Research AI - Multi Agent Research Paper Assistant

From research question to literature review. Five CrewAI agents (Literature Scout, PDF & Paper Analyst,
Synthesis Strategist, Novelty & Similarity Auditor, Literature Review Writer) search 7 scholarly databases,
read your PDFs, map research gaps, screen your idea for overlap and write a cited review.

It uses a **Google Gemini API** (`gemini-3.5-flash-lite`) instead of a local model, so runs are much faster
and need no GPU.

## Features
- Dashboard UI: progress, live agent log, ranked papers, agent reports and research insights
- Research depth presets: Quick / Standard / Deep
- Citation style: APA, IEEE, MLA, Harvard
- "Published since" year filter
- 7 sources: arXiv, OpenAlex, Semantic Scholar, Crossref (default) + PubMed, Europe PMC, DBLP
- "Sources found" table and BibTeX export
- Saved run history (reopen past runs after a restart)
- Print / Save as PDF, Markdown download, light/dark toggle

## Run
1. Get a free key at https://aistudio.google.com/apikey
2. Open `.env` and set `GEMINI_API_KEY=your_key` (never commit this file)
3. Python 3.10-3.12 recommended:
```
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn app.main:app --reload
```
4. Open http://127.0.0.1:8000

## Switching provider
Edit `MODEL` and the matching key in `.env` (see `.env.example`): other Gemini models, Groq, Cerebras or OpenRouter.
Free-tier limits and model ids change; check the provider's dashboard. If you hit rate limits,
choose **Quick** depth or lower `MAX_RPM`.

## Privacy
Your topic, idea text and extracted PDF text are sent to Google. On the Gemini free tier Google may use prompts and outputs to improve its products and human reviewers may read them, so do not submit confidential or personal material.

Similarity scores are screening signals, not proof of originality. Verify every citation.
