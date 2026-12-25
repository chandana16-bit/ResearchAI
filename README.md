# Research AI - Multi Agent Research Paper Assistant

From research question to literature review. Research AI is a multi-agent research paper assistant that searches seven scholarly databases, reads your PDFs, compares the papers, screens your idea against existing work and drafts a cited literature review. 

It uses a **Google Gemini API** (`gemini-3.5-flash-lite`) instead of a local model, so runs are much faster
and need no GPU.

## Features
-Five specialist agents working in sequence (see below)\n
-Seven sources: arXiv, OpenAlex, Semantic Scholar, Crossref (on by default), plus PubMed, Europe PMC and DBLP\n
-PDF analysis: upload your own papers (up to 20 MB total)
-Novelty screening: TF-IDF cosine similarity and phrase-overlap check of your idea against retrieved papers
-Research depth presets: Quick, Standard or Deep
-Citation styles: APA, IEEE, MLA, Harvard
-Year filter: "published since"
-Dashboard UI: progress tracker, live agent log, ranked paper cards, per-agent reports and insight charts (timeline, sources, venues)
-Exports: Markdown, BibTeX, print / save as PDF
-Saved runs: finished runs are stored in outputs/ and can be reopened after a restart
-Light and dark themes
-Rate-limit friendly: request throttling (MAX_RPM) and automatic retries for free-tier limits

## How it works
# Agent	Job
1	Literature Scout: Queries the selected databases and builds a ranked source register
2	PDF & Paper Analyst: Extracts problem, method, data, results and limitations from papers and uploaded PDFs
3	Synthesis Strategist:	Builds themes, a comparison matrix and evidence-backed research gaps
4	Novelty & Similarity Auditor: Screens your idea against the retrieved literature
5	Literature Review Writer: Writes the final review with citations and a reference list

Each agent receives the previous agents' output as context. The backend runs one research job at a time and the UI polls its status.
Browser (static/index.html)
   |  REST + polling
FastAPI (app/main.py)  ->  CrewAI crew (app/crew.py)  ->  Gemini via LiteLLM
                                   |
                           Tools (app/tools.py): academic search, web search,
                           PDF reader, novelty check, BibTeX export

## Working structure
## End-to-end flow

## Project structure

ResearchAIAgent/
├── app/
│   ├── main.py      # FastAPI routes, job handling, saved runs
│   ├── crew.py      # agents, tasks and crew definition
│   ├── tools.py     # search sources, PDF reader, novelty check, BibTeX
│   └── config.py    # settings, depth presets, citation styles
├── static/index.html  # dashboard UI
├── uploads/           # temporary uploaded PDFs
├── outputs/           # saved runs (JSON)
├── .env.example
└── requirements.txt

## Getting started
## Prerequisites
Python 3.10 to 3.12 (CrewAI may not install on newer versions)
A Gemini API key from Google AI Studio

## Install
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
  
python -m venv .venv
Windows PowerShell:  .venv\Scripts\Activate.ps1
macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env

Open .env and set your key:
MODEL=gemini/gemini-3.5-flash-lite
GEMINI_API_KEY=your_key_here

## Run
uvicorn app.main:app --reload
Open http://127.0.0.1:8000, enter a topic, pick a depth and sources, and click Start research.

## Using another provider
Change MODEL and set the matching key:
## Provider	            Example MODEL	                            Key variable
  Google Gemini	        gemini/gemini-3.5-flash-lite	            GEMINI_API_KEY
  Groq	                groq/openai/gpt-oss-120b	                GROQ_API_KEY
  Cerebras	            cerebras/gpt-oss-120b	                    CEREBRAS_API_KEY
  OpenRouter	          openrouter/openai/gpt-oss-120b:free	      OPENROUTER_API_KEY

## Research depth
## Depth	        Sources            	Output length       Best for
   Quick	        about 6 to 8       	short	              fast overview, tight rate limits
   Standard     	about 10 to 12	    medium	            everyday use
   Deep	          about 15 to 20	    long	              fuller review

## API
## Method	     Route	                  Purpose
   GET	       /api/health              Health check
   GET	       /api/config	            Sources, depths, citation styles
   POST	       /api/jobs	              Start a run (topic, draft, sources, depth, style, year_from, pdfs)
   GET	       /api/jobs/{id}	          Job status, agent outputs and papers
   GET	       /api/jobs/{id}/bibtex	  BibTeX file for the sources found
   GET	       /api/history	            The ten most recent saved runs

## Privacy and security 
-Your topic, idea text and the extracted text of uploaded PDFs are sent to Google. On the Gemini, Google may use prompts and outputs to improve its products and    human reviewers may read them. Do not submit confidential or personal material.
-Keep your API key in .env. It is listed in .gitignore; never commit it. Commit .env.example only.
-uploads/ and outputs/ hold your files and past runs locally and are also git-ignored.

## Limitations
-LLM output can contain errors. Verify every claim, citation and DOI against the original source before academic use.
-The match % shown on paper cards is keyword overlap with the topic, not a quality score.
-Similarity results are screening signals, not proof of originality or plagiarism.
-Only the abstracts and metadata that the databases return are read, unless you upload the PDF.
-One research run at a time per server instance; free-tier rate limits can slow long runs.

## Troubleshooting
## Problem	                           Fix
   GEMINI_API_KEY is missing	         Put your real key in .env and restart the server
   429 or rate-limit errors	           Use Quick depth, lower MAX_RPM, or wait a minute
   pip install fails on CrewAI	       Use Python 3.10 to 3.12
   PowerShell blocks Activate.ps1	     Run Set-ExecutionPolicy -Scope CurrentUser RemoteSigned once
   Few or no papers from a source      A database may be rate-limiting; the run continues with the others

   ## Acknowledgements
   CrewAI, FastAPI, LiteLLM, and the open scholarly APIs of arXiv, OpenAlex, Semantic Scholar, Crossref, PubMed, Europe PMC and DBLP.
