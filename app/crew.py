"""Five-agent CrewAI workflow with explicit sequential handoffs."""
from crewai import Agent, Task, Crew, Process, LLM

from .config import (DEFAULT_DEPTH, DEFAULT_STYLE, DEPTHS, MAX_RPM, MODEL, TEMPERATURE,
                     llm_kwargs, validate_llm_config)
from .tools import academic_search, web_search, read_pdf, novelty_check

STAGES = [
    ("scout", "Literature Scout"),
    ("analyst", "PDF & Paper Analyst"),
    ("synthesizer", "Synthesis Strategist"),
    ("auditor", "Novelty & Similarity Auditor"),
    ("writer", "Literature Review Writer"),
]


def build_crew(topic: str, pdfs: list[str], draft: str, on_stage, options: dict | None = None):
    options = options or {}
    depth = DEPTHS.get(options.get("depth"), DEPTHS[DEFAULT_DEPTH])
    style = options.get("style") or DEFAULT_STYLE
    year_from = options.get("year_from")

    validate_llm_config()
    llm = LLM(model=MODEL, temperature=TEMPERATURE, **llm_kwargs())

    def make_agent(role, goal, backstory, tools=None):
        return Agent(role=role, goal=goal, backstory=backstory, tools=tools or [],
                     llm=llm, allow_delegation=False, verbose=False)

    scout = make_agent(
        "Literature Scout", f"Find credible, relevant research for: {topic}",
        "You are a meticulous academic research librarian. Prefer primary papers, include stable URLs, DOIs and publication metadata, distinguish peer-reviewed work from preprints, and never invent citations.",
        [academic_search, web_search])
    analyst = make_agent(
        "PDF & Paper Analyst", "Extract structured evidence from retrieved papers and uploaded PDFs.",
        "You are a critical methods reviewer. Report only what the source supports; identify problem, method, dataset, evaluation, results and limitations.",
        [read_pdf])
    synthesizer = make_agent(
        "Synthesis Strategist", "Build a cross-paper synthesis, comparison matrix and research-gap map.",
        "You are a research-methodology specialist. Separate consensus, disagreement, limitations and genuinely evidenced gaps.")
    auditor = make_agent(
        "Novelty & Similarity Auditor", "Assess overlap between the proposed idea and retrieved literature.",
        "You are a skeptical originality reviewer. Similarity metrics are screening signals, never proof of plagiarism or novelty. Cite closest matches and state uncertainty.",
        [novelty_check, academic_search])
    writer = make_agent(
        "Literature Review Writer", "Draft a rigorous, coherent and source-grounded literature review.",
        "You are an academic editor. Use only references supplied in prior stages, attach citations to factual claims, and mark evidence gaps rather than fabricating details.")

    pdf_note = "\n".join(pdfs) if pdfs else "No PDFs uploaded."
    idea = draft.strip() or f"A proposed research study on {topic}."
    since = f" Prefer papers published in {year_from} or later." if year_from else ""
    limit = f" Keep your answer under {depth['words']} words."
    tasks = []
    tasks.append(Task(
        description=f"""Research the topic: {topic}
Call academic_search several times with different, complementary queries (core terms, synonyms, methods, applications). Use web_search only for surveys or pages the scholarly databases miss. Identify {depth['sources']} relevant sources where possible.{since} Return title, authors, year, venue/status, DOI or stable URL, citation count if known, research question, and relevance. Clearly flag missing metadata and preprints. Keep each source entry short (about 40 words).""",
        expected_output="Ranked source register with traceable URLs/DOIs and short relevance notes.", agent=scout,
        callback=lambda out: on_stage("scout", out.raw)))

    tasks.append(Task(
        description=f"""Analyze the strongest sources identified by the Literature Scout and these uploaded PDF paths:
{pdf_note}
Use read_pdf on each uploaded PDF. For each source, extract: objective/problem, method/model, dataset, evaluation metrics, key findings, limitations, and evidence location/page when available. Do not claim to have read full text when only an abstract or snippet is available.{limit}""",
        expected_output="Structured source-by-source evidence notes, with explicit coverage limitations.", agent=analyst,
        context=[tasks[0]], callback=lambda out: on_stage("analyst", out.raw)))

    tasks.append(Task(
        description=f"""Using the source register and evidence notes, synthesize the field. Create 3-6 themes, a compact comparison table, areas of agreement, conflicting findings, methodological weaknesses, and research gaps. Each point must be traceable to earlier sources.{limit}""",
        expected_output="Thematic synthesis, comparison matrix, consensus/contradiction analysis and evidence-backed gaps.", agent=synthesizer,
        context=[tasks[0], tasks[1]], callback=lambda out: on_stage("synthesizer", out.raw)))

    tasks.append(Task(
        description=f"""Assess the proposed research idea against the retrieved literature:
{idea}
Use novelty_check on the idea and key contribution statements. Report nearest matches, similarity signals, overlapping concepts/phrases, what appears differentiated, uncertainty, and practical ways to sharpen the contribution. Never label the work plagiarized or guaranteed novel based on automated scores.{limit}""",
        expected_output="Cautious novelty-screening report with nearest sources, metric caveats and positioning suggestions.", agent=auditor,
        context=[tasks[0], tasks[2]], callback=lambda out: on_stage("auditor", out.raw)))

    tasks.append(Task(
        description=f"""Write a complete literature review of about {depth['writer_words']} words using only the sources and evidence from the previous handoffs. Structure: title, introduction/background, thematic literature sections, critical comparison, research gaps, positioning of the proposed idea, conclusion, and references. Use {style} in-text citations and format the reference list in {style} style, including URLs/DOIs where supplied. Do not fabricate missing bibliographic details; label them [metadata not available].""",
        expected_output=f"Polished Markdown literature review with {style} citations and a traceable reference list.", agent=writer,
        context=[tasks[0], tasks[1], tasks[2], tasks[3]], callback=lambda out: on_stage("writer", out.raw)))

    crew_kwargs = {"max_rpm": MAX_RPM} if MAX_RPM > 0 else {}
    return Crew(agents=[scout, analyst, synthesizer, auditor, writer], tasks=tasks,
                process=Process.sequential, verbose=False, **crew_kwargs)
