"""Research tools: multi-source academic search, web search, PDF extraction and similarity screening."""
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from crewai.tools import tool
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import CONTACT_EMAIL, DEFAULT_DEPTH, DEPTHS, SEMANTIC_SCHOLAR_API_KEY

# --------------------------------------------------------------------------- corpus and paper log
CORPUS = []          # text used by novelty_check
SOURCE_LOG = []      # slim records of every paper found, shown in the UI and exported as BibTeX
_LOCK = Lock()


def reset_corpus():
    with _LOCK:
        CORPUS.clear()
        SOURCE_LOG.clear()


def add_to_corpus(source, text):
    if text and text.strip():
        with _LOCK:
            CORPUS.append({"source": source, "text": text[:30000]})


def _key(rec):
    return rec.get("doi") or re.sub(r"\W+", "", (rec.get("title") or "").lower())


def log_papers(records):
    """Remember each distinct paper found during the run (without abstracts, to keep job status small)."""
    with _LOCK:
        seen = {_key(r) for r in SOURCE_LOG}
        for rec in records:
            k = _key(rec)
            if k and k not in seen:
                seen.add(k)
                SOURCE_LOG.append({f: rec.get(f) for f in
                                   ("title", "authors", "year", "venue", "doi", "url", "citations", "source")})


def get_papers():
    with _LOCK:
        return [dict(r) for r in SOURCE_LOG]


# --------------------------------------------------------------------------- run options
ACTIVE_SOURCES = []
LIMITS = dict(DEPTHS[DEFAULT_DEPTH])
YEAR_FROM = None


def set_run_options(sources=None, depth=DEFAULT_DEPTH, year_from=None):
    """Apply the sources, depth preset and year filter chosen for the current run."""
    global YEAR_FROM
    chosen = [k for k in (sources or []) if k in SOURCES]
    ACTIVE_SOURCES[:] = chosen or [k for k, v in SOURCES.items() if v[3]]
    LIMITS.clear()
    LIMITS.update(DEPTHS.get(depth, DEPTHS[DEFAULT_DEPTH]))
    YEAR_FROM = year_from


# --------------------------------------------------------------------------- http helpers
USER_AGENT = "ResearchAIAgent/4.0" + (f" (mailto:{CONTACT_EMAIL})" if CONTACT_EMAIL else "")


def _get(url, headers=None, timeout=20):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _json(url, headers=None):
    return json.loads(_get(url, headers))


def _clean(text):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def _record(source, title, authors, year, venue, abstract, url, doi="", citations=None):
    return {
        "title": _clean(title),
        "authors": [a for a in (authors or []) if a][:6],
        "year": str(year or "")[:4],
        "venue": _clean(venue),
        "abstract": _clean(abstract),
        "url": url or (f"https://doi.org/{doi}" if doi else ""),
        "doi": (doi or "").lower().replace("https://doi.org/", ""),
        "citations": citations,
        "source": source,
    }


# --------------------------------------------------------------------------- individual sources
def _search_arxiv(query, n):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": f"all:{query}", "max_results": n, "sortBy": "relevance"})
    root = ET.fromstring(_get(url, timeout=25))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for entry in root.findall("a:entry", ns):
        get = lambda tag: _clean(entry.findtext(f"a:{tag}", "", ns))
        out.append(_record("arXiv", get("title"), [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)],
                           get("published"), "arXiv preprint", get("summary"), get("id")))
    return out


def _search_openalex(query, n):
    params = {"search": query, "per-page": n,
              "select": "title,authorships,publication_year,doi,id,primary_location,abstract_inverted_index,cited_by_count"}
    if CONTACT_EMAIL:
        params["mailto"] = CONTACT_EMAIL
    data = _json("https://api.openalex.org/works?" + urllib.parse.urlencode(params))
    out = []
    for w in data.get("results", []):
        inverted = w.get("abstract_inverted_index") or {}
        positions = sorted((pos, word) for word, places in inverted.items() for pos in places)
        abstract = " ".join(word for _, word in positions)
        location = w.get("primary_location") or {}
        venue = ((location.get("source") or {}).get("display_name")) or ""
        authors = [(a.get("author") or {}).get("display_name") for a in w.get("authorships", [])]
        out.append(_record("OpenAlex", w.get("title"), authors, w.get("publication_year"), venue, abstract,
                           w.get("doi") or w.get("id"), w.get("doi") or "", w.get("cited_by_count")))
    return out


def _search_semantic_scholar(query, n):
    params = urllib.parse.urlencode({"query": query, "limit": n,
                                     "fields": "title,authors,year,venue,abstract,externalIds,url,citationCount"})
    headers = {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}
    data = _json("https://api.semanticscholar.org/graph/v1/paper/search?" + params, headers)
    out = []
    for p in data.get("data", []):
        doi = (p.get("externalIds") or {}).get("DOI", "")
        out.append(_record("Semantic Scholar", p.get("title"), [a.get("name") for a in p.get("authors", [])],
                           p.get("year"), p.get("venue"), p.get("abstract"), p.get("url"), doi, p.get("citationCount")))
    return out


def _search_crossref(query, n):
    params = {"query": query, "rows": n,
              "select": "title,author,issued,DOI,container-title,URL,abstract,is-referenced-by-count"}
    if CONTACT_EMAIL:
        params["mailto"] = CONTACT_EMAIL
    data = _json("https://api.crossref.org/works?" + urllib.parse.urlencode(params))
    out = []
    for w in data.get("message", {}).get("items", []):
        authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in w.get("author", [])]
        parts = ((w.get("issued") or {}).get("date-parts") or [[None]])[0]
        out.append(_record("Crossref", (w.get("title") or [""])[0], authors, parts[0] if parts else "",
                           (w.get("container-title") or [""])[0], w.get("abstract"), w.get("URL"),
                           w.get("DOI", ""), w.get("is-referenced-by-count")))
    return out


def _search_pubmed(query, n):
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    ids = _json(base + "esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "term": query, "retmax": n, "retmode": "json"}))["esearchresult"]["idlist"]
    if not ids:
        return []
    root = ET.fromstring(_get(base + "efetch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}), timeout=25))
    out = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID", "")
        authors = [f"{a.findtext('ForeName', '')} {a.findtext('LastName', '')}".strip() for a in art.findall(".//Author")]
        year = art.findtext(".//JournalIssue/PubDate/Year") or (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4]
        doi = next((i.text for i in art.findall(".//ArticleId") if i.get("IdType") == "doi"), "")
        abstract = " ".join("".join(t.itertext()) for t in art.findall(".//Abstract/AbstractText"))
        out.append(_record("PubMed", "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else "",
                           authors, year, art.findtext(".//Journal/Title", ""), abstract,
                           f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", doi or ""))
    return out


def _search_europe_pmc(query, n):
    data = _json("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        {"query": query, "format": "json", "pageSize": n, "resultType": "core"}))
    out = []
    for r in data.get("resultList", {}).get("result", []):
        authors = [a.strip() for a in (r.get("authorString") or "").rstrip(".").split(",")]
        out.append(_record("Europe PMC", r.get("title"), authors, r.get("pubYear"), r.get("journalTitle"),
                           r.get("abstractText"), f"https://europepmc.org/article/{r.get('source')}/{r.get('id')}",
                           r.get("doi", ""), r.get("citedByCount")))
    return out


def _search_dblp(query, n):
    data = _json("https://dblp.org/search/publ/api?" + urllib.parse.urlencode({"q": query, "format": "json", "h": n}))
    hits = (data.get("result", {}).get("hits", {}) or {}).get("hit", []) or []
    out = []
    for h in hits:
        info = h.get("info", {})
        raw = (info.get("authors") or {}).get("author", [])
        raw = [raw] if isinstance(raw, dict) else raw
        authors = [a.get("text") if isinstance(a, dict) else a for a in raw]
        out.append(_record("DBLP", info.get("title"), authors, info.get("year"), info.get("venue"), "",
                           info.get("ee") or info.get("url"), info.get("doi", "")))
    return out


# key -> (label, description, function, on by default)
SOURCES = {
    "arxiv": ("arXiv", "Preprints in physics, maths, CS and more", _search_arxiv, True),
    "openalex": ("OpenAlex", "250M+ scholarly works across all fields", _search_openalex, True),
    "semantic_scholar": ("Semantic Scholar", "AI-ranked papers with citation counts", _search_semantic_scholar, True),
    "crossref": ("Crossref", "DOI metadata from publishers", _search_crossref, True),
    "pubmed": ("PubMed", "Biomedical and life-science literature", _search_pubmed, False),
    "europe_pmc": ("Europe PMC", "Life-science papers and preprints", _search_europe_pmc, False),
    "dblp": ("DBLP", "Computer-science bibliography", _search_dblp, False),
}
ACTIVE_SOURCES[:] = [k for k, v in SOURCES.items() if v[3]]


def source_catalog():
    return [{"key": k, "label": v[0], "description": v[1], "default": v[3]} for k, v in SOURCES.items()]


def _merge(batches):
    """Interleave results from each source and merge duplicates (same DOI or same title)."""
    index, merged = {}, []
    for rank in range(max((len(b) for b in batches), default=0)):
        for batch in batches:
            if rank >= len(batch):
                continue
            rec = batch[rank]
            if not rec["title"]:
                continue
            keys = [k for k in (rec["doi"], re.sub(r"\W+", "", rec["title"].lower())) if k]
            existing = next((index[k] for k in keys if k in index), None)
            if existing is None:
                merged.append(rec)
                existing = rec
            else:  # same paper from another source: keep the first record, fill its gaps
                for field in ("doi", "venue", "abstract", "year", "citations"):
                    if not existing[field] and rec[field]:
                        existing[field] = rec[field]
                if rec["source"] not in existing["source"]:
                    existing["source"] += f", {rec['source']}"
            for k in keys:
                index[k] = existing
    return merged


def _since(rec):
    """True if the paper passes the 'published since' filter (papers with no year are kept)."""
    if not YEAR_FROM or not rec["year"].isdigit():
        return True
    return int(rec["year"]) >= YEAR_FROM


def run_academic_search(query):
    """Query all active sources in parallel; return (records, per-source status)."""
    per_source = LIMITS["per_source"]

    def run(key):
        try:
            return key, SOURCES[key][2](query, per_source), "ok"
        except Exception as exc:
            return key, [], f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=max(1, len(ACTIVE_SOURCES))) as pool:
        results = list(pool.map(run, list(ACTIVE_SOURCES)))
    status = {SOURCES[k][0]: (f"{len(recs)} results" if msg == "ok" else f"unavailable ({msg})") for k, recs, msg in results}
    records = [r for r in _merge([recs for _, recs, _ in results]) if _since(r)]
    return records[:LIMITS["max_results"]], status


# --------------------------------------------------------------------------- BibTeX export
def _bib(text):
    text = re.sub(r"[{}\\]", "", str(text or ""))
    return re.sub(r"([&%#_$])", r"\\\1", text)


def to_bibtex(papers):
    """Turn the papers found during a run into a BibTeX file."""
    entries, used = [], set()
    for p in papers:
        authors = p.get("authors") or []
        last = re.sub(r"\W+", "", (authors[0].split()[-1] if authors else "anon")).lower() or "anon"
        word = re.sub(r"\W+", "", ((p.get("title") or "paper").split() or ["paper"])[0]).lower() or "paper"
        base = f"{last}{p.get('year') or 'nd'}{word}"
        key, n = base, 1
        while key in used:
            n += 1
            key = f"{base}{n}"
        used.add(key)
        kind = "article" if p.get("venue") and "preprint" not in p["venue"].lower() else "misc"
        fields = [("title", p.get("title")), ("author", " and ".join(authors)), ("year", p.get("year")),
                  ("journal" if kind == "article" else "howpublished", p.get("venue")),
                  ("doi", p.get("doi")), ("url", p.get("url"))]
        body = ",\n".join(f"  {name} = {{{_bib(value) if name not in ('doi', 'url') else value}}}"
                          for name, value in fields if value)
        entries.append(f"@{kind}{{{key},\n{body}\n}}")
    return "\n\n".join(entries) + ("\n" if entries else "")


# --------------------------------------------------------------------------- agent tools
@tool("academic_search")
def academic_search(query: str) -> str:
    """Search several scholarly databases at once (arXiv, OpenAlex, Semantic Scholar, Crossref and optionally PubMed, Europe PMC, DBLP). Returns merged, de-duplicated papers with title, authors, year, venue, DOI, URL, citation count and abstract."""
    records, status = run_academic_search(query)
    log_papers(records)
    for rec in records:
        add_to_corpus(rec["url"] or rec["title"], f"{rec['title']}. {rec['abstract']}")
        rec["abstract"] = rec["abstract"][:LIMITS["abstract_chars"]]
    return json.dumps({"query": query, "sources": status, "papers": records}, ensure_ascii=False)


@tool("arxiv_search")
def arxiv_search(query: str) -> str:
    """Search arXiv only and return paper titles, authors, years, abstracts and canonical links."""
    try:
        records = [r for r in _search_arxiv(query, 8) if _since(r)]
    except Exception as exc:
        return f"arXiv search unavailable: {type(exc).__name__}: {exc}"
    log_papers(records)
    for rec in records:
        add_to_corpus(rec["url"], f"{rec['title']}. {rec['abstract']}")
    return json.dumps(records, ensure_ascii=False)


@tool("web_search")
def web_search(query: str) -> str:
    """Search the public web for surveys, project pages and research news that scholarly databases may miss. Returns titles, URLs and snippets."""
    try:
        from ddgs import DDGS
        rows = list(DDGS().text(query, max_results=8))
    except Exception as exc:
        return f"Web search unavailable: {type(exc).__name__}: {exc}"
    results = []
    for row in rows:
        title, url, body = row.get("title", ""), row.get("href", ""), row.get("body", "")
        add_to_corpus(url or title, f"{title}. {body}")
        results.append({"title": title, "url": url, "snippet": body})
    return json.dumps(results, ensure_ascii=False)


@tool("read_pdf")
def read_pdf(path: str) -> str:
    """Extract text from one uploaded PDF path. Reports page count and extracted text; scanned image-only PDFs may need OCR."""
    try:
        reader = PdfReader(path)
        pages = [(p.extract_text() or "") for p in reader.pages]
        text = "\n".join(pages)
    except Exception as exc:
        return f"Could not read PDF {path}: {type(exc).__name__}: {exc}"
    words = text.split()
    for start in range(0, len(words), 220):
        add_to_corpus(f"{path} (text chunk {start // 220 + 1})", " ".join(words[start:start + 260]))
    return json.dumps({"file": re.split(r"[\\/]", path)[-1], "pages": len(reader.pages),
                       "extracted_characters": len(text), "text": text[:LIMITS["pdf_chars"]]}, ensure_ascii=False)


def _shingles(text, n=5):
    tokens = re.findall(r"\w+", text.lower())
    return {" ".join(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


@tool("novelty_check")
def novelty_check(claim_text: str) -> str:
    """Screen a research idea against the retrieved scholarly/web/PDF corpus using TF-IDF cosine similarity and 5-word phrase overlap. This is not a plagiarism verdict."""
    with _LOCK:
        corpus = list(CORPUS)
    if not corpus:
        return "No comparison corpus is available yet. Search literature and read PDFs first."
    documents = [item["text"] for item in corpus]
    try:
        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform([claim_text] + documents)
        scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
    except ValueError:
        return "Not enough comparable text to calculate similarity."
    claim_shingles = _shingles(claim_text)
    ranked = sorted(range(len(corpus)), key=lambda i: float(scores[i]), reverse=True)[:8]
    matches = []
    for i in ranked:
        source_shingles = _shingles(corpus[i]["text"])
        overlap = len(claim_shingles & source_shingles) / max(len(claim_shingles), 1)
        matches.append({"source": corpus[i]["source"], "tfidf_cosine_similarity": round(float(scores[i]), 3),
                        "five_word_phrase_overlap": round(overlap, 3)})
    return json.dumps({"interpretation": "Exploratory similarity screening only; manually inspect sources and do not treat scores as proof of originality or plagiarism.",
                       "matches": matches}, ensure_ascii=False)
