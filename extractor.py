"""Use an LLM to read a paper and extract its *content*: methodology, entities, relations and verbatim source
sentences. All LLM requests of the program (reading papers, merging synonyms, topic summaries, answers) go
through this module.

Metadata (title, authors, year, venue, DOI, references) is NOT taken from the LLM; metadata.py looks it up
in scholarly databases. Only when the databases have nothing does the LLM fill in the title (need_title)
or the full reference list (need_refs).

No provider is built in: every task uses the model named in .env, written as a LiteLLM name
"provider/model" (e.g. gemini/..., openai/..., anthropic/..., ollama/...), so any provider LiteLLM supports
works. See TASK_MODELS, .env.example and the README, "Choosing the LLM for each task".
"""
import copy
import json
import os
import re
import threading
import time

# Fixed entity and relation types (for papers on algorithms, machine learning, LLMs and parts of the sciences)
ENTITY_TYPES = {
    "task": "research task / scientific problem or question, e.g. SOH estimation, oxidative degradation of amine sorbents",
    "theory": "theory, mechanism or physical model, e.g. transition state theory, radical autoxidation mechanism",
    "dataset": "dataset",
    "metric": "evaluation metric, e.g. RMSE, BLEU",
    "result": "concrete experimental result, e.g. 'RMSE 0.8% on NASA dataset'",
    "material": "material / chemical system (sciences), e.g. NMC811, graphite anode",
    "condition": "experimental condition, e.g. 25 °C, 1C charge rate",
    "concept": "other important concept",
}
NODE_TYPES = ["method"] + list(ENTITY_TYPES)  # methods are listed separately because they carry a methodology
RELATION_TYPES = {
    "based_on": "A is based on B",
    "improves_on": "A improves on B",
    "outperforms": "A outperforms B",
    "compared_with": "A is compared with B",
    "applied_to": "A is applied to task B",
    "evaluated_on": "A is evaluated on dataset B",
    "measured_by": "A is measured by metric B",
    "part_of": "A is part of B",
    "uses": "A uses B (material, tool, component)",
    "achieves": "A achieves result B",
    "under_condition": "A holds under condition B",
    "addresses_problem": "method A addresses (answers) problem / task B",
    "grounded_in": "method A is grounded in theory B",
    "explains": "theory A explains problem / phenomenon B",
}
# Roles a paper can play; a paper has one or more
PAPER_ROLES = {
    "problem": "poses or studies a scientific problem or phenomenon (e.g. how a material degrades)",
    "theory": "contributes theory, a mechanism or a physical model",
    "method": "proposes, develops or substantially improves a method, algorithm or workflow",
    "benchmark": "provides a dataset or benchmark",
    "review": "reviews or surveys a field",
}


# .env setting for the model of each LLM task; an empty setting falls back to KG_MODEL
TASK_MODELS = {
    "extract": "KG_MODEL",      # reading a paper (PDF) -> knowledge-graph facts; also used by the Batch API
    "canon": "CANON_MODEL",     # merging synonyms, background classes
    "cito": "CITO_MODEL",       # citation types (CiTO) and the cited finding each citing sentence is about
    "layer": "LAYER_MODEL",     # literature layer (segments.py): roles, approaches and sections of related papers
    "label": "LABEL_MODEL",     # what each paragraph is about (content_labels.py); empty = Claude Code labels
    "answer": "ANSWER_MODEL",   # "Cloud LLM" summary of found passages
    "deep": "DEEP_MODEL",       # PaperQA2 deep answer
}
# Old .env files gave a bare model name plus LLM_PROVIDER; map that to a LiteLLM provider prefix
_OLD_PROVIDERS = {"gemini": "gemini", "claude": "anthropic", "anthropic": "anthropic", "openai": "openai"}


class QuotaUsedUp(RuntimeError):
    """The quota of every candidate model is used up (daily limits): try again later."""


class NoModel(RuntimeError):
    """No model is set in .env for this task."""


def litellm_name(name: str) -> str:
    if "/" in name:
        return name
    prefix = _OLD_PROVIDERS.get(os.environ.get("LLM_PROVIDER", "").lower())
    return f"{prefix}/{name}" if prefix else name


def model(task: str = "extract") -> str:
    name = (os.environ.get(TASK_MODELS[task]) or os.environ.get("KG_MODEL") or "").strip()
    if not name:
        raise NoModel("No LLM is chosen yet: open .env in the program folder, set KG_MODEL (see .env.example), "
                      "then restart the program")
    return litellm_name(name)


def configured() -> bool:
    try:
        model()
        return True
    except NoModel:
        return False


def input_mode() -> str:
    """What the extraction model reads: "pdf" (the whole PDF file) or "text" (the paper's text from structure.py
    without references, acknowledgements and similar parts, see pipeline.paper_text). EXTRACT_INPUT in .env:
    pdf, text or auto (default). auto = pdf for Gemini, which bills a PDF page as one image (about 520 tokens,
    less than its text), and text for Claude and OpenAI, which bill every page as its text plus an image."""
    mode = os.environ.get("EXTRACT_INPUT", "auto").strip().lower()
    if mode in ("pdf", "text"):
        return mode
    return "pdf" if model().startswith(("gemini/", "vertex_ai/")) else "text"


def batch_supported() -> bool:
    """The Batch API is implemented for Gemini models (half price, results within 24 h)."""
    return configured() and model().startswith("gemini/")


def _str_list(description):
    return {"type": "array", "items": {"type": "string"}, "description": description}


def _obj(properties: dict, description=""):
    out = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    if description:
        out["description"] = description
    return out


def _array(item, description=""):
    out = {"type": "array", "items": item}
    if description:
        out["description"] = description
    return out


def build_schema(need_refs: bool, need_title: bool, approaches=None) -> dict:
    """approaches (a list, possibly empty; None = off): the text input marks paragraphs [¶n] and the output gets
    "paragraphs", the approach and role of each paragraph (paragraphs.py)."""
    s = {"type": "string"}
    page = {"type": "integer", "description": "1-based PDF page index"}
    props = {
        "summary": {"type": "string", "description": "2-3 sentence plain-language summary"},
        "research_field": s,
        "problem": {"type": "string", "description": "The research problem the paper addresses"},
        "roles": _array(_obj({
            "role": {"type": "string", "enum": list(PAPER_ROLES),
                     "description": "; ".join(f"{k} = {v}" for k, v in PAPER_ROLES.items())},
            "reason": {"type": "string", "description": "Why the paper plays this role (max 15 words)"},
            "evidence": {"type": "string", "description": "One sentence copied verbatim from the paper that shows this role"},
            "page": page,
        }), "Every role the paper plays (one or more), the main role first"),
        "keywords": _str_list("5-10 keywords"),
        "methods": _array(_obj({
            "name": {"type": "string", "description": "Short canonical name, e.g. 'Transformer'"},
            "description": s,
            "emphasis": {"type": "string", "enum": ["proposed", "core", "used", "baseline"],
                         "description": "proposed = new method of this paper; core = methodology the paper centres "
                                        "on or stresses; used = auxiliary tool; baseline = only compared against"},
            "key_idea": {"type": "string", "description": "1-2 sentences: the central idea of the method"},
            "steps": _str_list("Main steps of the methodology, only for proposed/core methods, else empty"),
        })),
        "entities": _array(_obj({
            "name": {"type": "string", "description": "Short canonical name"},
            "type": {"type": "string", "enum": list(ENTITY_TYPES),
                     "description": "; ".join(f"{k} = {v}" for k, v in ENTITY_TYPES.items())},
            "description": s,
        }), "Tasks, datasets, metrics, results, materials, conditions and concepts of the paper"),
        "contributions": _str_list("Main contributions"),
        "key_findings": _str_list("Key quantitative or qualitative results"),
        "limitations": _str_list("Limitations stated or evident"),
        "key_references": _array(_obj({
            "title": {"type": "string", "description": "Title exactly as in the reference list"},
            "importance": {"type": "string", "enum": ["foundational", "core", "baseline"],
                           "description": "foundational = classic/seminal work of the field; core = this paper "
                                          "directly builds on or extends it; baseline = compared against"},
            "reason": {"type": "string", "description": "Why it matters to this paper (max 15 words)"},
        }), "Only the references that matter most for this paper (usually 3-15)"),
        "relations": _array(_obj({
            "source": s,
            "source_type": {"type": "string", "enum": NODE_TYPES},
            "relation": {"type": "string", "enum": list(RELATION_TYPES),
                         "description": "; ".join(f"{k}: {v}" for k, v in RELATION_TYPES.items())},
            "target": s,
            "target_type": {"type": "string", "enum": NODE_TYPES},
            "evidence": {"type": "string", "description": "One sentence copied verbatim from the paper that supports this triple"},
            "page": page,
            "reference": {"type": "string", "description": "If the evidence sentence rests on a cited work, that work's "
                                                           "title exactly as in the reference list; empty when the triple "
                                                           "is this paper's own claim"},
        }), "Knowledge-graph triples between the methods and entities above"),
        "entity_mentions": _array(_obj({
            "entity": {"type": "string", "description": "Exactly the same name used elsewhere in this output"},
            "entity_type": {"type": "string", "enum": NODE_TYPES + ["keyword"]},
            "quote": {"type": "string", "description": "One sentence copied verbatim from the paper"},
            "page": page,
        }), "Where each method, entity and keyword is discussed in the paper"),
    }
    if need_refs:
        props["references"] = _array(_obj({
            "title": s, "authors": {"type": "string", "description": "e.g. 'Vaswani et al.'"}, "year": s,
        }), "Every entry of the reference list")
    if need_title:
        props["title"] = {"type": "string", "description": "The paper's title"}
    if approaches is not None:
        import paragraphs
        props["paragraphs"] = paragraphs.schema(approaches)
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def build_prompt(need_refs: bool, need_title: bool, text_input: bool = False, approaches=None) -> str:
    extra = ""
    if need_refs:
        extra += "\n- List every entry of the bibliography in `references`."
    if need_title:
        extra += "\n- Give the paper's title in `title`."
    if approaches is not None:
        import paragraphs
        extra += paragraphs.instructions(approaches)
    source = ("Read the paper's text below and fill in the schema. It was taken from the PDF: [Page n] marks where "
              "PDF page n begins, ## marks a section heading, "
              + ("[¶n] marks the start of paragraph n, " if approaches is not None else "")
              + "figure and table captions are included, figures "
              "themselves are not; parts that carry no content (acknowledgements, author information"
              + ("" if need_refs else ", references") + " ...) are left out."
              if text_input else "Read the attached paper and fill in the schema.")
    return f"""You are building a research knowledge graph for papers on algorithms, machine learning, LLMs and the natural sciences. {source}

- Use short, canonical names so the same thing gets the same name across papers (e.g. "BERT", not "the BERT model we use"; "NMC811", not "our cathode").
- For each method, say how much the paper emphasises it. For proposed and core methods, summarise the key idea and the main steps of the methodology.
- Put tasks, datasets, metrics, concrete results, materials/systems and experimental conditions into `entities` with the right type. Skip types that do not apply.
- In `roles`, give every role the paper plays, the main role first; a paper can have several (e.g. problem and theory for a mechanistic study, method and benchmark for a new algorithm with its dataset). The main role is what the paper mainly contributes.
- Put theories, mechanisms and physical models (e.g. transition state theory, a radical oxidation mechanism) into `entities` with type theory, and scientific problems or questions with type task.
- For relations, use only the given relation types and give 10-30 triples that capture what the paper claims (e.g. method X improves_on method Y, method X evaluated_on dataset Z, method X applied_to task T). Always state which method addresses_problem which problem, which theory a method is grounded_in, and which theory explains which problem, whenever the paper says so.
- For each relation, set `reference` to the title of the cited work it rests on when the evidence sentence cites one (e.g. "... as shown by [12]"); leave it empty when the relation is this paper's own finding.
- In key_references, list only the references that matter most; mark as foundational only genuinely classic, widely known works.
- For entity_mentions, give 1-3 places in the paper body for every method, entity and keyword. Every quote and every relation's evidence must be a single sentence copied character-for-character from the PDF text (no paraphrasing, no ellipsis), so it can be found by text search.
- Page numbers are the PDF page index starting at 1, not the printed page number.
- Do not invent anything; if something is not in the paper, use an empty string or empty list.{extra}"""


def parse_output(text: str, need_refs: bool, need_title: bool) -> dict:
    data = json.loads(text)
    # If the model left out a field, fill in an empty value so later code does not break
    for key, spec in build_schema(need_refs, need_title)["properties"].items():
        data.setdefault(key, [] if spec["type"] == "array" else "")
    return data


def without_additional_properties(schema):
    """Gemini schemas do not need additionalProperties; remove it to avoid incompatibilities."""
    schema = copy.deepcopy(schema)
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            node.pop("additionalProperties", None)
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return schema


def gemini_config(need_refs: bool, need_title: bool) -> dict:
    """Generation settings of Batch requests (Gemini API)."""
    return {"response_mime_type": "application/json",
            "response_json_schema": without_additional_properties(build_schema(need_refs, need_title)),
            "max_output_tokens": 65536}


def gemini_client(timeout_ms=None):
    from google import genai
    from google.genai import types
    options = types.HttpOptions(timeout=timeout_ms, retry_options=types.HttpRetryOptions(attempts=1)) \
        if timeout_ms else None
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY"), http_options=options)


# ---------- Requests through LiteLLM (any provider) ----------

# Provenance: the model that actually produced a piece of generated content (after any FALLBACK_MODELS step) is
# stored with it, so the UI and the MCP tools can show which model wrote what. Content stored before this was
# recorded shows UNKNOWN.
UNKNOWN = "unknown"
_used = threading.local()   # per thread: the model of the last successful request (complete, deep.py, llm_local)


def record_model(name: str):
    """Remember the model that just produced an answer in this thread (read with last_model)."""
    _used.name = name


def last_model() -> str:
    """The exact model id that answered the last successful LLM request of this thread ("" if none yet)."""
    return getattr(_used, "name", "") or ""


def last_usage() -> dict:
    """Token counts (prompt, completion, total) the provider reported for the last successful complete() of this
    thread ({} if none or not reported)."""
    return dict(getattr(_used, "usage", {}) or {})


def model_of(d, key: str = "model") -> str:
    """The stored model id of a dict (d[key]), or UNKNOWN for content stored before models were recorded."""
    return (d.get(key) if isinstance(d, dict) else None) or UNKNOWN


EXTRACT_TIMEOUT_S = 5 * 60  # wait at most 5 minutes per model for one paper, never hang forever
_skip_until = {}  # model name -> timestamp: models that failed recently are tried last


def candidate_models(task: str = "extract") -> list:
    """Models to try, in order: the task's model, then FALLBACK_MODELS from .env; recently failed ones go last."""
    fallbacks = [litellm_name(m.strip()) for m in os.environ.get("FALLBACK_MODELS", "").split(",") if m.strip()]
    first = model(task)
    names = [first] + [m for m in fallbacks if m != first]
    now = time.time()
    return sorted(names, key=lambda m: _skip_until.get(m, 0) > now)


def mark_quota_used(name):
    _skip_until[name] = time.time() + 3600


def _response_format(name, json_schema):
    if not json_schema:
        return None
    if name.startswith(("gemini/", "vertex_ai/")):  # Gemini schemas do not accept additionalProperties
        json_schema = without_additional_properties(json_schema)
    return {"type": "json_schema", "json_schema": {"name": "output", "schema": json_schema, "strict": True}}


# ---------- Optional token and cost monitoring (Langfuse) ----------

LANGFUSE_EU_HOST = "https://cloud.langfuse.com"
_tracing_on = None  # None = not set up yet; then True / False


def tracing_configured() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip() and os.environ.get("LANGFUSE_SECRET_KEY", "").strip())


def setup_tracing() -> bool:
    """When LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set in .env, every LiteLLM request (including
    PaperQA2's) reports its model, token counts, cost and duration to Langfuse. Prompts and answers are left out
    unless LANGFUSE_LOG_CONTENT=1, so no paper text leaves the computer for monitoring. Batch requests go through
    the Gemini SDK, not LiteLLM, and are not reported. Returns whether monitoring is on."""
    global _tracing_on
    if _tracing_on is not None:
        return _tracing_on
    _tracing_on = False
    if not tracing_configured():
        return False
    try:
        import opentelemetry.exporter.otlp.proto.http  # noqa: F401  (needed by LiteLLM's "langfuse_otel")
    except ImportError:
        print("Langfuse keys are set, but monitoring is off: run "
              "python -m pip install opentelemetry-exporter-otlp-proto-http")
        return False
    import litellm
    os.environ.setdefault("LANGFUSE_HOST", LANGFUSE_EU_HOST)  # LiteLLM would default to the US region
    litellm.turn_off_message_logging = os.environ.get("LANGFUSE_LOG_CONTENT", "").strip() != "1"
    if "langfuse_otel" not in litellm.callbacks:
        litellm.callbacks.append("langfuse_otel")
    _tracing_on = True
    return True


def _trace_metadata(task: str, label: str) -> dict:
    """Names and tags under which a request shows up in Langfuse (filter by task, search by paper)."""
    meta = {"generation_name": task, "trace_name": f"paper-kg {task}", "tags": ["paper-kg", task]}
    if label:
        meta["trace_metadata"] = {"paper": label}
        meta["trace_name"] += f": {label}"
    return meta


def complete(messages, task, json_schema=None, timeout_s=60, max_tokens=None, reasoning=None,
             on_try=lambda name: None, label: str = "") -> str:
    """One chat completion with the task's model; on overload / timeout / used-up quota the next model of
    FALLBACK_MODELS is tried. Returns the text (JSON text when json_schema is given); the model that answered is
    then last_model(). `label` (e.g. the PDF
    file name) only names the request in Langfuse."""
    import litellm
    litellm.drop_params = True  # settings a model does not support are left out instead of failing

    candidates = candidate_models(task)
    for i, name in enumerate(candidates):
        on_try(name)
        # OpenAI reasoning models (gpt-5, gpt-6, o-series; also through OpenAI-compatible endpoints such as RWTHgpt,
        # whose model names LiteLLM does not know) take max_completion_tokens instead of max_tokens
        reasoning_model = re.search(r"(^|/)(gpt-[5-9]|o\d)", name) and name.startswith("openai/")
        kwargs = {"response_format": _response_format(name, json_schema),
                  "max_completion_tokens" if reasoning_model else "max_tokens": max_tokens,
                  "reasoning_effort": reasoning,
                  "metadata": _trace_metadata(task, label) if setup_tracing() else None}
        try:
            response = litellm.completion(model=name, messages=messages, timeout=timeout_s, num_retries=0,
                                          **{k: v for k, v in kwargs.items() if v is not None})
        except litellm.RateLimitError as e:  # quota used up: skip this model for an hour
            mark_quota_used(name)
            if i == len(candidates) - 1:
                raise QuotaUsedUp("The LLM quota is used up for now (free quotas usually reset daily); "
                                   "try later or add FALLBACK_MODELS in .env") from e
        except (litellm.Timeout, litellm.ServiceUnavailableError, litellm.InternalServerError,
                litellm.APIConnectionError) as e:  # overloaded / timed out: skip for 10 minutes
            _skip_until[name] = time.time() + 600
            if i == len(candidates) - 1:
                raise RuntimeError("The LLM service is busy or not reachable right now; try again in a few minutes") from e
        except litellm.BadRequestError as e:
            # input the model cannot take (too long, or a PDF a text-only endpoint counts as text, e.g. RWTHgpt):
            # the next model may (Gemini reads PDFs); any other bad request is a real error
            if not re.search(r"too long|max_input_tokens|context.{0,20}(length|window)", str(e), re.I) or \
                    i == len(candidates) - 1:
                raise
        except litellm.AuthenticationError as e:
            raise RuntimeError("Invalid API key: open the .env file in the program folder, check the key for "
                               f"{name.split('/')[0]}, then restart the program") from e
        else:
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise RuntimeError("Output was cut off (paper too long)")
            if not choice.message.content:
                raise RuntimeError(f"The LLM returned no content (finish_reason={choice.finish_reason})")
            record_model(name)   # provenance: the candidate that answered, not just the configured one
            u = getattr(response, "usage", None)
            _used.usage = {k: getattr(u, k, None) for k in ("prompt_tokens", "completion_tokens", "total_tokens")} \
                if u else {}
            return choice.message.content


def generate_text(prompt: str, system: str = "", json_schema=None, timeout_ms=60_000, history=(),
                  task: str = "answer") -> str:
    """One plain text generation (answers, synonyms, topic summaries), with little reasoning for speed."""
    messages = ([{"role": "system", "content": system}] if system else []) + list(history) + \
        [{"role": "user", "content": prompt}]
    return complete(messages, task, json_schema, timeout_s=timeout_ms / 1000, reasoning="low")


def extract_paper(pdf_bytes: bytes, need_refs=False, need_title=False, on_status=lambda text: None,
                  label: str = "", text: str | None = None, approaches=None) -> dict:
    """Send the paper to the extraction model and return a dict that follows the schema: its text when `text` is
    given (input_mode() "text"), else the PDF file (the model must accept PDF input; Gemini, Claude and OpenAI
    models do). on_status reports progress to the UI; label (the file name) names the request in Langfuse."""
    import base64
    if not text:
        approaches = None   # paragraph labels need the [¶n] marks of the text input
    if text:
        messages = [{"role": "user", "content": build_prompt(need_refs, need_title, text_input=True,
                                                             approaches=approaches) +
                     "\n\n=== PAPER ===\n" + text}]
    else:
        pdf = "data:application/pdf;base64," + base64.b64encode(pdf_bytes).decode("ascii")
        messages = [{"role": "user", "content": [
            {"type": "file", "file": {"file_data": pdf}},
            {"type": "text", "text": build_prompt(need_refs, need_title)},
        ]}]
    text = complete(messages, "extract", build_schema(need_refs, need_title, approaches), timeout_s=EXTRACT_TIMEOUT_S,
                    max_tokens=64000, on_try=lambda name: on_status("The LLM is reading the paper..."), label=label)
    return {**parse_output(text, need_refs, need_title), "llm_model": last_model()}


def gemini_response_to_dict(response, need_refs, need_title, llm_model: str = "") -> dict:
    """A Batch result (Gemini API response) -> dict. llm_model: the model the batch was submitted to."""
    from google.genai import types
    finish = response.candidates[0].finish_reason if response.candidates else None
    if finish == types.FinishReason.MAX_TOKENS:
        raise RuntimeError("Output was cut off (paper too long)")
    if not response.text:
        raise RuntimeError(f"The LLM returned no content (finish_reason={finish})")
    return {**parse_output(response.text, need_refs, need_title), "llm_model": llm_model or UNKNOWN}


# ---------- Batch (half price, up to 24 hours) ----------

class BatchUnavailable(Exception):
    """This API key cannot use Batch (usually the free tier; enable billing in AI Studio)."""


def submit_gemini_batch(items: list) -> str:
    """items: [{"path", "need_refs", "need_title"}]. Uploads the PDFs, submits one batch, returns its name."""
    from google.genai import errors

    client = gemini_client()
    requests = []
    for item in items:
        uploaded = client.files.upload(file=str(item["path"]), config={"mime_type": "application/pdf"})
        requests.append({
            "contents": [{"role": "user", "parts": [
                {"file_data": {"file_uri": uploaded.uri, "mime_type": "application/pdf"}},
                {"text": build_prompt(item["need_refs"], item["need_title"])},
            ]}],
            "config": gemini_config(item["need_refs"], item["need_title"]),
        })
    try:
        job = client.batches.create(model=model().split("/", 1)[1], src=requests, config={"display_name": "paper-kg"})
    except errors.ClientError as e:
        if e.code in (400, 403) and ("PRECONDITION" in str(e) or "billing" in str(e).lower()):
            raise BatchUnavailable(str(e)) from e
        raise
    return job.name


def poll_gemini_batch(name: str):
    """Returns (state, results or None). Results are in submission order; each is a response or an Exception."""
    job = gemini_client().batches.get(name=name)
    state = job.state.name
    if state != "JOB_STATE_SUCCEEDED":
        return state, None
    results = []
    for r in job.dest.inlined_responses:
        results.append(r.response if r.response else RuntimeError(f"This paper failed in the Batch: {r.error}"))
    return state, results
