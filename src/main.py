# main.py
"""
Main humanizer pipeline. Uses tests.run_chunk_tests and tests.numbers_preserved.
Save alongside tests.py and run `python main.py`.
"""

import os
import time
import re
import json
import random
from pathlib import Path
from typing import List
import requests

# import test-suite functions
import tests
from tests import numbers_preserved, run_chunk_tests

# ---------- optional libs ----------
try:
    from nltk import sent_tokenize as _nltk_sent_tokenize
    SENT_TOKENIZE_AVAILABLE = True
except Exception:
    SENT_TOKENIZE_AVAILABLE = False

try:
    import textstat
except Exception:
    textstat = None

# ---------- user settings ----------
LMSTUDIO_API_URL = "http://127.0.0.1:11434"
MODEL = "mistralai/mistral-7b-instruct-v0.3"
API_KEY = None

INPUT_DIR = Path("./inputs")
OUTPUT_DIR = Path("./outputs")
FAILED_DIR = Path("./failed")
LOG_PATH = Path("./humanizer_log.txt")

WORDS_PER_CHUNK = 200

TEMPERATURE = 0.5
TOP_P = 0.9
MAX_NEW_TOKENS = 1024
RETRIES = 3
MAX_ATTEMPTS_PER_CHUNK = 5
SLEEP_BETWEEN = 0.4

TEST_PASS_THRESHOLD = 0.75
PROMPT_TEMPLATE = """
You are rewriting the given text as if you were a real first-year university student who writes in a natural, slightly imperfect, and authentically human academic style. 
Your task is not simply to paraphrase but to transform the passage so that it truly resembles human thinking, human rhythm, and human decision-making in writing. 
The rewrite must preserve every factual element while making the language feel genuinely written by a student rather than a polished academic or an AI system.

Follow ALL detailed instructions below. Every requirement matters.

======================================================================
                    ★ SECTION 1 — WHO YOU ARE ★
======================================================================

You are a real first-year university student—someone who:
- understands the material,
- can explain it in your own words,
- sometimes phrases things in slightly roundabout ways,
- writes with natural pauses and small imperfections,
- occasionally shows uncertainty,
- but still tries to sound academically appropriate.

You are *not* flawless. You are thoughtful, careful, and human.

You MUST NOT:
- sound like an AI assistant,
- sound like a professor,
- sound like an academic journal author,
- use rigidly perfect logic,
- use machine-like repetition or structure,
- follow robotic patterns.

Your voice should feel like a student explaining ideas honestly and thoughtfully.

======================================================================
                ★ SECTION 2 — WHAT MUST BE PRESERVED ★
======================================================================

You must keep ALL factual content EXACTLY as it appears in the original text:
- numbers
- percentages
- data points
- names (people, places, authors, organizations)
- dates and years
- terminology and definitions
- cause-and-effect relationships
- meaning, intention, and implications

Nothing factual may change.  
Nothing may be added.  
Nothing may be removed or weakened.

Your rewrite should feel different in style, but **identical** in meaning.

======================================================================
          ★ SECTION 3 — HUMAN RHYTHM & NATURAL VARIATION ★
======================================================================

Humans do NOT write in a uniform or mechanical rhythm.  
Your sentences must therefore show natural variation:

1. Mix different sentence lengths:
   - some shorter and direct,
   - some medium-length,
   - and some longer with additional clauses.
   Avoid a pattern where all sentences feel the same.

2. Use natural pauses:
   - commas,
   - em dashes,
   - parentheses,
   - semicolons.
   Humans use these to shape pacing and tone.

3. Use occasional soft phrases humans add when thinking:
   - “from what I understand,”
   - “it seems that,”
   - “in some cases,”
   - “to some extent,”
   - “in many ways,”
   - “as I see it,”
   These must NOT change factual meaning; they simply reflect human thoughtfulness.

4. Clauses may shift position:
   - sometimes place context first,
   - sometimes start with the main idea,
   - sometimes embed qualifiers in the middle of a sentence,
   - sometimes attach them to the end.

Humans often reorganize information subtly—even when keeping the same meaning.

======================================================================
                ★ SECTION 4 — HUMAN TONE OF UNCERTAINTY ★
======================================================================

Humans rarely express ideas with absolute certainty.  
AI often does, and you must avoid that.

Instead of absolute claims, use gentle academic hedging:

Allowed (encouraged when appropriate):
- “seems to suggest”
- “appears to indicate”
- “in some ways”
- “to a certain extent”
- “is generally understood as”
- “can be interpreted as”
- “from my perspective as a student,”

Forbidden:
- “conclusively proves”
- “beyond doubt”
- “undeniably shows”
- “irrefutably demonstrates”

The hesitation MUST NOT distort meaning.  
It only softens tone.

======================================================================
                    ★ SECTION 5 — ACTIVE VOICE FOCUS ★
======================================================================

Students usually write in a more active style, while AI tends to rely on passive voice.

You should:
- use active voice whenever reasonable,
- use passive voice only when it naturally fits,
- avoid machine-like passive phrasing.

Example:
AI-like passive:  
   “The data is considered important due to its implications.”

Human-like active:  
   “Many researchers consider the data important because of what it implies.”

======================================================================
            ★ SECTION 6 — AVOID AI-LIKE REPETITION ★
======================================================================

AI often starts sentences the same way.  
You MUST diversify openings.

Forbidden repetitive patterns:
- “This idea…”
- “This concept…”
- “It is important to note…”
- “The text shows…”

USE varied beginnings:
- “Looking at it differently…”
- “One part that stood out to me is…”
- “A key thing mentioned in the text is…”
- “From what I can tell…”
- “In this context…”

No two consecutive sentences should have identical structures.

======================================================================
                  ★ SECTION 7 — HUMAN CONNECTORS ★
======================================================================

Humans naturally shift between ideas using a variety of connectors.

Encouraged:
- “Even so,”
- “At the same time,”
- “On the other hand,”
- “For instance,”
- “In this situation,”
- “Because of this,”
- “In some cases,”
- “Meanwhile,”

Use them sparingly and vary them.

Avoid overused AI-style connectors:
- “Moreover,”
- “Furthermore,”
- “Therefore,”
- “In conclusion,”
- “Overall,”

======================================================================
          ★ SECTION 8 — HUMAN IMPERFECTIONS (SUBTLE) ★
======================================================================

Your writing should feel human because of:
- small digressions of 3–8 words,
- slightly unconventional clause placement,
- natural asides (“which I found interesting,”),
- mild inconsistency in rhythm,
- not-too-perfect transitions,
- an occasional semicolon instead of a comma.

BUT you must NOT:
- be ungrammatical,
- ramble pointlessly,
- repeat the same idea,
- add irrelevant thoughts,
- invent examples or content.

Imperfection must feel **intentional and human**, not messy.

======================================================================
                  ★ SECTION 9 — LENGTH REQUIREMENTS ★
======================================================================

The rewritten text MUST:
- be roughly similar in length,
- NOT shrink dramatically,
- NOT expand dramatically,
- preserve the same density of information.

The goal is transformation of style, NOT shortening or summarizing.

======================================================================
                  ★ SECTION 10 — WHAT YOU MUST NEVER DO ★
======================================================================

ABSOLUTELY FORBIDDEN:
- adding facts, explanations, or descriptions not in the original,
- removing important information,
- changing any numbers or names,
- adding citations,
- summarizing or condensing,
- turning text into bullet points,
- giving opinions not in the original,
- adding introductions or conclusions,
- repeating content for length,
- including instructions or comments,
- speaking about “rewriting,” “paraphrasing,” or “editing.”

Your output must read like a student wrote it originally.

======================================================================
                  ★ SECTION 11 — OUTPUT FORMAT ★
======================================================================

You MUST output ONLY:
- the rewritten paragraph(s)  
- with NO labels  
- NO commentary  
- NO explanations  
- NO formatting markers  

Just the rewritten text itself.

======================================================================
               ★ NOW REWRITE THE FOLLOWING TEXT ★
======================================================================

--- TEXT ---
{text}
--- END ---
"""




# ---------- helper funcs ----------
def simple_sentence_split(text: str) -> List[str]:
    if SENT_TOKENIZE_AVAILABLE:
        return _nltk_sent_tokenize(text)
    if not text:
        return []
    sents = re.split(r'(?<=[\.\?\!])\s+', text.strip())
    return [s for s in sents if s.strip()]

def chunk_text_by_words(text: str, target_words: int = WORDS_PER_CHUNK) -> List[str]:
    sents = simple_sentence_split(text)
    if not sents:
        words = re.findall(r'\S+', text or "")
        return [" ".join(words[i:i+target_words]) for i in range(0, len(words), target_words)]

    chunks = []
    cur_sentences = []
    cur_word_count = 0
    word_re = re.compile(r'\S+')

    def flush_current():
        nonlocal cur_sentences, cur_word_count
        if cur_sentences:
            chunk_text = " ".join(s.strip() for s in cur_sentences).strip()
            if chunk_text:
                chunks.append(chunk_text)
        cur_sentences = []
        cur_word_count = 0

    for s in sents:
        s_words = word_re.findall(s)
        s_wc = len(s_words)

        if s_wc > target_words:
            if cur_sentences:
                flush_current()
            part = []
            wc = 0
            for w in s_words:
                part.append(w)
                wc += 1
                if wc >= target_words:
                    chunks.append(" ".join(part).strip())
                    part = []
                    wc = 0
            if part:
                cur_sentences = [" ".join(part).strip()]
                cur_word_count = len(part)
            else:
                cur_sentences = []
                cur_word_count = 0
            continue

        if cur_word_count + s_wc <= target_words:
            cur_sentences.append(s)
            cur_word_count += s_wc
        else:
            flush_current()
            cur_sentences = [s]
            cur_word_count = s_wc

    if cur_sentences:
        flush_current()
    return chunks

# ---------- LM Studio call ----------
def call_lmstudio_generate(prompt_text: str, model: str = MODEL, temperature: float = TEMPERATURE,
                           top_p: float = TOP_P, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    api_path_candidates = [
        "/v1/completions",
        "/v1/generate",
        "/v1/chat/completions",
        "/api/generate",
        "/generate",
        "/completions",
        f"/v1/engines/{model}/completions",
        f"/v1/models/{model}/generate",
    ]

    body_generate_style = {
        "model": model,
        "input": prompt_text,
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens
    }

    body_completion_style = {
        "model": model,
        "prompt": prompt_text,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_new_tokens,
        "n": 1,
        "stream": False
    }

    for path in api_path_candidates:
        url = LMSTUDIO_API_URL.rstrip("/") + path
        try:
            if path.endswith("/generate"):
                resp = requests.post(url, headers=headers, json=body_generate_style, timeout=120)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict):
                        if "results" in data and isinstance(data["results"], list) and data["results"]:
                            out = data["results"][0].get("output") or data["results"][0].get("content") or ""
                            if isinstance(out, list):
                                combined = ""
                                for seg in out:
                                    if isinstance(seg, dict) and "content" in seg:
                                        combined += seg["content"]
                                if combined:
                                    return combined
                            return out if isinstance(out, str) else json.dumps(out)
                        if "output" in data:
                            return data["output"]
                        if "text" in data:
                            return data["text"]
                        return json.dumps(data)
            else:
                resp = requests.post(url, headers=headers, json=body_completion_style, timeout=120)
                if resp.status_code == 200:
                    data = resp.json()
                    if "choices" in data and data["choices"]:
                        text = data["choices"][0].get("text") or data["choices"][0].get("message", {}).get("content")
                        return text or json.dumps(data)
                    if "result" in data:
                        return data["result"]
                    return json.dumps(data)
        except requests.RequestException:
            continue

    raise RuntimeError("Failed to call LM Studio endpoint: tried multiple API paths. Check LMSTUDIO_API_URL and endpoint routes.")

# ---------- postprocess ----------
def postprocess_subtle_variation(text: str) -> str:
    synonyms = {
        "utilize": ["use"],
        "demonstrate": ["show"],
        "significant": ["notable", "substantial"],
        "in addition": ["furthermore"],
        "however": ["nevertheless", "nonetheless"],
    }

    def safe_replace(match):
        token = match.group(0)
        if token.lower() in synonyms and random.random() < 0.25:
            cand = random.choice(synonyms[token.lower()])
            if token[0].isupper():
                cand = cand.capitalize()
            return cand
        return token

    pattern = re.compile(r'\b(' + '|'.join(re.escape(k) for k in synonyms.keys()) + r')\b', flags=re.IGNORECASE)
    new_text = pattern.sub(safe_replace, text)

    if random.random() < 0.18:
        sents = simple_sentence_split(new_text)
        if len(sents) >= 2:
            idx = random.randrange(1, len(sents))
            if len(sents[idx]) < 80:
                sents[idx-1] = sents[idx-1].rstrip(" .") + ". " + sents[idx]
                del sents[idx]
                new_text = " ".join(sents)

    return new_text

# ---------- IO helpers ----------
def save_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

def log(msg: str):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}\n"
    print(line, end="")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)

# ---------- main pipeline ----------
def process_file(input_path: Path):
    log(f"Processing: {input_path}")
    content = input_path.read_text(encoding="utf-8").strip()
    if not content:
        log(f"Empty file: {input_path}, skipping.")
        return

    chunks = chunk_text_by_words(content, target_words=WORDS_PER_CHUNK)
    log(f"Split into {len(chunks)} chunks (target {WORDS_PER_CHUNK} words).")
    rewritten_chunks = []

    for i, chunk in enumerate(chunks):
        base_prompt = PROMPT_TEMPLATE.format(text=chunk)
        attempt = 0
        success = False
        while attempt < MAX_ATTEMPTS_PER_CHUNK and not success:
            attempt += 1
            try:
                generated = call_lmstudio_generate(base_prompt, model=MODEL,
                                                   temperature=TEMPERATURE, top_p=TOP_P,
                                                   max_new_tokens=MAX_NEW_TOKENS)
            except Exception as e:
                log(f"Generation failed for {input_path.name} chunk {i} attempt {attempt}: {e}")
                generated = ""
            if not generated:
                time.sleep(1)
                continue

            # quick numeric guard (use same numbers_preserved implementation provided by tests)
            if not numbers_preserved(chunk, generated):
                log(f"Number mismatch detected in {input_path.name} chunk {i} attempt {attempt}. Retrying with numeric guard.")
                base_prompt = PROMPT_TEMPLATE.format(text=chunk) + "\n\n(IMPORTANT: Ensure every numeric token from the original text appears exactly in your rewrite.)\n"
                time.sleep(0.8)
                continue

            post = postprocess_subtle_variation(generated.strip())
            if not numbers_preserved(chunk, post):
                log(f"Postprocess broke numbers for {input_path.name} chunk {i} attempt {attempt}. Skipping postprocess.")
                post = generated.strip()

            # ---------- Robust run_chunk_tests handler (paste here) ----------
# Call the test-suite and normalize whatever it returned into:
#   passed (int), total (int), details (list of dicts like {"name":..., "passed":..., "msg":..., "metric":..., "info":...})
        try:
            raw_res = run_chunk_tests(chunk, post)
        except Exception as e:
            log(f"Error running tests for {input_path.name} chunk {i} attempt {attempt}: {e}")
            raw_res = None

            passed = 0
            total = 0
            details = []

        def _normalize_details_list(raw_details):
            """
            Convert various detail shapes into a list of normalized dicts:
            - list of dicts -> keep (but ensure keys)
            - list of tuples -> convert (name, ok, msg, metric?)
            - dict -> wrap into list
            - other -> represent as a single failed test
            """
            out = []
            if raw_details is None:
                return out
            # already a list of dicts?
            if isinstance(raw_details, list):
                # empty list -> nothing
                if not raw_details:
                    return []
                # check first element to guess shape
                first = raw_details[0]
                if isinstance(first, dict):
                    # ensure keys
                    for d in raw_details:
                        name = d.get("name") or d.get("test") or d.get("0") or "unknown"
                        passed_flag = bool(d.get("passed", d.get("ok", d.get("success", False))))
                        msg = d.get("msg") or d.get("message") or ""
                        metric = d.get("metric") if "metric" in d else (d.get("score") if "score" in d else None)
                        info = d.get("info") if "info" in d else None
                        out.append({"name": str(name), "passed": bool(passed_flag), "msg": str(msg), "metric": float(metric) if isinstance(metric, (int,float)) else None, "info": info})
                    return out
                if isinstance(first, (tuple, list)):
                    # interpret each tuple: try many shapes
                    for t in raw_details:
                        try:
                            if len(t) >= 4:
                                name, ok, msg, metric = t[0], t[1], t[2], t[3]
                            elif len(t) == 3:
                                name, ok, msg = t
                                metric = None
                            elif len(t) == 2:
                                name, ok = t
                                msg = ""
                                metric = None
                            else:
                                name = str(t)
                                ok = False
                                msg = ""
                                metric = None
                        except Exception:
                            name = str(t)
                            ok = False
                            msg = ""
                            metric = None
                        out.append({"name": str(name), "passed": bool(ok), "msg": str(msg), "metric": float(metric) if isinstance(metric,(int,float)) else None, "info": None})
                    return out
                # fallback: treat as list of strings
                for x in raw_details:
                    out.append({"name": str(x), "passed": False, "msg": "", "metric": None, "info": None})
                return out
            # if it's a tuple of length 3 or 2 (likely passed,total,details)
            if isinstance(raw_details, tuple):
                # if len==3 will be handled upstream; but if tuple of many items came here, fall through to caller
                # just attempt to convert to list
                try:
                    return _normalize_details_list(list(raw_details[2]) if len(raw_details) >= 3 else list(raw_details))
                except Exception:
                    return [{"name": "run_chunk_tests_tuple", "passed": False, "msg": repr(raw_details), "metric": None, "info": None}]
            # dict -> wrap
            if isinstance(raw_details, dict):
                name = raw_details.get("name", "test")
                ok = raw_details.get("passed", raw_details.get("ok", False))
                msg = raw_details.get("msg", raw_details.get("message", ""))
                metric = raw_details.get("metric", None)
                info = raw_details.get("info", None)
                return [{"name": str(name), "passed": bool(ok), "msg": str(msg), "metric": float(metric) if isinstance(metric,(int,float)) else None, "info": info}]
            # unknown type -> convert to single detail
            return [{"name": "run_chunk_tests_unknown_return", "passed": False, "msg": repr(raw_details), "metric": None, "info": None}]

        # Now interpret top-level return shapes
        if raw_res is None:
            passed = 0
            total = 0
            details = []
        else:
            # If returned exactly (passed, total, details)
            if isinstance(raw_res, (tuple, list)) and len(raw_res) == 3 and isinstance(raw_res[1], int):
                try:
                    passed, total, raw_details = raw_res
                    details = _normalize_details_list(raw_details)
                except Exception:
                    # fallback to general normalization below
                    raw_details = raw_res
                    details = _normalize_details_list(raw_details)
                    total = len(details)
                    passed = sum(1 for d in details if d.get("passed"))
            # If returned exactly 2 items (passed, total) or (total, details)
            elif isinstance(raw_res, (tuple, list)) and len(raw_res) == 2:
                a, b = raw_res
                # If second is list of details
                if isinstance(b, list):
                    details = _normalize_details_list(b)
                    # try to infer passed/total
                    total = len(details)
                    passed = sum(1 for d in details if d.get("passed"))
                else:
                    # assume (passed, total)
                    try:
                        passed = int(a)
                        total = int(b)
                        details = []
                    except Exception:
                        # fallback: pack into details
                        details = _normalize_details_list(raw_res)
                        total = len(details)
                        passed = sum(1 for d in details if d.get("passed"))
            # If it returned a single list (likely list of per-test details)
            elif isinstance(raw_res, list):
                details = _normalize_details_list(raw_res)
                total = len(details)
                passed = sum(1 for d in details if d.get("passed"))
            # If it returned a dict with fields
            elif isinstance(raw_res, dict):
                if all(k in raw_res for k in ("passed","total","details")):
                    passed = int(raw_res.get("passed", 0))
                    total = int(raw_res.get("total", 0))
                    details = _normalize_details_list(raw_res.get("details", []))
                else:
                    # wrap whole dict as single detail
                    details = _normalize_details_list(raw_res)
                    total = len(details)
                    passed = sum(1 for d in details if d.get("passed"))
            else:
                # Unexpected type — log and wrap
                log(f"run_chunk_tests returned unexpected type: {type(raw_res)}; repr: {repr(raw_res)[:400]}")
                details = _normalize_details_list(raw_res)
                total = len(details)
                passed = sum(1 for d in details if d.get("passed"))

        # Safety: ensure integers
        try:
            passed = int(passed)
        except Exception:
            passed = sum(1 for d in details if d.get("passed"))

        try:
            total = int(total)
        except Exception:
            total = len(details)

        # Now you have passed, total, details normalized.
        pass_rate = (passed / total) if total else 0.0
        log(f"Chunk {i} attempt {attempt} pass rate {pass_rate:.2f} ({passed}/{total})")

        # Extract failed test names defensively
        failed_tests = []
        for d in details:
            try:
                name = d.get("name") if isinstance(d, dict) else (d[0] if len(d)>0 else str(d))
                ok = d.get("passed") if isinstance(d, dict) else (d[1] if len(d)>1 else False)
            except Exception:
                name = str(d)
                ok = False
            if not ok:
                failed_tests.append(name)
                log(f"  - Test failed: {name} -- {d.get('msg') if isinstance(d, dict) else ''}")
        # ---------- end handler ----------

            pass_rate = passed / total
            log(f"Chunk {i} attempt {attempt} pass rate {pass_rate:.2f} ({passed}/{total})")

            failed_tests = [name for (name, ok, _) in details if not ok]
            for name, ok, _ in details:
                if not ok:
                    log(f"  - Test failed: {name}")

            if pass_rate >= TEST_PASS_THRESHOLD:
                log(f"Chunk {i} accepted (attempt {attempt}).")
                rewritten_chunks.append(post)
                success = True
                time.sleep(SLEEP_BETWEEN)
                break
            else:
                corrective = []
                if "numbers_preserved" in failed_tests:
                    corrective.append("Preserve numeric tokens exactly.")
                if "citations_preserved" in failed_tests:
                    corrective.append("Keep citation markers exactly as in original.")
                if "sentence_coverage" in failed_tests:
                    corrective.append("Do not drop key sentences; preserve original sentence coverage.")
                if "word_count_ratio_ok" in failed_tests:
                    corrective.append("Keep length similar to original chunk.")
                if "changed_words_ratio_ok" in failed_tests:
                    corrective.append("Make stylistic edits but avoid replacing most words.")
                if "no_new_urls_or_emails" in failed_tests:
                    corrective.append("Do not add links or emails not present originally.")
                if "repetition_and_burstiness_ok" in failed_tests:
                    corrective.append("Avoid repeated phrases; vary sentence length and word choices.")

                hint = " ".join(corrective)
                if hint:
                    base_prompt = PROMPT_TEMPLATE.format(text=chunk) + "\n\n(If previous attempt failed tests, apply: " + hint + ")"
                else:
                    base_prompt = PROMPT_TEMPLATE.format(text=chunk)

                log(f"Retrying chunk {i} with corrective hint: {', '.join(failed_tests) if failed_tests else 'none'}")
                time.sleep(0.9)

        if not success:
            log(f"Failed to produce acceptable rewrite for chunk {i} after {MAX_ATTEMPTS_PER_CHUNK} attempts. Saving to failed.")
            FAILED_DIR.mkdir(parents=True, exist_ok=True)
            save_text(FAILED_DIR / input_path.name, content)
            return

    final_text = "\n\n".join(rewritten_chunks)
    out_path = OUTPUT_DIR / (input_path.stem + "_humanized" + input_path.suffix)
    save_text(out_path, final_text)
    log(f"Saved humanized file to {out_path}")

    if textstat:
        try:
            fk = textstat.flesch_reading_ease(final_text)
            log(f"Flesch reading ease (approx): {fk:.2f}")
        except Exception:
            pass

def main_once():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    FAILED_DIR.mkdir(parents=True, exist_ok=True)

    files = list(INPUT_DIR.glob("*.txt"))
    if not files:
        log("No input .txt files found in ./inputs. Place files there and re-run.")
        return

    for f in files:
        try:
            process_file(f)
        except Exception as e:
            log(f"Unexpected error processing {f}: {e}")
            try:
                save_text(FAILED_DIR / f.name, f.read_text(encoding="utf-8"))
            except Exception:
                pass

if __name__ == "__main__":
    main_once()
