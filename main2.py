# humanizer_pipeline_length_preserve.py
"""
Humanizer automation pipeline for LM Studio (Mistral-7B).
Same as previous, with added length-preservation instructions & local enforcement.
API endpoints and request payloads NOT CHANGED.
"""

import os
import time
import re
import json
import random
from pathlib import Path
from typing import List, Any, Optional
import requests

sent_tokenize = None   # Force use of fallback splitterp

try:
    import textstat
except Exception:
    textstat = None

# ---------- User configurable settings ----------
LMSTUDIO_API_URL = "http://127.0.0.1:11434"
MODEL = "mistralai/mistral-7b-instruct-v0.3"
API_KEY = None

INPUT_DIR = Path("./inputs")
OUTPUT_DIR = Path("./outputs")
FAILED_DIR = Path("./failed")
LOG_PATH = Path("./humanizer_log.txt")

CHUNK_MAX_CHARS = 1600
CHUNK_OVERLAP = 1000

TEMPERATURE = 0.9
TOP_P = 0.85
TOP_K = 40

MAX_NEW_TOKENS = 450

RETRIES = 10
VALIDATION_STRICTNESS = 0.6

SLEEP_BETWEEN = 0.25

# length preservation parameters
LENGTH_PRESERVE_RATIO = 0.80  # rewritten must be at least 90% of original chars (soft)
SENTENCE_PRESERVE_RATIO = 0.75 # must keep ~85% of sentence count (soft)

ENABLE_PARAGRAPH_RESCUE = False
LOG_FAILED_CHUNKS = True
SAVE_RECOVERY_VERSION = True

# Prompt template: added explicit instruction to preserve length / not summarize
PROMPT_TEMPLATE = """
You are an experienced academic editor who rewrites text so it reads as if written by a real human student or researcher, not an AI system.

Your task:
- Rewrite the text using natural human rhythm: slight variation in sentence length, occasional mild asymmetry, and subtle stylistic imperfections.
- Maintain an academic, professional tone without sounding overly polished or formulaic.
- Remove all AI-like patterns: overly consistent cadence, repeated phrasing, generic transitions, “summary-like” sentence endings, and excessive clarity.
- Do NOT add new information, claims, examples, or sources.
- Preserve all technical terms, citations, and key ideas exactly as they are.
- Keep reasoning structure identical but allow micro-level stylistic differences.
- Ensure the text feels like part of a larger essay: no introductions, no conclusions, no resets.
- Avoid robotic precision; instead, write with the slightly varied style of a human who understands the topic well.

IMPORTANT: Do NOT SUMMARIZE or SHORTEN the text. Preserve the length and sentence structure as closely as possible. Aim for at least ~90% of the original character length and maintain a similar number of sentences. If anything would require being shortened, instead rephrase to keep comparable length.

Rewrite the text below following these rules. Return only the revised version.

--- TEXT ---
{text}
--- END ---
"""

# ---------- helper funcs ----------
def simple_sentence_split(text: str) -> List[str]:
    if sent_tokenize:
        sents = sent_tokenize(text)
    else:
        sents = re.split(r'(?<=[\.\?\!])\s+', text.strip())
    return [s for s in sents if s.strip()]

def chunk_text_paragraphs(text: str, max_chars: int = 1500) -> List[str]:
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    if not paras:
        paras = [text.strip()]
    chunks = []
    cur = ""
    for p in paras:
        if len(cur) + len(p) + 2 > max_chars:
            if cur:
                chunks.append(cur.strip())
            cur = p
        else:
            cur = cur + "\n\n" + p if cur else p
    if cur:
        chunks.append(cur.strip())
    final_chunks = []
    for c in chunks:
        if len(c) <= max_chars:
            final_chunks.append(c)
        else:
            sents = simple_sentence_split(c)
            cur2 = ""
            for s in sents:
                if len(cur2) + len(s) + 1 > max_chars:
                    final_chunks.append(cur2.strip())
                    cur2 = s
                else:
                    cur2 = cur2 + " " + s if cur2 else s
            if cur2:
                final_chunks.append(cur2.strip())
    return final_chunks

NUMBER_RE = re.compile(r'(?<!\w)(?:\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+\.\d+|\d+)(?!\w)')

def extract_numbers(text: str) -> List[str]:
    return NUMBER_RE.findall(text)

def numbers_preserved(original: str, rewritten: str) -> bool:
    o_nums = extract_numbers(original)
    r_nums = extract_numbers(rewritten)
    for n in o_nums:
        if n not in r_nums:
            return False
    return True

# new: length preservation check
def length_preserved(original: str, rewritten: str,
                     char_ratio: float = LENGTH_PRESERVE_RATIO,
                     sent_ratio: float = SENTENCE_PRESERVE_RATIO) -> bool:
    if not original or not rewritten:
        return False
    o_chars = max(1, len(original.strip()))
    r_chars = len(rewritten.strip())
    char_ok = (r_chars / o_chars) >= char_ratio

    o_sents = len(simple_sentence_split(original))
    r_sents = len(simple_sentence_split(rewritten))
    # avoid division by zero
    if o_sents == 0:
        sent_ok = True
    else:
        sent_ok = (r_sents / o_sents) >= sent_ratio

    return char_ok and sent_ok

# ---------------- existing robust response extraction & cleaning (unchanged from previous)
def _iter_values(obj: Any):
    if obj is None:
        return
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_values(v)
    elif isinstance(obj, list) or isinstance(obj, tuple):
        for v in obj:
            yield from _iter_values(v)
    elif isinstance(obj, (str, int, float, bool)):
        yield str(obj)
    else:
        try:
            yield str(obj)
        except Exception:
            pass

def extract_text_from_data(data: Any) -> Optional[str]:
    if data is None:
        return None
    candidates = []
    if isinstance(data, dict):
        for key in ("results", "choices", "output", "outputs", "text", "message", "response", "result", "generated_text", "content"):
            if key in data:
                candidates.append(data[key])

        if "results" in data and isinstance(data["results"], list) and data["results"]:
            first = data["results"][0]
            for k in ("output", "content", "output_text", "text", "message", "value"):
                if isinstance(first, dict) and k in first:
                    candidates.append(first[k])
            if isinstance(first, dict) and "output" in first and isinstance(first["output"], list):
                candidates.append(first["output"])
        if "choices" in data and isinstance(data["choices"], list):
            candidates.extend(data["choices"])
        if "data" in data and isinstance(data["data"], dict):
            for k in ("text", "content", "generated_text"):
                if k in data["data"]:
                    candidates.append(data["data"][k])

    if isinstance(data, str):
        return data

    flat_texts = []
    for cand in candidates:
        if cand is None:
            continue
        if isinstance(cand, str):
            flat_texts.append(cand)
            continue
        leaves = list(_iter_values(cand))
        if leaves:
            combined = "\n".join(l for l in leaves if l and len(l.strip()) > 0)
            if combined.strip():
                flat_texts.append(combined)

    if flat_texts:
        sorted_by_len = sorted(flat_texts, key=lambda x: len(x), reverse=True)
        return sorted_by_len[0].strip()

    all_leaves = list(_iter_values(data))
    if all_leaves:
        long_leaves = sorted(all_leaves, key=lambda x: len(x), reverse=True)
        return long_leaves[0].strip()

    return None

def clean_model_output(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r'```(?:json|text|yaml|bash)?\n', '\n', t, flags=re.IGNORECASE)
    t = re.sub(r'```', '', t)
    t = re.sub(r'<\s*pre\s*>', '', t, flags=re.IGNORECASE)
    t = re.sub(r'<\s*/\s*pre\s*>', '', t, flags=re.IGNORECASE)

    markers = [
        r'final answer[:\-\s]*', r'final[:\-\s]*', r'response[:\-\s]*',
        r'answer[:\-\s]*', r'###\s*response', r'###\s*answer', r'####\s*final',
        r'==final==', r'--final--', r'Result[:\-\s]*', r'RESPONSE[:\-\s]*'
    ]

    t_low = t.lower()
    last_pos = -1
    for m in markers:
        for match in re.finditer(m, t_low, flags=re.IGNORECASE):
            pos = match.end()
            if pos > last_pos:
                last_pos = pos

    if last_pos != -1:
        candidate = t[last_pos:].strip()
        if candidate and len(candidate) > 10:
            return candidate

    analysis_start = re.search(r'(thoughts|analysis|reasoning|internal monologue)[:\-\s]', t, flags=re.IGNORECASE)
    final_anchor = re.search(r'(final answer|answer|response|final)[:\-\s]', t, flags=re.IGNORECASE)
    if analysis_start and final_anchor:
        if final_anchor.start() > analysis_start.start():
            after_final = t[final_anchor.end():].strip()
            if len(after_final) > 5:
                return after_final

    if re.search(r'[-]{3,}|\*{3,}|={3,}', t):
        parts = re.split(r'[-]{3,}|\*{3,}|={3,}', t)
        for part in reversed(parts):
            if part and len(part.strip()) > 10:
                return part.strip()

    blocks = [b.strip() for b in re.split(r'\n{2,}', t) if b.strip()]
    if len(blocks) >= 2:
        last_block = blocks[-1]
        if len(last_block) > 10:
            return last_block

    cleaned_lines = []
    for line in t.splitlines():
        if re.search(r'^(thoughts|analysis|reasoning|internal)\b', line.strip(), flags=re.IGNORECASE):
            continue
        cleaned_lines.append(line)
    cleaned = "\n".join(cleaned_lines).strip()
    if cleaned and len(cleaned) > 5:
        return cleaned

    return t

# call_lmstudio_generate: unchanged endpoints; only uses extract_text_from_data & clean_model_output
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

    last_error = None
    for path in api_path_candidates:
        url = LMSTUDIO_API_URL.rstrip("/") + path
        try:
            if path.endswith("/generate"):
                resp = requests.post(url, headers=headers, json=body_generate_style, timeout=120)
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except Exception:
                        raw = resp.text
                        return clean_model_output(raw)

                    extracted = extract_text_from_data(data)
                    if extracted:
                        cleaned = clean_model_output(extracted)
                        return cleaned
                    return clean_model_output(json.dumps(data))
                else:
                    last_error = f"{resp.status_code} {resp.text[:200]}"
                    continue
            else:
                resp = requests.post(url, headers=headers, json=body_completion_style, timeout=120)
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except Exception:
                        return clean_model_output(resp.text)

                    if isinstance(data, dict) and "choices" in data and data["choices"]:
                        choice = data["choices"][0]
                        text_candidates = []
                        if isinstance(choice, dict):
                            if "text" in choice and choice["text"]:
                                text_candidates.append(choice["text"])
                            if "message" in choice and isinstance(choice["message"], dict):
                                mc = choice["message"].get("content")
                                if mc:
                                    text_candidates.append(mc)
                            if "content" in choice:
                                text_candidates.append(choice["content"])
                            leaves = list(_iter_values(choice))
                            if leaves:
                                text_candidates.append("\n".join(leaves))
                        if text_candidates:
                            chosen = sorted([c for c in text_candidates if c], key=lambda x: len(x), reverse=True)[0]
                            return clean_model_output(chosen)
                    extracted = extract_text_from_data(data)
                    if extracted:
                        return clean_model_output(extracted)
                    return clean_model_output(json.dumps(data))
                else:
                    last_error = f"{resp.status_code} {resp.text[:200]}"
                    continue
        except requests.RequestException as e:
            last_error = str(e)
            continue

    raise RuntimeError("Failed to call LM Studio endpoint: tried multiple API paths. "
                       f"Last error: {last_error}")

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
        key = token.lower()
        if key in synonyms and random.random() < 0.25:
            cand = random.choice(synonyms[key])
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

# ----------------- Local rescue expansion (no API calls) -----------------
def split_sentences_keep(text: str) -> List[str]:
    """Lightweight sentence split that preserves punctuation in endings."""
    sents = simple_sentence_split(text)
    return [s.strip() for s in sents if s.strip()]

def take_extra_fragments(original_sent: str, used_tokens: set, max_chars: int) -> str:
    """
    Return a fragment from original_sent composed of tokens not yet seen in used_tokens.
    Prefers trailing fragments (to keep clause meaning).
    """
    words = original_sent.split()
    if not words:
        return ""
    # Try to take trailing fragments (last N words) up to max_chars
    frag = ""
    # iterate decreasing fragment sizes and pick first that contains unseen tokens
    for length in range(min(len(words), 40), 0, -1):
        candidate = " ".join(words[-length:])
        # check if adding gives any new words (avoid exact duplicates)
        cand_tokens = set(re.findall(r"\w+", candidate.lower()))
        if not cand_tokens.issubset(used_tokens):
            frag = candidate
            break
    # if nothing new found, fall back to short trailing phrase
    if not frag:
        frag = " ".join(words[-min(6, len(words)):])
    # trim to max_chars
    if len(frag) > max_chars:
        frag = frag[-max_chars:]
    return frag

def rescue_expand_using_original(original: str, shortened: str, min_chars: int) -> str:
    """
    Expand `shortened` deterministically by appending fragments taken from the `original`
    until reaching `min_chars` or exhausting original material.
    - Preserves sentence order as much as possible.
    - Uses only tokens present in original.
    """
    orig_sents = split_sentences_keep(original)
    short_sents = split_sentences_keep(shortened)

    # If model returned nothing sensible, just return original (safe fallback)
    if not short_sents:
        return original.strip()

    # Track used tokens to avoid long verbatim repeats
    used_tokens = set(re.findall(r"\w+", shortened.lower()))

    # Build output by combining shortened sentences, then append fragments from original
    out_sents = list(short_sents)

    # Interleave: for each original sentence try to supply fragments if length deficit exists
    current_text = " ".join(out_sents).strip()
    deficit = max(0, min_chars - len(current_text))

    # If deficit is small, try to patch per-sentence
    for i, o_sent in enumerate(orig_sents):
        if deficit <= 0:
            break
        # Find corresponding sentence in shortened (best-effort by index)
        target_idx = i if i < len(out_sents) else len(out_sents)-1
        # Build fragment from original sentence not already present
        frag = take_extra_fragments(o_sent, used_tokens, max_chars=deficit)
        if not frag:
            continue
        # append fragment to the chosen output sentence with a connector to keep flow
        # but attempt not to create run-on punctuation: use comma if plausible
        if out_sents[target_idx].endswith(('.', '?', '!', ';', ':')):
            out_sents[target_idx] = out_sents[target_idx].rstrip(".!?;:") + ", " + frag
        else:
            out_sents[target_idx] = out_sents[target_idx] + " " + frag
        # update trackers
        used_tokens.update(re.findall(r"\w+", frag.lower()))
        current_text = " ".join(out_sents).strip()
        deficit = max(0, min_chars - len(current_text))

    # If still deficit remains, append trailing sentences from original until satisfied
    j = 0
    while deficit > 0 and j < len(orig_sents):
        cand = orig_sents[j]
        # only append if it's not already fully present
        if cand not in out_sents:
            out_sents.append(cand)
            used_tokens.update(re.findall(r"\w+", cand.lower()))
            current_text = " ".join(out_sents).strip()
            deficit = max(0, min_chars - len(current_text))
        j += 1

    # Final fallback: if still too short, return original (safe, preserves content exactly)
    if len(" ".join(out_sents).strip()) < min_chars:
        return original.strip()

    return " ".join(out_sents).strip()
# ----------------- end rescue helpers -----------------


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

    chunks = chunk_text_paragraphs(content, max_chars=CHUNK_MAX_CHARS)
    rewritten_chunks = []
    for i, chunk in enumerate(chunks):
        base_prompt = PROMPT_TEMPLATE.format(text=chunk)
        prompt = base_prompt
        attempt = 0
        success = False
        while attempt <= RETRIES and not success:
            attempt += 1
            try:
                generated = call_lmstudio_generate(prompt, model=MODEL,
                                                   temperature=TEMPERATURE, top_p=TOP_P,
                                                   max_new_tokens=MAX_NEW_TOKENS)
            except Exception as e:
                log(f"Generation failed for {input_path.name} chunk {i} attempt {attempt}: {e}")
                generated = ""
            if not generated:
                time.sleep(1)
                continue

            # quick number-preservation check
            if not numbers_preserved(chunk, generated):
                log(f"Number mismatch detected in {input_path.name} chunk {i} attempt {attempt}. Retrying.")
                prompt = base_prompt + "\n\n(IMPORTANT: Ensure every numeric token from the original text appears exactly in your rewrite.)\n"
                time.sleep(0.8)
                continue

            # length preservation check
            if not length_preserved(chunk, generated):
                log(f"Length-preserve fail for {input_path.name} chunk {i} attempt {attempt} (generated too short).")
                # strengthen the prompt guard to explicitly demand minimum chars and sentences
                min_chars = int(len(chunk) * LENGTH_PRESERVE_RATIO)
                o_sents = max(1, len(simple_sentence_split(chunk)))
                min_sents = max(1, int(o_sents * SENTENCE_PRESERVE_RATIO))
                rescue_note = (
                    "\n\n(IMPORTANT: DO NOT SHORTEN or SUMMARIZE. The rewritten text MUST be at least "
                    f"{min_chars} characters (~{int(LENGTH_PRESERVE_RATIO*100)}% of original) and contain at least "
                    f"{min_sents} sentences. Keep comparable length and sentence count.)\n"
                )
                prompt = base_prompt + rescue_note
                time.sleep(0.9)
                continue

            # postprocess subtle variations while keeping academic tone
            post = postprocess_subtle_variation(generated.strip())
            # validation again after postprocess
            if not numbers_preserved(chunk, post):
                log(f"Postprocess broke numbers for {input_path.name} chunk {i} attempt {attempt}. Skipping postprocess.")
                post = generated.strip()

            # final length check after postprocess
            if not length_preserved(chunk, post):
                log(f"Postprocess length fail for {input_path.name} chunk {i} attempt {attempt}. Using un-postprocessed version.")
                post = generated.strip()
                # if still failing, retry (let retry loop handle it)
                if not length_preserved(chunk, post):
                    prompt = base_prompt + "\n\n(IMPORTANT: DO NOT SHORTEN or SUMMARIZE.)\n"
                    time.sleep(0.6)
                    continue

            rewritten_chunks.append(post)
            success = True
            time.sleep(SLEEP_BETWEEN)

        if not success:
            log(f"Failed to reliably rewrite chunk {i} of {input_path.name} after {RETRIES} retries. Saving to failed.")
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

    files = list(INPUT_DIR.glob("*.txt"))
    if not files:
        log("No input .txt files found in ./inputs. Place files there and re-run.")
        return

    for f in files:
        try:
            process_file(f)
        except Exception as e:
            log(f"Unexpected error processing {f}: {e}")
            save_text(FAILED_DIR / f.name, f.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main_once()
