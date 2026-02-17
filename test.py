"""
humanizer_pipeline_final.py

Final patched humanizer pipeline.

Features:
- Use exact API_PATH if you set it; otherwise probe common endpoints but ignore
  short/warning responses so you don't accept server warning strings.
- Robust response extraction (handles results[], choices[], arrays of segments).
- Marker-based prompts and system/user separation when using chat-style endpoints.
- Conservative, deterministic postprocessing for natural variations (no random rewrites
  that could invent content).
- Instruction-echo removal (only strips lines that look like instructions and are not present in the original).
- Paragraph-rescue + deterministic merging when model splits paragraphs.
- Multi-stage regeneration (deterministic stage + one-shot strict) to recover poor outputs.
- Composite similarity (sequence match + word overlap) for acceptance.
- Configurable FALLBACK_TO_ORIGINAL option to keep pipeline producing usable files.
- Debug artifacts in ./debug/ for every request/response.

IMPORTANT: I will NOT help you modify this to intentionally defeat AI-detection systems.
Use responsibly (editing/quality improvement, academic integrity—cite sources and label AI assistance where required).
"""

import os
import time
import re
import json
import random
import math
from pathlib import Path
from typing import List, Any, Optional, Tuple
import requests
from difflib import SequenceMatcher

# Optional sentence tokenizer
sent_tokenize = None
try:
    import nltk
    nltk.download("punkt", quiet=True)
    sent_tokenize = nltk.tokenize.sent_tokenize
except Exception:
    sent_tokenize = None

try:
    import textstat
except Exception:
    textstat = None

# ----------------- CONFIG -----------------
LMSTUDIO_API_URL = "http://127.0.0.1:11434"   # set to your LM Studio host:port
API_PATH = ""   # set exact endpoint (e.g., "/api/generate" or "/v1/chat/completions") to avoid probing; leave empty to probe
MODEL = "qwen/qwen3-14b"
API_KEY = None   # set if your server requires a bearer token

INPUT_DIR = Path("./inputs")
OUTPUT_DIR = Path("./outputs")
FAILED_DIR = Path("./failed")
DEBUG_DIR = Path("./debug")
LOG_PATH = Path("./humanizer_log.txt")

CHUNK_MAX_CHARS = 1400
TEMPERATURE = 0.2
TOP_P = 0.8
MAX_NEW_TOKENS = 600
RETRIES = 10
SLEEP_BETWEEN = 0.25

# Acceptance / similarity config
COMPOSITE_THRESHOLD = 0.40    # max(SequenceMatcher, word_overlap) threshold
SEQ_THRESHOLD = 0.12
OVERLAP_THRESHOLD = 0.35

# Regeneration stages config
STAGE2_TEMP = 0.0
STAGE2_TOP_P = 0.0
STAGE2_MAX_NEW_TOKENS = int(MAX_NEW_TOKENS * 1.5)
STAGE3_ONE_SHOT = True

# Final fallback behaviour
FALLBACK_TO_ORIGINAL = True  # when failing all attempts, include original chunk in output to keep files usable

# Prompt markers
OUTPUT_START = "<<<OUTPUT>>>"
OUTPUT_END = "<<<END>>>"

# small, safe synonym map used only for conservative token-level postprocessing (non-invasive)
SYNONYM_MAP = {
    "utilize": ["use"],
    "demonstrate": ["show"],
    "significant": ["notable", "substantial"],
    "in addition": ["furthermore"],
    "however": ["nevertheless", "nonetheless"]
}

# One-shot example for stage3 (keeps it small and harmless)
ONE_SHOT_INPUT = "INPUT: Recent studies show a 25% increase in X over five years with sample size N=120."
ONE_SHOT_OUTPUT = "OUTPUT: Recent research indicates a 25% increase in X across five years; the study used a sample of N=120."

# Safety: do not assist in bypassing detection systems
# (this script aims to improve quality, not to let users deceive)
# ------------------------------------------

# ---------- logging ----------
def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}\n"
    print(line, end="")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)

# ---------- basic text helpers ----------
def simple_sentence_split(text: str) -> List[str]:
    if sent_tokenize:
        return sent_tokenize(text)
    return [s for s in re.split(r'(?<=[\.\?\!])\s+', text.strip()) if s.strip()]

def chunk_text_paragraphs(text: str, max_chars: int = CHUNK_MAX_CHARS) -> List[str]:
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    if not paras:
        paras = [text.strip()]
    chunks = []
    cur = ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > max_chars:
            chunks.append(cur.strip())
            cur = p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur:
        chunks.append(cur.strip())
    # split overly-long chunks into sentence-based pieces
    final = []
    for c in chunks:
        if len(c) <= max_chars:
            final.append(c)
        else:
            sents = simple_sentence_split(c)
            cur2 = ""
            for s in sents:
                if cur2 and len(cur2) + len(s) + 1 > max_chars:
                    final.append(cur2.strip())
                    cur2 = s
                else:
                    cur2 = cur2 + " " + s if cur2 else s
            if cur2:
                final.append(cur2.strip())
    return final

# ---------- numbers handling ----------
NUMBER_RE = re.compile(r'(?<!\w)(?:\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+\.\d+|\d+%?)(?!\w)')
def normalize_number_token(s: str) -> str:
    s = s.strip()
    s = s.replace(",", "")
    s = s.replace("%", " percent")
    s = re.sub(r'[\$\€\£\₹]', '', s)
    s = s.rstrip(".,")
    return s.lower()

def extract_numbers(text: str) -> List[str]:
    return [normalize_number_token(r) for r in NUMBER_RE.findall(text)]

def numbers_preserved(original: str, rewritten: str) -> bool:
    o = extract_numbers(original)
    r = extract_numbers(rewritten)
    for n in o:
        if not any(n == x or n in x or x in n for x in r):
            return False
    return True

# ---------- conservative postprocessing ----------
def postprocess_conservative(text: str) -> str:
    # deterministic cleanup (no invention)
    text = text.replace("\r\n", "\n")
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ ]{2,}', ' ', text)
    # remove marker echoes
    text = text.replace(OUTPUT_START, "").replace(OUTPUT_END, "")
    # conservative synonym replacements (low probability or rule-based)
    # We apply a deterministic small set to avoid mechanical repetition across chunks
    for key, vals in SYNONYM_MAP.items():
        # replace full-word matches only, case-insensitive, keep capitalization
        pattern = re.compile(r'\b' + re.escape(key) + r'\b', flags=re.IGNORECASE)
        # choose the first candidate deterministically
        cand = vals[0]
        def repl(m):
            tok = m.group(0)
            if tok[0].isupper():
                return cand.capitalize()
            return cand
        text = pattern.sub(repl, text)
    return text.strip()

# ---------- response extraction ----------
def find_all_strings_in_json(obj: Any) -> List[str]:
    found = []
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if cur.strip():
                found.append(cur.strip())
        elif isinstance(cur, dict):
            for v in cur.values():
                stack.append(v)
        elif isinstance(cur, list):
            for v in cur:
                stack.append(v)
    return found

def extract_text_from_response(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, dict):
        try:
            return json.dumps(raw)
        except:
            return str(raw)
    # LM Studio 'results' style
    if "results" in raw and isinstance(raw["results"], list) and raw["results"]:
        r0 = raw["results"][0]
        for key in ("output_text", "output", "content", "text", "generated_text"):
            if key in r0:
                v = r0[key]
                if isinstance(v, str) and v.strip():
                    return v.strip()
                if isinstance(v, list):
                    parts = []
                    for seg in v:
                        if isinstance(seg, dict):
                            for sub in ("content", "text"):
                                if sub in seg and isinstance(seg[sub], str):
                                    parts.append(seg[sub].strip())
                                    break
                        elif isinstance(seg, str):
                            parts.append(seg.strip())
                    if parts:
                        return "\n".join(parts)
    # openai-style choices
    if "choices" in raw and isinstance(raw["choices"], list) and raw["choices"]:
        c0 = raw["choices"][0]
        if isinstance(c0, dict):
            if "message" in c0 and isinstance(c0["message"], dict):
                cont = c0["message"].get("content")
                if isinstance(cont, str) and cont.strip():
                    return cont.strip()
            if "text" in c0 and isinstance(c0["text"], str) and c0["text"].strip():
                return c0["text"].strip()
    # root-level fields
    for key in ("output","text","result","generated_text"):
        if key in raw:
            v = raw[key]
            if isinstance(v, str) and v.strip():
                return v.strip()
            if isinstance(v, list):
                joined = " ".join(str(x).strip() for x in v if isinstance(x, str))
                if joined:
                    return joined
    # fallback: longest found string
    all_strings = find_all_strings_in_json(raw)
    if all_strings:
        longest = max(all_strings, key=len)
        if len(longest.split()) > 8:
            return longest
        joined = "\n".join(all_strings)
        if len(joined.split()) > 8:
            return joined
    return json.dumps(raw)

# ---------- detect suspicious server responses ----------
def is_warning_response(text: str) -> bool:
    if not text:
        return True
    lower = text.lower()
    if "unexpected endpoint" in lower or "unexpected endpoint or method" in lower or "unknown route" in lower:
        return True
    # extremely short non-informative responses are suspicious
    if len(text.split()) <= 6 and len(text) < 200:
        return True
    return False

# ---------- debug saving ----------
def save_debug_req_resp(prefix: str, request_payload: Any, raw_resp: Any):
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    base = DEBUG_DIR / prefix
    try:
        with open(base.with_suffix(".request.json"), "w", encoding="utf-8") as f:
            json.dump(request_payload, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    try:
        with open(base.with_suffix(".response.json"), "w", encoding="utf-8") as f:
            if isinstance(raw_resp, (dict, list)):
                json.dump(raw_resp, f, ensure_ascii=False, indent=2)
            else:
                f.write(str(raw_resp))
    except Exception:
        pass

# ---------- API calling (probe or use fixed API_PATH) ----------
def call_lmstudio(prompt_text: str, model: str = MODEL, temperature: float = TEMPERATURE,
                  top_p: float = TOP_P, max_new_tokens: int = MAX_NEW_TOKENS, filename_hint: str = "chunk") -> Tuple[str, Any, str]:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    api_candidates = [
        "/v1/completions", "/v1/generate", "/v1/chat/completions",
        "/api/generate", "/generate", "/completions",
        f"/v1/engines/{model}/completions", f"/v1/models/{model}/generate"
    ]
    if API_PATH:
        api_candidates = [API_PATH]

    body_gen = {"model": model, "input": prompt_text, "temperature": temperature, "top_p": top_p, "max_new_tokens": max_new_tokens}
    body_comp = {"model": model, "prompt": prompt_text, "temperature": temperature, "top_p": top_p, "max_tokens": max_new_tokens, "n": 1, "stream": False}

    base = LMSTUDIO_API_URL.rstrip("/")
    attempt = 0
    for path in api_candidates:
        attempt += 1
        url = base + path
        try:
            if "generate" in path:
                resp = requests.post(url, headers=headers, json=body_gen, timeout=120)
            else:
                resp = requests.post(url, headers=headers, json=body_comp, timeout=120)
        except requests.RequestException as e:
            save_debug_req_resp(f"{filename_hint}_attempt{attempt}_neterr", {"url": url, "body_gen": body_gen, "body_comp": body_comp}, str(e))
            continue

        raw = None
        try:
            raw = resp.json()
        except Exception:
            raw = resp.text

        save_debug_req_resp(f"{filename_hint}_attempt{attempt}", {"url": url, "body_gen": body_gen, "body_comp": body_comp}, raw)

        if resp.status_code != 200:
            # skip non-200 replies
            continue

        candidate_text = extract_text_from_response(raw)
        if is_warning_response(candidate_text):
            log(f"Ignoring suspicious/warning response from {path}: {candidate_text[:160]!r}")
            continue

        return candidate_text, raw, path

    raise RuntimeError("Failed to call LM Studio endpoint: no valid generated text found. See ./debug/ for responses.")

# ---------- instruction-echo stripping ----------
INSTRUCTION_LINE_PATTERNS = [
    r'^\-\s*(maintain|use|write|use appropriate|write in|keep)\b',
    r'^\b(instructions|notes|requirements|requirements:)\b',
    r'^\-+\s*$'
]

def likely_instruction_lines(lines: List[str]) -> List[int]:
    idxs = []
    for i, ln in enumerate(lines):
        s = ln.strip().lower()
        if not s:
            continue
        for pat in INSTRUCTION_LINE_PATTERNS:
            if re.search(pat, s):
                idxs.append(i)
                break
    return idxs

def strip_echoed_instructions(original: str, generated: str, max_scan_lines: int = 8) -> str:
    if not generated:
        return generated
    orig_lines = [l.strip() for l in original.splitlines() if l.strip()]
    gen_lines = [l for l in generated.splitlines()]

    head_slice = gen_lines[:max_scan_lines]
    tail_slice = gen_lines[-max_scan_lines:] if len(gen_lines) >= max_scan_lines else []

    head_idxs = likely_instruction_lines(head_slice)
    tail_idxs = likely_instruction_lines(tail_slice)

    removed_any = False
    if head_idxs:
        cand_lines = [head_slice[i].strip() for i in head_idxs]
        if not any(c in "\n".join(orig_lines) for c in cand_lines):
            new_head = [ln for i, ln in enumerate(head_slice) if i not in head_idxs]
            gen_lines = new_head + gen_lines[len(head_slice):]
            removed_any = True

    gen_lines2 = gen_lines
    tail_slice2 = gen_lines2[-max_scan_lines:] if len(gen_lines2) >= max_scan_lines else []
    tail_idxs2 = likely_instruction_lines(tail_slice2)
    if tail_idxs2:
        cand_lines = [tail_slice2[i].strip() for i in tail_idxs2]
        if not any(c in "\n".join(orig_lines) for c in cand_lines):
            new_tail = [ln for i, ln in enumerate(tail_slice2) if i not in tail_idxs2]
            gen_lines = gen_lines2[:-len(tail_slice2)] + new_tail
            removed_any = True

    if not removed_any:
        return generated

    new_text = "\n".join(gen_lines)
    new_text = re.sub(r'\n{3,}', '\n\n', new_text).strip()
    return new_text

# ---------- paragraph rescue ----------
def paragraph_count(text: str) -> int:
    return len([p for p in re.split(r'\n{2,}', text) if p.strip()])

def merge_paragraphs_to_count(text: str, target_count: int) -> str:
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    if not paras:
        return text.strip()
    if len(paras) <= target_count:
        return text.strip()
    while len(paras) > target_count:
        # merge the pair with smallest combined length
        min_idx = 0
        min_len = None
        for i in range(len(paras)-1):
            L = len(paras[i].split()) + len(paras[i+1].split())
            if min_len is None or L < min_len:
                min_len = L
                min_idx = i
        merged = paras[min_idx].rstrip(" .;:") + ". " + paras[min_idx+1].lstrip()
        paras[min_idx] = merged
        del paras[min_idx+1]
    return "\n\n".join(paras)

# ---------- similarity helpers ----------
def seq_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

def word_overlap(a: str, b: str) -> float:
    def toks(s):
        s2 = re.sub(r'[^\w\s]', '', s.lower())
        return [t for t in s2.split() if len(t) > 1]
    A = set(toks(a))
    B = set(toks(b))
    if not A: return 0.0
    return len(A & B) / len(A)

def composite_similarity(a: str, b: str) -> float:
    return max(seq_similarity(a,b), word_overlap(a,b))

# ---------- helpers ----------
def is_truncated_like(text: str) -> bool:
    s = text.strip()
    if not s: return True
    if len(s) < 20: return True
    if s[-1] not in ".!?)\"'":
        if OUTPUT_END in s:
            return False
        return True
    return False

def save_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

# ---------- main processing ----------
def process_file(input_path: Path):
    log(f"Processing: {input_path}")
    content = input_path.read_text(encoding="utf-8").strip()
    if not content:
        log(f"Empty file: {input_path}, skipping.")
        return

    chunks = chunk_text_paragraphs(content, max_chars=CHUNK_MAX_CHARS)
    rewritten_chunks = []
    for i, chunk in enumerate(chunks):
        prompt = f"{OUTPUT_START}\n{chunk}\n{OUTPUT_END}\n\nInstructions: Rewrite in an academic, natural human style. Preserve facts/numbers/structure."
        attempt = 0
        success = False
        candidates = []
        while attempt < RETRIES and not success:
            attempt += 1
            try:
                gen_raw, raw_json, used_path = call_lmstudio(prompt, model=MODEL, temperature=TEMPERATURE, top_p=TOP_P, max_new_tokens=MAX_NEW_TOKENS, filename_hint=f"{input_path.stem}_chunk{i}_att{attempt}")
            except Exception as e:
                log(f"Generation error (chunk {i} attempt {attempt}): {e}")
                backoff = min(8, 0.5 * (2 ** (attempt - 1)))
                time.sleep(backoff + random.random()*0.5)
                continue

            if not gen_raw:
                log(f"No text returned for chunk {i} attempt {attempt}")
                time.sleep(0.5)
                continue

            # extract between markers if model included them
            extracted = gen_raw
            if OUTPUT_START in gen_raw and OUTPUT_END in gen_raw:
                m = re.search(re.escape(OUTPUT_START) + r"(.*?)" + re.escape(OUTPUT_END), gen_raw, flags=re.DOTALL)
                if m:
                    extracted = m.group(1).strip()

            post = postprocess_conservative(extracted)
            # remove instruction echoes conservatively
            post = strip_echoed_instructions(chunk, post)

            candidates.append({"attempt": attempt, "path": used_path, "words": len(post.split()), "paras": paragraph_count(post), "preview": post[:240]})

            # validations
            if not numbers_preserved(chunk, post):
                log(f"Number mismatch in {input_path.name} chunk {i} attempt {attempt}. Retrying with explicit numeric guard.")
                nums = extract_numbers(chunk)
                prompt = f"{OUTPUT_START}\n{chunk}\n{OUTPUT_END}\n\n(Ensure these numeric tokens appear exactly in your rewrite: {', '.join(nums)})"
                time.sleep(0.6)
                continue

            # paragraph handling
            orig_paras = paragraph_count(chunk)
            new_paras = paragraph_count(post)
            if new_paras != orig_paras:
                # attempt deterministic merge if model created more paras
                if new_paras > orig_paras and new_paras <= max(orig_paras*3, orig_paras+5):
                    merged = merge_paragraphs_to_count(post, orig_paras)
                    if numbers_preserved(chunk, merged) and not is_truncated_like(merged):
                        sim_merge = composite_similarity(chunk, merged)
                        if sim_merge >= COMPOSITE_THRESHOLD:
                            post = merged
                            log(f"Paragraph merge rescue accepted for chunk {i} (sim={sim_merge:.3f})")
                        else:
                            log(f"Paragraph merge produced sim={sim_merge:.3f} (below {COMPOSITE_THRESHOLD}); will retry.")
                            prompt = f"{OUTPUT_START}\n{chunk}\n{OUTPUT_END}\n\n(Please preserve paragraph breaks.)"
                            time.sleep(0.6)
                            continue
                    else:
                        log("Merged result failed preservation/truncation checks; retrying.")
                        prompt = f"{OUTPUT_START}\n{chunk}\n{OUTPUT_END}\n\n(Please preserve paragraph breaks.)"
                        time.sleep(0.6)
                        continue
                else:
                    # if model collapsed paragraphs or drastically changed counts, retry
                    log(f"Paragraph count mismatch (orig {orig_paras} / new {new_paras}) and not salvageable; retrying.")
                    prompt = f"{OUTPUT_START}\n{chunk}\n{OUTPUT_END}\n\n(Please preserve paragraph breaks.)"
                    time.sleep(0.6)
                    continue

            # length tolerance (relaxed)
            owords = len(chunk.split())
            nwords = len(post.split())
            low = math.floor(owords * 0.7)
            high = math.ceil(owords * 1.35)
            if not (low <= nwords <= high):
                log(f"Length out of relaxed tolerance for chunk {i} (orig {owords}, new {nwords}). Retrying.")
                prompt = f"{OUTPUT_START}\n{chunk}\n{OUTPUT_END}\n\n(Keep length similar to original; do not expand or compress excessively.)"
                time.sleep(0.6)
                continue

            # truncation check
            if is_truncated_like(post):
                log(f"Truncated-like output detected in chunk {i} attempt {attempt}. Retrying.")
                prompt = f"{OUTPUT_START}\n{chunk}\n{OUTPUT_END}\n\n(Do not truncate; produce a complete, grammatically-finished rewrite.)"
                time.sleep(0.6)
                continue

            # semantic/composite similarity
            comp = composite_similarity(chunk, post)
            seq = seq_similarity(chunk, post)
            ov = word_overlap(chunk, post)
            log(f"Similarity (chunk {i} attempt {attempt}): composite={comp:.3f}, seq={seq:.3f}, overlap={ov:.3f}")

            if comp >= COMPOSITE_THRESHOLD or seq >= SEQ_THRESHOLD or ov >= OVERLAP_THRESHOLD:
                # passed acceptance
                rewritten_chunks.append(post)
                success = True
                log(f"Accepted candidate for chunk {i} on attempt {attempt} (composite={comp:.3f}).")
                time.sleep(SLEEP_BETWEEN)
                continue

            # Multi-stage regeneration if not accepted
            # Stage 2: deterministic low-temp
            if attempt <= RETRIES - 2:
                log(f"Stage 2 deterministic regeneration (chunk {i} attempt {attempt}).")
                try:
                    gen2, raw2, path2 = call_lmstudio(prompt, model=MODEL, temperature=STAGE2_TEMP, top_p=STAGE2_TOP_P, max_new_tokens=STAGE2_MAX_NEW_TOKENS, filename_hint=f"{input_path.stem}_chunk{i}_stage2")
                    cand2 = gen2
                    if OUTPUT_START in cand2 and OUTPUT_END in cand2:
                        m2 = re.search(re.escape(OUTPUT_START) + r"(.*?)" + re.escape(OUTPUT_END), cand2, flags=re.DOTALL)
                        if m2: cand2 = m2.group(1).strip()
                    cand2 = postprocess_conservative(cand2)
                    cand2 = strip_echoed_instructions(chunk, cand2)
                    comp2 = composite_similarity(chunk, cand2)
                    log(f"Stage2 comp similarity: {comp2:.3f}")
                    if comp2 >= COMPOSITE_THRESHOLD or word_overlap(chunk, cand2) >= OVERLAP_THRESHOLD:
                        rewritten_chunks.append(cand2)
                        success = True
                        log(f"Stage2 accepted for chunk {i}.")
                        break
                except Exception as e:
                    log(f"Stage2 generation error: {e}")
                    time.sleep(0.5)
                    continue

            # Stage 3: one-shot strict (optional)
            if STAGE3_ONE_SHOT and attempt <= RETRIES - 1:
                log(f"Stage 3 one-shot strict regeneration (chunk {i} attempt {attempt}).")
                strict_prompt = f"{OUTPUT_START}\n{chunk}\n{OUTPUT_END}\n\nOne-shot example:\n{ONE_SHOT_INPUT}\n{ONE_SHOT_OUTPUT}\n\nInstructions: Only rephrase; preserve numbers and claims."
                try:
                    gen3, raw3, path3 = call_lmstudio(strict_prompt, model=MODEL, temperature=STAGE2_TEMP, top_p=STAGE2_TOP_P, max_new_tokens=STAGE2_MAX_NEW_TOKENS, filename_hint=f"{input_path.stem}_chunk{i}_stage3")
                    cand3 = gen3
                    if OUTPUT_START in cand3 and OUTPUT_END in cand3:
                        m3 = re.search(re.escape(OUTPUT_START) + r"(.*?)" + re.escape(OUTPUT_END), cand3, flags=re.DOTALL)
                        if m3: cand3 = m3.group(1).strip()
                    cand3 = postprocess_conservative(cand3)
                    cand3 = strip_echoed_instructions(chunk, cand3)
                    comp3 = composite_similarity(chunk, cand3)
                    ov3 = word_overlap(chunk, cand3)
                    log(f"Stage3 comp={comp3:.3f} ov={ov3:.3f}")
                    if comp3 >= COMPOSITE_THRESHOLD or ov3 >= OVERLAP_THRESHOLD:
                        rewritten_chunks.append(cand3)
                        success = True
                        log(f"Stage3 accepted for chunk {i}.")
                        break
                except Exception as e:
                    log(f"Stage3 generation error: {e}")
                    time.sleep(0.5)
                    continue

            # not accepted, continue loop for next attempt
            prompt = f"{OUTPUT_START}\n{chunk}\n{OUTPUT_END}\n\n(Please rephrase clearly and preserve facts.)"
            time.sleep(0.6)

        # after attempts
        if not success:
            log(f"Failed to rewrite chunk {i} of {input_path.name} after {RETRIES} attempts.")
            # save debug
            try:
                DEBUG_DIR.mkdir(parents=True, exist_ok=True)
                with open(DEBUG_DIR / f"{input_path.stem}_chunk{i}_candidates.json", "w", encoding="utf-8") as fw:
                    json.dump(candidates, fw, ensure_ascii=False, indent=2)
            except Exception:
                pass
            if FALLBACK_TO_ORIGINAL:
                log("FALLBACK_TO_ORIGINAL is enabled — writing original chunk to output.")
                rewritten_chunks.append(chunk)
            else:
                FAILED_DIR.mkdir(parents=True, exist_ok=True)
                save_text(FAILED_DIR / input_path.name, content)
                return

    final_text = "\n\n".join(rewritten_chunks)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / (input_path.stem + "_humanized" + input_path.suffix)
    save_text(out_path, final_text)
    log(f"Saved humanized file to {out_path}")

    if textstat:
        try:
            fk = textstat.flesch_reading_ease(final_text)
            log(f"Flesch reading ease (approx): {fk:.2f}")
        except Exception:
            pass

# ---------- main ----------
def main_once():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    FAILED_DIR.mkdir(parents=True, exist_ok=True)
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
            try:
                save_text(FAILED_DIR / f.name, f.read_text(encoding="utf-8"))
            except Exception:
                pass

if __name__ == "__main__":
    main_once()
