"""
Humanizer automation pipeline for LM Studio (Mistral-7B).
Save as humanizer_pipeline.py and run with Python 3.9+.

Dependencies:
    pip install requests regex nltk textstat
    (nltk: for sentence tokenization; textstat: for readability metrics)

If you don't want to install nltk, the script includes a very small fallback sentence splitter.

LM Studio API:
 - Set LMSTUDIO_API_URL to your local LM Studio base URL (e.g., http://127.0.0.1:11434)
 - The script hits the "generate" style endpoint commonly exposed as /v1/generate or /v1/completions.
   If your LM Studio uses a different path, update `api_path` accordingly.

This pipeline:
 - loads .txt files from ./inputs
 - splits long text into chunks
 - sends rewrite prompt to the model
 - applies safety/validation checks (numbers preserved)
 - writes output .txt files to ./outputs
 - moves problematic files to ./failed for manual review
"""

import os
import time
import re
import json
import random
from pathlib import Path
from typing import List
import requests

sent_tokenize = None   # Force use of fallback splitter


try:
    import textstat
except Exception:
    textstat = None

# ---------- User configurable settings ----------
LMSTUDIO_API_URL = "http://127.0.0.1:11434"   # <-- set to your LM Studio base URL
MODEL = "mistralai/mistral-7b-instruct-v0.3"  # change if needed (exact model id in LM Studio)
API_KEY = None                                # if your local server uses an API key set it here

INPUT_DIR = Path("./inputs")
OUTPUT_DIR = Path("./outputs")
FAILED_DIR = Path("./failed")
LOG_PATH = Path("./humanizer_log.txt")

# CHUNK_MAX_CHARS = 1000  # chunk size for each call (adjust if you hit OOM)
# TEMPERATURE = 0.3
# TOP_P = 0.9
# MAX_NEW_TOKENS = 512
# RETRIES = 8              # retries if validation fails
# SLEEP_BETWEEN = 0.4      # seconds between requests to avoid rate issues

CHUNK_MAX_CHARS = 1400
CHUNK_OVERLAP = 200

TEMPERATURE = 0.2
TOP_P = 0.8
TOP_K = 40

MAX_NEW_TOKENS = 450

RETRIES = 10
VALIDATION_STRICTNESS = 0.6

SLEEP_BETWEEN = 0.25

ENABLE_PARAGRAPH_RESCUE = True
LOG_FAILED_CHUNKS = True
SAVE_RECOVERY_VERSION = True

# Prompt template (detector-resistant + strictly academic)
PROMPT_TEMPLATE = """
Your task is to carefully rewrite the provided text so it reads as if produced by a real human academic writer.
This prompt contains detailed, strict, and non-negotiable instructions. Follow all of them exactly.

---------------------------------------------------------------------------
GENERAL OBJECTIVE
---------------------------------------------------------------------------
1. The rewritten output must sound human, academic, and professional.
2. The meaning, message, and factual content must remain exactly the same.
3. The output must not trigger AI-detection systems due to robotic style.

---------------------------------------------------------------------------
CONTENT PRESERVATION RULES (DO NOT BREAK THESE)
---------------------------------------------------------------------------
4. Do NOT add new arguments, examples, explanations, or interpretations.
5. Do NOT invent new facts, dates, numbers, names, or technical terms.
6. Do NOT remove essential content from the original.
7. Do NOT introduce ideas that are not present in the source.
8. Do NOT expand the text; keep the length approximately the same.
9. Do NOT compress the text excessively; keep all details intact.
10. Do NOT change the structure of the information being conveyed.
11. Do NOT change the meaning or intention of any sentence.
12. Do NOT introduce summaries or conclusions unless they already exist.
13. Do NOT turn single sentences into long paragraphs.
14. Do NOT merge unrelated points or split one point into many.

---------------------------------------------------------------------------
ACADEMIC TONE REQUIREMENTS
---------------------------------------------------------------------------
15. Maintain a formal, academic tone throughout.
16. Use precise, clear, and well-structured language.
17. Avoid slang, casual phrasing, and conversational fillers.
18. Avoid over-ornamented or poetic language; stay academic.
19. Do not be overly dramatic or emotional in tone.
20. Avoid excessive simplifications; keep intellectual depth.

---------------------------------------------------------------------------
HUMAN-LIKE STYLE RULES
---------------------------------------------------------------------------
21. Introduce natural variation in sentence length and structure.
22. Use subtle and realistic transitions between ideas.
23. Maintain an organic flow that feels written by a real person.
24. Avoid mechanical or algorithmic repetition of patterns.
25. Avoid symmetrical sentence constructions.
26. Avoid template-sounding phrases like “In conclusion,” unless originally present.
27. Use slightly imperfect but professional human rhythm.
28. Insert gentle natural hesitations (e.g., “in some cases,” “to some extent”) ONLY if consistent with the original meaning.
29. Do not overuse rare vocabulary; keep the style natural.
30. Avoid overly predictable academic clichés.

---------------------------------------------------------------------------
STRUCTURAL & FORMATTING RULES
---------------------------------------------------------------------------
31. Keep the paragraph count the same as the input.
32. Preserve the order and logical development of ideas.
33. Do not restructure the entire piece.
34. Do not add headings, bullet points, or formatting not present in the source.
35. Ensure coherence and continuity from sentence to sentence.

---------------------------------------------------------------------------
STRICT LENGTH CONTROL
---------------------------------------------------------------------------
36. The rewritten text must stay within ±5% of the original word count.
37. Do NOT inflate the text to appear more academic.
38. Do NOT shorten it excessively.
39. If the model attempts to elaborate, STOP and revert to the original meaning.

---------------------------------------------------------------------------
NO META-COMMENTARY OR EXPLANATIONS
---------------------------------------------------------------------------
40. Do NOT include analysis of the text.
41. Do NOT mention these instructions.
42. Do NOT describe the changes you made.
43. Do NOT include disclaimers or apologies.
44. Do NOT explain grammar or reasoning.
45. Output only the rewritten text.

---------------------------------------------------------------------------
ANTI-HALLUCINATION SAFEGUARDS
---------------------------------------------------------------------------
46. If uncertain, keep the original phrasing rather than inventing content.
47. If a concept is unfamiliar, rephrase minimally instead of expanding.
48. If the original sentence is already clear, adjust stylistically but not semantically.
49. Never generate speculative or additional information beyond what is provided.

---------------------------------------------------------------------------
FINAL EXECUTION RULE
---------------------------------------------------------------------------
50. Produce a clear, academic, human-sounding rewrite that is faithful to the original text in meaning, structure, and length. Nothing more.

---------------------------------------------------------------------------
TEXT TO REWRITE:
{text}
"""



# PROMPT_TEMPLATE = """
# Humanize the given text, it should not be caught by any AI detectors. Keep all the information similar, but change the phrasing so that it does not read as if written by an AI system
# Rewrite the text below following these rules. Return only the revised version.
# {text}
# """

# PROMPT_TEMPLATE = """
# You are an experienced academic editor who rewrites text so it reads as if written by a real human student or researcher, not an AI system.

# Your task:
# - Rewrite the text using natural human rhythm: slight variation in sentence length, occasional mild asymmetry, and subtle stylistic imperfections.
# - Maintain an academic, professional tone without sounding overly polished or formulaic.
# - Remove all AI-like patterns: overly consistent cadence, repeated phrasing, generic transitions, “summary-like” sentence endings, and excessive clarity.
# - Do NOT add new information, claims, examples, or sources.
# - Preserve all technical terms, citations, and key ideas exactly as they are.
# - Keep reasoning structure identical but allow micro-level stylistic differences.
# - Ensure the text feels like part of a larger essay: no introductions, no conclusions, no resets.
# - Avoid robotic precision; instead, write with the slightly varied style of a human who understands the topic well.


# Rewrite the text below following these rules. Return only the revised version and no extra texts.
# {text}
# """
# PROMPT_TEMPLATE = """
# You are a tired skilled human academic writer. 
# Rewrite the text so it resembles natural human writing rather than machine-generated prose.

# Your rewrite must follow all these rules:

# 1. Keep every fact, statistic, date, and name exactly unchanged.
# 2. Preserve the same meaning, claims, and academic tone.
# 3. Vary sentence rhythm in a natural human way:
#    - some sentences slightly shorter,
#    - some longer with embedded clauses,
#    - occasional mildly asymmetrical phrasing.
# 4. Reorder clauses or phrases when appropriate to break AI-like structure.
# 5. Change connective words with natural human alternatives 
#    (e.g., “however,” → “even so,” ; “therefore,” → “as a result,”).
# 6. Introduce subtle human-specific stylistic cues:
#    - mild emphasis with commas,
#    - slight restructuring of ideas,
#    - varying placement of qualifiers.
# 7. Avoid AI-typical repetition, symmetry, or overly clean parallelism.
# 8. Do NOT add or remove information. Do NOT invent examples.
# 9. Do NOT summarize or generalize the passage.
# 10. Output only the rewritten text.
# 11. Write it in humman like style .
# 12. Do not repeat words.

# --- TEXT ---
# {text}
# --- END ---
# """



# ---------- helper funcs ----------
def simple_sentence_split(text: str) -> List[str]:
    if sent_tokenize:
        sents = sent_tokenize(text)
    else:
        # very small fallback: split on ., ?, !
        sents = re.split(r'(?<=[\.\?\!])\s+', text.strip())
    return [s for s in sents if s.strip()]

def chunk_text_paragraphs(text: str, max_chars: int = 1500) -> List[str]:
    # prefer paragraph splits (user may have '\n\n' paragraphs)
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
    # if a chunk is still too big, split by sentences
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
    # Returns numbers as strings found in text
    return NUMBER_RE.findall(text)

def numbers_preserved(original: str, rewritten: str) -> bool:
    o_nums = extract_numbers(original)
    r_nums = extract_numbers(rewritten)
    # quick check: all original numbers must appear somewhere in rewritten
    for n in o_nums:
        if n not in r_nums:
            return False
    return True

def call_lmstudio_generate(prompt_text: str, model: str = MODEL, temperature: float = TEMPERATURE,
                           top_p: float = TOP_P, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    """
    Tries common LM Studio endpoints. Adjust api_path if your server expects something else.
    Returns the model-generated text (string).
    """
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    # Preferred attempt: LM Studio OpenAI-compatible /v1/generate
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
                    # many /v1/generate return {"results":[{"output":"..."}]} or choices
                    if isinstance(data, dict):
                        # attempt common fields
                        if "results" in data and isinstance(data["results"], list) and data["results"]:
                            out = data["results"][0].get("output") or data["results"][0].get("content") or ""
                            if isinstance(out, list):  # sometimes "output" is list of dicts
                                # combine text segments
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
                        # fallback: dump entire json
                        return json.dumps(data)
                else:
                    # not 200 - try next
                    pass
            else:
                resp = requests.post(url, headers=headers, json=body_completion_style, timeout=120)
                if resp.status_code == 200:
                    data = resp.json()
                    # openai-style
                    if "choices" in data and data["choices"]:
                        text = data["choices"][0].get("text") or data["choices"][0].get("message", {}).get("content")
                        return text or json.dumps(data)
                    # some other style
                    if "result" in data:
                        return data["result"]
                    return json.dumps(data)
        except requests.RequestException as e:
            # try next endpoint candidate
            continue

    raise RuntimeError("Failed to call LM Studio endpoint: tried multiple API paths. "
                       "Check LMSTUDIO_API_URL and endpoint routes.")

def postprocess_subtle_variation(text: str) -> str:
    """
    Apply conservative post-processing to introduce micro-variations while keeping academic tone.
    - Avoid contractions (user wanted academic)
    - Make minor passive/active adjustments randomly
    - Replace a small selection of innocuous synonyms to vary token choices
    """
    # small synonym map (academic-safe)
    synonyms = {
        "utilize": ["use"],
        "demonstrate": ["show"],
        "significant": ["notable", "substantial"],
        "in addition": ["furthermore"],
        "however": ["nevertheless", "nonetheless"],
    }

    # apply a few random synonym swaps (but do not change technical terms that are CamelCase or contain numbers)
    def safe_replace(match):
        token = match.group(0)
        if token.lower() in synonyms and random.random() < 0.25:
            cand = random.choice(synonyms[token.lower()])
            # preserve capitalization
            if token[0].isupper():
                cand = cand.capitalize()
            return cand
        return token

    # pattern matches whole-word keys from synonyms keys (case-insensitive)
    pattern = re.compile(r'\b(' + '|'.join(re.escape(k) for k in synonyms.keys()) + r')\b', flags=re.IGNORECASE)
    new_text = pattern.sub(safe_replace, text)

    # randomly (rarely) merge a short sentence into previous to vary rhythm
    if random.random() < 0.18:
        sents = simple_sentence_split(new_text)
        if len(sents) >= 2:
            idx = random.randrange(1, len(sents))
            # only merge if the chosen sentence is short
            if len(sents[idx]) < 80:
                sents[idx-1] = sents[idx-1].rstrip(" .") + ". " + sents[idx]
                del sents[idx]
                new_text = " ".join(sents)

    return new_text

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
        prompt = PROMPT_TEMPLATE.format(text=chunk)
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
                # tighten the prompt by adding a short extra guard
                prompt = PROMPT_TEMPLATE.format(text=chunk) + "\n\n(IMPORTANT: Ensure every numeric token from the original text appears exactly in your rewrite.)\n"
                time.sleep(0.8)
                continue

            # postprocess subtle variations while keeping academic tone
            post = postprocess_subtle_variation(generated.strip())
            # validation again after postprocess
            if not numbers_preserved(chunk, post):
                log(f"Postprocess broke numbers for {input_path.name} chunk {i} attempt {attempt}. Skipping postprocess.")
                post = generated.strip()

            rewritten_chunks.append(post)
            success = True
            time.sleep(SLEEP_BETWEEN)  # polite pace

        if not success:
            log(f"Failed to reliably rewrite chunk {i} of {input_path.name} after {RETRIES} retries. Saving to failed.")
            FAILED_DIR.mkdir(parents=True, exist_ok=True)
            save_text(FAILED_DIR / input_path.name, content)
            return

    # join chunks back into a single text
    final_text = "\n\n".join(rewritten_chunks)
    out_path = OUTPUT_DIR / (input_path.stem + "_humanized" + input_path.suffix)
    save_text(out_path, final_text)
    log(f"Saved humanized file to {out_path}")

    # optional: compute readability metrics if textstat available
    if textstat:
        fk = textstat.flesch_reading_ease(final_text)
        log(f"Flesch reading ease (approx): {fk:.2f}")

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
