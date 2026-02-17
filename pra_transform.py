#!/usr/bin/env python3
"""
pra_transform.py

Reads:   inputs/input.txt
Writes:  outputs/output.txt

Paragraph cycle:
0: leave paragraph unchanged
1: remove last letter of every 3rd word
2: remove middle letter of every 4th word
3: leave first half unchanged, second half: remove last letter every 3rd word

Additionally:
- Introduces subtle spelling mistakes (controlled probability)
- Inserts small common filler words occasionally (and, the, a, is, am, are, in, of, to)
- Adds occasional commas to mimic human punctuation patterns
- Controls to avoid obvious or destructive edits (numbers, URLs, acronyms, short words)
"""

import re
import random
from pathlib import Path

# ---------- config ----------
INPUT_PATH = Path("inputs/input.txt")
OUTPUT_PATH = Path("outputs/output.txt")

TYPO_PROB = 0.09         # probability to attempt a subtle typo on eligible words
FILLER_PROB = 0.06       # probability to insert a filler word near an eligible spot
COMMA_PROB = 0.05        # probability to insert a comma after an eligible token
RANDOM_SEED = None       # set to int for reproducible results or None for randomness

# small list of common filler words to insert
FILLERS = ["and", "the", "a", "is", "are", "am", "in", "of", "to"]

# ---------- compiled regexes & helpers ----------
_WS_SPLIT_RE = re.compile(r'(\s+)')
_WORD_CORE_RE = re.compile(r'^(\W*)([\w\-\']+)(\W*)$')  # keep internal apostrophes/hyphens as part of word
_NUMBER_RE = re.compile(r'^[\d\.,:/%\-]+$')
_URL_EMAIL_RE = re.compile(r'(@|http[s]?://|www\.)', flags=re.IGNORECASE)
_ALL_CAPS_SHORT_RE = re.compile(r'^[A-Z]{1,3}$')
_HAS_DIGIT_RE = re.compile(r'\d')
_PUNCT_ONLY_RE = re.compile(r'^\W+$')
_SENT_END_RE = re.compile(r'[.!?]$')

VOWELS = "aeiou"
VOWEL_NEAR = {'a': ['e', 'o'], 'e': ['a', 'i'], 'i': ['e', 'o'], 'o': ['a', 'u'], 'u': ['o', 'i']}

# ---------- random seed ----------
if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED)

# ---------- token helpers ----------
def split_preserve_whitespace(text: str):
    """Split text preserving whitespace tokens."""
    return [p for p in _WS_SPLIT_RE.split(text) if p != ""]

def extract_core(token: str):
    """Return (leading_punct, core_word, trailing_punct)."""
    m = _WORD_CORE_RE.match(token)
    if m:
        return m.group(1), m.group(2), m.group(3)
    return "", token, ""

def join_token(leading: str, core: str, trailing: str) -> str:
    return f"{leading}{core}{trailing}"

# ---------- eligibility checks ----------
def is_eligible_for_typo(core: str) -> bool:
    if not core:
        return False
    if len(core) <= 3:
        return False
    if _PUNCT_ONLY_RE.match(core):
        return False
    if _HAS_DIGIT_RE.search(core):
        return False
    if _URL_EMAIL_RE.search(core):
        return False
    if _NUMBER_RE.match(core):
        return False
    if _ALL_CAPS_SHORT_RE.match(core):
        return False
    if any(ch in core for ch in ['/', '\\', '=', '<', '>', '_', '`', '|']):
        return False
    return True

def is_eligible_for_insertion(core: str) -> bool:
    # similar but allow slightly shorter words
    if not core:
        return False
    if len(core) <= 2:
        return False
    if _PUNCT_ONLY_RE.match(core):
        return False
    if _HAS_DIGIT_RE.search(core):
        return False
    if _URL_EMAIL_RE.search(core):
        return False
    if _NUMBER_RE.match(core):
        return False
    if _ALL_CAPS_SHORT_RE.match(core):
        return False
    if any(ch in core for ch in ['/', '\\', '=', '<', '>', '_', '`', '|']):
        return False
    return True

# ---------- small transformations ----------
def remove_last_letter_core(core: str) -> str:
    return "" if len(core) <= 1 else core[:-1]

def remove_middle_char_core(core: str) -> str:
    if len(core) <= 1:
        return ""
    idx = len(core) // 2
    return core[:idx] + core[idx+1:]

# ---------- subtle-typo generator ----------
def apply_typo(core: str) -> str:
    """
    Apply one subtle typo:
    - adjacent swap (most likely)
    - delete internal char
    - vowel replacement
    Keep capitalization of first character.
    """
    if not is_eligible_for_typo(core):
        return core

    strategies = ['swap', 'delete', 'vowel_replace']
    choice = random.choices(strategies, weights=[0.55, 0.25, 0.20], k=1)[0]

    n = len(core)
    if n <= 4:
        choice = 'swap'

    is_cap = core[0].isupper()
    core_lower = core.lower()

    if choice == 'swap':
        if n < 3:
            new = core_lower
        else:
            # choose an internal index to swap with next char
            i = random.randint(1, max(1, n - 3)) if n >= 4 else 1
            lst = list(core_lower)
            # ensure i+1 valid
            j = min(i + 1, n - 1)
            lst[i], lst[j] = lst[j], lst[i]
            new = "".join(lst)

    elif choice == 'delete':
        if n <= 3:
            new = core_lower
        else:
            i = random.randint(1, n - 2)
            new = core_lower[:i] + core_lower[i+1:]

    elif choice == 'vowel_replace':
        vowel_idxs = [i for i, ch in enumerate(core_lower) if ch in VOWELS and 0 < i < n-1]
        if not vowel_idxs:
            # fallback swap
            if n >= 3:
                i = random.randint(1, n - 2)
                lst = list(core_lower)
                j = min(i + 1, n - 1)
                lst[i], lst[j] = lst[j], lst[i]
                new = "".join(lst)
            else:
                new = core_lower
        else:
            i = random.choice(vowel_idxs)
            ch = core_lower[i]
            choices = VOWEL_NEAR.get(ch, [])
            if not choices:
                j = min(i + 1, n - 1)
                lst = list(core_lower)
                lst[i], lst[j] = lst[j], lst[i]
                new = "".join(lst)
            else:
                replacement = random.choice(choices)
                new = core_lower[:i] + replacement + core_lower[i+1:]
    else:
        new = core_lower

    if is_cap and new:
        new = new[0].upper() + new[1:]
    return new

# ---------- filler & comma insertion helpers ----------
def maybe_insert_filler_before_after(tokens, index, place='after'):
    """Return filler string (no surrounding spaces) or None."""
    if random.random() >= FILLER_PROB:
        return None
    filler = random.choice(FILLERS)
    # if placing before, sometimes capitalize if it's likely sentence start
    if place == 'before':
        prev_tok = tokens[index-1] if index-1 >= 0 else ""
        if prev_tok and _SENT_END_RE.search(prev_tok.strip()) and random.random() < 0.15:
            filler = filler.capitalize()
    return filler

def maybe_insert_comma_after_trailing(trailing: str) -> str:
    """Return modified trailing punctuation with possible comma inserted."""
    if random.random() >= COMMA_PROB:
        return trailing
    if ',' in trailing:
        return trailing
    if trailing:
        return ',' + trailing
    else:
        return ','

# ---------- main token processors ----------
def process_every_nth(tokens, n, action_fn, start_index=0):
    """
    Process tokens (list) and return resulting string.
    Applies action_fn to every nth word, then may apply a typo/filler/comma.
    """
    out_parts = []
    word_count = 0
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t.isspace():
            out_parts.append(t)
            i += 1
            continue

        word_count += 1
        leading, core, trailing = extract_core(t)
        modified_core = core

        # apply main action (nth)
        if ((word_count + start_index) % n) == 0 and core:
            modified_core = action_fn(core)

        # apply typo probabilistically
        if modified_core and random.random() < TYPO_PROB and is_eligible_for_typo(modified_core):
            modified_core = apply_typo(modified_core)

        # maybe insert filler before or after (rare)
        inserted_before = None
        inserted_after = None
        if is_eligible_for_insertion(core):
            if random.random() < (FILLER_PROB / 2):
                inserted_before = maybe_insert_filler_before_after(tokens, i, place='before')
            if random.random() < (FILLER_PROB / 2):
                inserted_after = maybe_insert_filler_before_after(tokens, i, place='after')

        # maybe add comma in trailing
        new_trailing = maybe_insert_comma_after_trailing(trailing)

        # append insertion before (with single spaces)
        if inserted_before:
            out_parts.append(' ' + inserted_before + ' ')
        out_parts.append(join_token(leading, modified_core, new_trailing))
        if inserted_after:
            out_parts.append(' ' + inserted_after + ' ')

        i += 1

    # join and collapse multiple spaces to single
    combined = "".join(out_parts)
    combined = re.sub(r'\s{2,}', ' ', combined)
    return combined

def process_remove_middle_every_nth(tokens, n, start_index=0):
    return process_every_nth(tokens, n, remove_middle_char_core, start_index=start_index)

# ---------- paragraph-level helpers ----------
def split_paragraphs(text: str):
    parts = re.split(r'\n\s*\n+', text.strip())
    return [p for p in (p.strip() for p in parts) if p]

def split_preserve_whitespace(text: str):
    return [p for p in _WS_SPLIT_RE.split(text) if p != ""]

def words_only(tokens):
    return [(i, t) for i, t in enumerate(tokens) if not t.isspace()]

# ---------- paragraph processing (cycle) ----------
def process_paragraph(paragraph: str, idx: int) -> str:
    tokens = split_preserve_whitespace(paragraph)
    mod = idx % 4

    if mod == 0:
        # leave unchanged
        return paragraph

    if mod == 1:
        return process_every_nth(tokens, 3, remove_last_letter_core, start_index=0)

    if mod == 2:
        return process_remove_middle_every_nth(tokens, 4, start_index=0)

    # mod == 3 : keep first half of words unchanged, operate on second half
    word_tokens = words_only(tokens)
    total = len(word_tokens)
    if total == 0:
        return paragraph
    half = total // 2
    split_token_index = word_tokens[half][0] if half < len(word_tokens) else len(tokens)

    first = tokens[:split_token_index]
    second = tokens[split_token_index:]
    processed_second = process_every_nth(second, 3, remove_last_letter_core, start_index=0)

    first_text = "".join(first)
    # ensure spacing between halves
    if first_text and not first_text.endswith(" ") and processed_second and not processed_second.startswith(" "):
        return first_text + " " + processed_second
    return first_text + processed_second

# ---------- main ----------
def main():
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    if not INPUT_PATH.exists():
        print(f"Input file not found: {INPUT_PATH}")
        return

    raw = INPUT_PATH.read_text(encoding="utf-8")
    paras = split_paragraphs(raw)
    processed = [process_paragraph(p, i) for i, p in enumerate(paras)]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n\n".join(processed), encoding="utf-8")
    print(f"Processed {len(paras)} paragraphs. Output saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
