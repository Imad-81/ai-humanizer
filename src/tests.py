# tests.py
"""
Super-robust, comprehensive test-suite for the Humanizer pipeline.

(Full-featured strict runner added: run_strict_tests)
Author: (generated)
Date: 2025-11-27
"""

import re
import math
import json
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import List, Tuple, Dict, Callable, Optional, Any

# -----------------------------
# ========== CONFIG ===========
# -----------------------------
# You can tune these values to be stricter or looser.
# This configuration is more strict than the previous defaults.
SENTENCE_COVERAGE_THRESHOLD = 0.90  # require 90% coverage by default
MIN_WORD_RATIO = 0.92
MAX_WORD_RATIO = 1.10
MIN_CHANGED_WORD_RATIO = 0.06
MAX_CHANGED_WORD_RATIO = 0.60

TYPE_TOKEN_RATIO_MIN = 0.40
MAX_TOP_NGRAM_REPEAT_RATE = 0.08   # fraction of repeated ngrams (n=3)
TOP_NGRAM_N = 3
MAX_WORD_REPEAT_RATIO = 0.10
SENTENCE_BURSTINESS_MIN = 0.18

MIN_LEXICAL_ENTROPY = 3.4

MAX_PASSIVE_SENT_RATIO = 0.30

MAX_NEW_PROPER_NOUNS = 0

DISALLOW_CONTRACTIONS = True
DISALLOW_SLANG = True

SLANG_WORDS = {
    "kinda","sorta","gonna","wanna","ain't","aint","gimme","lemme","dunno","lol",
    "lmao","omg","bruh","dude","bro","ya","yall","ya'll","tho","cuz","cus","btw",
    "fyi","idk","imo","ikr","meh","basically","literally","w/e","tho"
}

CITATION_PATTERNS = [
    re.compile(r'\[\d+\]'),                        # [1]
    re.compile(r'\([A-Z][a-zA-Z]+,\s*\d{4}\)')     # (Smith, 2020)
]

NUMBER_RE = re.compile(r'(?<!\w)(?:\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+\.\d+|\d+)(?!\w)')
URL_RE = re.compile(r'https?://\S+|\bwww\.\S+')
EMAIL_RE = re.compile(r'\b[\w\.-]+@[\w\.-]+\.\w+\b')
CONTRACTIONS_RE = re.compile(r"\b(?:[A-Za-z]+n't|[A-Za-z]+'[A-Za-z]{1,3})\b")
SENTENCE_SPLIT_RE = re.compile(r'(?<=[\.\?\!])\s+')

TEST_PASS_THRESHOLD = 0.85

EMBEDDING_SIMILARITY_MIN = 0.80
MAX_SAMPLE_WORDS_FOR_SLOW_TESTS = 4000

# Strict-run engine defaults
STRICT_MAX_ATTEMPTS = 6
STRICT_WAIT_SECONDS = 0.75
STRICT_REQUIRE_CONSECUTIVE_PASSES = 2  # require this many consecutive passing attempts to be considered stable
STRICT_SAVE_HISTORY_PATH = None  # set to a path string to save JSON history

# Optional spaCy / embedding hooks (unchanged)
_SPACY_NLP = None
try:
    import spacy  # type: ignore
    try:
        _SPACY_NLP = spacy.load("en_core_web_sm")
    except Exception:
        _SPACY_NLP = None
except Exception:
    _SPACY_NLP = None

EMBEDDING_FN: Optional[Callable[[List[str]], List[List[float]]]] = None

# -----------------------------
# ========== HELPERS ==========
# -----------------------------
def _lower_words(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(r'\w+', text.lower())

def _tokens_with_punct(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(r'\w+|\S', text)

def _sentences(text: str) -> List[str]:
    if not text:
        return []
    sents = SENTENCE_SPLIT_RE.split(text.strip())
    return [s.strip() for s in sents if s.strip()]

def _ngrams(words: List[str], n: int) -> List[str]:
    if len(words) < n:
        return []
    return [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]

def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x*y for x,y in zip(a,b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

class _CachedText:
    __slots__ = ("text", "words", "tokens", "sentences", "ngrams2", "ngrams3", "word_counts", "total_words")
    def __init__(self, text: str):
        self.text = text or ""
        self.words = _lower_words(self.text)
        self.tokens = _tokens_with_punct(self.text)
        self.sentences = _sentences(self.text)
        self.ngrams2 = set(_ngrams(self.words, 2))
        self.ngrams3 = set(_ngrams(self.words, 3))
        self.word_counts = Counter(self.words)
        self.total_words = len(self.words)

# -----------------------------
# ========== TESTS ============
# -----------------------------
def extract_numbers(text: str) -> List[str]:
    return NUMBER_RE.findall(text or "")

def test_numbers_preserved(original: str, rewritten: str) -> Tuple[bool,str,float,dict]:
    o_nums = extract_numbers(original)
    if not o_nums:
        return True, "No numeric tokens in original", 1.0, {}
    r_nums = extract_numbers(rewritten)
    rset = set(r_nums)
    missing = [n for n in o_nums if n not in rset]
    if missing:
        return False, f"Missing numeric tokens: {missing}", float(len(missing)), {"missing": missing}
    return True, "All numeric tokens preserved", 1.0, {}

def test_citations_preserved(original: str, rewritten: str) -> Tuple[bool,str,float,dict]:
    missing = []
    for pat in CITATION_PATTERNS:
        for m in pat.findall(original or ""):
            if m not in (rewritten or ""):
                missing.append(m)
    if missing:
        return False, f"Missing citations: {missing}", float(len(missing)), {"missing": missing}
    return True, "Citations preserved", 1.0, {}

def test_no_new_urls_emails(original: str, rewritten: str) -> Tuple[bool,str,float,dict]:
    orig_urls = set(URL_RE.findall(original or "")) | set(EMAIL_RE.findall(original or ""))
    new_urls = set(URL_RE.findall(rewritten or "")) | set(EMAIL_RE.findall(rewritten or ""))
    added = list(new_urls - orig_urls)
    if added:
        return False, f"New URLs/emails added: {added}", float(len(added)), {"added": added}
    return True, "No new URLs/emails", 1.0, {}

def test_word_count_ratio(original_cache: _CachedText, rewritten_cache: _CachedText) -> Tuple[bool,str,float,dict]:
    o_wc = original_cache.total_words
    r_wc = rewritten_cache.total_words
    if o_wc == 0:
        return True, "Original empty", 1.0, {"o_wc":0, "r_wc": r_wc}
    ratio = r_wc / o_wc
    if ratio < MIN_WORD_RATIO:
        return False, f"Rewritten too short (ratio={ratio:.2f})", ratio, {"ratio": ratio, "o_wc": o_wc, "r_wc": r_wc}
    if ratio > MAX_WORD_RATIO:
        return False, f"Rewritten too long (ratio={ratio:.2f})", ratio, {"ratio": ratio, "o_wc": o_wc, "r_wc": r_wc}
    return True, f"Word-count ratio OK ({ratio:.2f})", ratio, {"ratio": ratio, "o_wc": o_wc, "r_wc": r_wc}

def test_changed_word_ratio(original_cache: _CachedText, rewritten_cache: _CachedText) -> Tuple[bool,str,float,dict]:
    o_words = set(original_cache.words)
    r_words = rewritten_cache.words
    if not r_words:
        return False, "Rewritten empty", 0.0, {}
    common = sum(1 for w in r_words if w in o_words)
    unchanged_ratio = common / len(r_words)
    changed_ratio = 1.0 - unchanged_ratio
    if changed_ratio < MIN_CHANGED_WORD_RATIO:
        return False, f"Not enough stylistic change (changed_ratio={changed_ratio:.2f})", changed_ratio, {"changed_ratio": changed_ratio}
    if changed_ratio > MAX_CHANGED_WORD_RATIO:
        return False, f"Excessive replacement (changed_ratio={changed_ratio:.2f})", changed_ratio, {"changed_ratio": changed_ratio}
    return True, f"Changed-words OK ({changed_ratio:.2f})", changed_ratio, {"changed_ratio": changed_ratio}

def test_sentence_coverage(original_cache: _CachedText, rewritten_cache: _CachedText) -> Tuple[bool,str,float,dict]:
    orig_sents = original_cache.sentences
    rew_sents = rewritten_cache.sentences
    if not orig_sents:
        return True, "No original sentences", 1.0, {}
    rew_ngram_sets = []
    for r in rew_sents:
        r_words = re.findall(r'\w+', r.lower())
        s = set(_ngrams(r_words, 2)) | set(_ngrams(r_words, 3))
        rew_ngram_sets.append(s)
    covered = 0
    for o in orig_sents:
        o_words = re.findall(r'\w+', o.lower())
        if not o_words:
            covered += 1
            continue
        o_ngrams = set(_ngrams(o_words, 2)) | set(_ngrams(o_words, 3))
        if not o_ngrams:
            if any(o.strip() in r for r in rew_sents):
                covered += 1
            continue
        matched = False
        for s in rew_ngram_sets:
            if not s:
                continue
            inter = o_ngrams & s
            if len(inter) >= max(1, int(0.20 * max(1, len(o_ngrams)))):
                matched = True
                break
        if matched:
            covered += 1
            continue
        for r in rew_sents:
            ratio = SequenceMatcher(None, re.sub(r'\s+',' ', o), re.sub(r'\s+',' ', r)).ratio()
            if ratio >= 0.66:
                matched = True
                break
        if matched:
            covered += 1
    coverage = covered / len(orig_sents)
    if coverage < SENTENCE_COVERAGE_THRESHOLD:
        return False, f"Low sentence coverage ({coverage:.2f})", coverage, {"coverage": coverage}
    return True, f"Sentence coverage OK ({coverage:.2f})", coverage, {"coverage": coverage}

def _sentence_length_stats(cache: _CachedText) -> Tuple[float,float,float]:
    lens = [len(re.findall(r'\w+', s)) for s in cache.sentences if len(re.findall(r'\w+', s))>0]
    if not lens:
        return 0.0, 0.0, 0.0
    mean = sum(lens)/len(lens)
    variance = sum((x-mean)**2 for x in lens)/len(lens)
    std = math.sqrt(variance)
    cov = (std/mean) if mean>0 else 0.0
    return mean, std, cov

def test_repetition_and_burstiness(rewritten_cache: _CachedText) -> Tuple[bool,str,float,dict]:
    total = rewritten_cache.total_words
    if total == 0:
        return False, "Rewritten empty", 0.0, {}
    types = len(set(rewritten_cache.words))
    type_token_ratio = (types / total) if total>0 else 0.0
    ngrams3 = _ngrams(rewritten_cache.words, TOP_NGRAM_N)
    repeats = 0
    if ngrams3:
        cnt = Counter(ngrams3)
        repeats = sum(v-1 for v in cnt.values() if v>1)
        ngram_repeat_rate = repeats / len(ngrams3)
    else:
        ngram_repeat_rate = 0.0
    word_repeat_ratio = 0.0
    if rewritten_cache.word_counts:
        most_common = rewritten_cache.word_counts.most_common(1)[0][1]
        word_repeat_ratio = most_common / total
    s_mean, s_std, s_cov = _sentence_length_stats(rewritten_cache)
    if type_token_ratio < TYPE_TOKEN_RATIO_MIN:
        return False, f"Low lexical diversity (TTR={type_token_ratio:.2f})", type_token_ratio, {"ttr": type_token_ratio}
    if ngram_repeat_rate > MAX_TOP_NGRAM_REPEAT_RATE:
        return False, f"High ngram repeat rate ({ngram_repeat_rate:.2f})", ngram_repeat_rate, {"ngram_repeat_rate": ngram_repeat_rate, "repeats": repeats}
    if word_repeat_ratio > MAX_WORD_REPEAT_RATIO:
        return False, f"High single-word repetition ({word_repeat_ratio:.2f})", word_repeat_ratio, {"word_repeat_ratio": word_repeat_ratio}
    if s_cov < SENTENCE_BURSTINESS_MIN:
        return False, f"Low sentence-length variance (cov={s_cov:.2f})", s_cov, {"sentence_cov": s_cov}
    return True, "Repetition and burstiness OK", ngram_repeat_rate, {"ttr": type_token_ratio, "ngram_repeat_rate": ngram_repeat_rate, "word_repeat_ratio": word_repeat_ratio, "sentence_cov": s_cov}

def _lexical_entropy(cache: _CachedText) -> float:
    words = cache.words
    if not words:
        return 0.0
    cnt = cache.word_counts
    total = len(words)
    ent = 0.0
    for _, v in cnt.items():
        p = v / total
        ent -= p * math.log2(p)
    return ent

def test_lexical_entropy(rewritten_cache: _CachedText) -> Tuple[bool,str,float,dict]:
    ent = _lexical_entropy(rewritten_cache)
    if ent < MIN_LEXICAL_ENTROPY:
        return False, f"Low lexical entropy ({ent:.2f})", ent, {"entropy": ent}
    return True, f"Lexical entropy OK ({ent:.2f})", ent, {"entropy": ent}

def test_contractions(rewritten_text: str) -> Tuple[bool,str,float,dict]:
    if not DISALLOW_CONTRACTIONS:
        return True, "Contractions allowed", 1.0, {}
    found = CONTRACTIONS_RE.findall(rewritten_text or "")
    if found:
        return False, f"Contractions found: {list(set(found))[:8]}", float(len(found)), {"contractions": list(set(found))}
    return True, "No contractions", 1.0, {}

def test_slang(rewritten_cache: _CachedText) -> Tuple[bool,str,float,dict]:
    if not DISALLOW_SLANG:
        return True, "Slang allowed", 1.0, {}
    found = [w for w in set(rewritten_cache.words) if w in SLANG_WORDS]
    if found:
        return False, f"Slang tokens found: {found[:12]}", float(len(found)), {"slang_found": found[:50]}
    return True, "No slang", 1.0, {}

def _extract_proper_nouns_spacy(text: str) -> List[str]:
    if not _SPACY_NLP:
        return []
    doc = _SPACY_NLP(text)
    return [ent.text for ent in doc.ents if ent.label_ in ("PERSON","ORG","GPE","LOC","PRODUCT","NORP","WORK_OF_ART")]

def _extract_proper_nouns_heuristic(text: str) -> List[str]:
    if not text:
        return []
    tokens = re.findall(r'\b[A-Z][a-zA-Z]+\b', text)
    return list(dict.fromkeys(tokens))

def _extract_proper_nouns(text: str) -> List[str]:
    if _SPACY_NLP:
        try:
            return _extract_proper_nouns_spacy(text)
        except Exception:
            return _extract_proper_nouns_heuristic(text)
    return _extract_proper_nouns_heuristic(text)

def test_added_proper_nouns(original_cache: _CachedText, rewritten_cache: _CachedText) -> Tuple[bool,str,float,dict]:
    orig_pns = _extract_proper_nouns(original_cache.text)
    rew_pns = _extract_proper_nouns(rewritten_cache.text)
    new = [p for p in rew_pns if p not in orig_pns]
    if new and len(new) > MAX_NEW_PROPER_NOUNS:
        return False, f"New proper nouns introduced: {new[:8]}", float(len(new)), {"new_pns": new}
    return True, "No new proper nouns", 1.0, {}

def test_passive_voice(rewritten_text: str) -> Tuple[bool,str,float,dict]:
    if _SPACY_NLP:
        try:
            doc = _SPACY_NLP(rewritten_text)
            passive_count = 0
            total = 0
            for sent in doc.sents:
                total += 1
                for tok in sent:
                    if tok.dep_ == "auxpass" or (tok.tag_ == "VBN" and any(c.dep_ == "auxpass" for c in tok.children)):
                        passive_count += 1
                        break
            ratio = passive_count / (total if total>0 else 1)
            if ratio > MAX_PASSIVE_SENT_RATIO:
                return False, f"High passive voice ratio ({ratio:.2f})", ratio, {"passive_count": passive_count, "total_sents": total}
            return True, f"Passive voice OK ({ratio:.2f})", ratio, {"passive_count": passive_count, "total_sents": total}
        except Exception:
            pass
    sents = _sentences(rewritten_text)
    passive_count = 0
    total = 0
    for s in sents:
        total += 1
        if re.search(r'\b(?:was|were|is|are|been|being|be)\b\s+\w+ed\b', s, flags=re.IGNORECASE):
            passive_count += 1
    ratio = passive_count / (total if total>0 else 1)
    if ratio > MAX_PASSIVE_SENT_RATIO:
        return False, f"High passive voice ratio ({ratio:.2f})", ratio, {"passive_count": passive_count, "total_sents": total}
    return True, f"Passive voice OK ({ratio:.2f})", ratio, {"passive_count": passive_count, "total_sents": total}

def _top_keyphrases(text: str, k: int = 6) -> List[str]:
    words = _lower_words(text)
    if not words:
        return []
    stop = set(["the","and","of","in","to","a","is","was","for","with","that","it","as","on","are","by","an","be","this","which","from"])
    filtered = [w for w in words if w not in stop]
    freq = Counter(filtered)
    bigrams = [" ".join(words[i:i+2]) for i in range(len(words)-1)]
    bigram_freq = Counter(bigrams)
    candidates = []
    for w,_ in freq.most_common(4):
        candidates.append(w)
    for b,_ in bigram_freq.most_common(4):
        candidates.append(b)
    return candidates[:k]

def test_summary_truncation(original_cache: _CachedText, rewritten_cache: _CachedText) -> Tuple[bool,str,float,dict]:
    keys = _top_keyphrases(original_cache.text, k=10)
    if not keys:
        return True, "No keyphrases detected", 1.0, {}
    found = [k for k in keys if k.lower() in rewritten_cache.text.lower()]
    frac = len(found) / len(keys)
    if frac < 0.7:
        return False, f"Keyphrase coverage low ({frac:.2f}); found {found}", frac, {"keys": keys, "found": found}
    return True, f"Keyphrase coverage OK ({frac:.2f})", frac, {"keys": keys, "found": found}

def test_semantic_similarity(original: str, rewritten: str) -> Tuple[bool,str,float,dict]:
    if EMBEDDING_FN is None:
        return True, "No embedding function configured; semantic similarity skipped", 1.0, {}
    try:
        orig_vec = EMBEDDING_FN([original])[0]
        rew_vec = EMBEDDING_FN([rewritten])[0]
        sim = _cosine(orig_vec, rew_vec)
        if sim < EMBEDDING_SIMILARITY_MIN:
            return False, f"Semantic similarity low ({sim:.2f})", sim, {"similarity": sim}
        return True, f"Semantic similarity OK ({sim:.2f})", sim, {"similarity": sim}
    except Exception as e:
        return False, f"Embedding error: {e}", 0.0, {"error": str(e)}

# -----------------------------
# ========== RUNNER ===========
# -----------------------------
_TEST_ORDER = [
    ("numbers_preserved", test_numbers_preserved),
    ("citations_preserved", test_citations_preserved),
    ("no_new_urls_emails", test_no_new_urls_emails),
    ("word_count_ratio", test_word_count_ratio),
    ("changed_words_ratio", test_changed_word_ratio),
    ("sentence_coverage", test_sentence_coverage),
    ("summary_truncation", test_summary_truncation),
    ("contractions", lambda o,r: test_contractions(r)),
    ("slang", lambda o,r: test_slang(r)),
    ("added_proper_nouns", test_added_proper_nouns),
    ("passive_voice", lambda o,r: test_passive_voice(r)),
    ("repetition_burstiness", lambda o,r: test_repetition_and_burstiness(r)),
    ("lexical_entropy", lambda o,r: test_lexical_entropy(r)),
    ("semantic_similarity", lambda o,r: test_semantic_similarity(o, r)),
]

def _normalize_test_result(res: Any) -> Dict:
    if isinstance(res, dict):
        return res
    if isinstance(res, (tuple, list)):
        if len(res) == 2:
            ok, msg = res
            metric = 1.0 if ok else 0.0
            info = None
        elif len(res) == 3:
            ok, msg, metric = res
            info = None
        elif len(res) == 4:
            ok, msg, metric, info = res
        else:
            ok = bool(res[0])
            msg = str(res[1]) if len(res)>1 else ""
            metric = float(res[2]) if len(res)>2 else (1.0 if ok else 0.0)
            info = None
        return {"passed": bool(ok), "msg": str(msg), "metric": float(metric) if isinstance(metric,(int,float)) else None, "info": info}
    ok = bool(res)
    return {"passed": ok, "msg": "OK" if ok else "FAILED", "metric": 1.0 if ok else 0.0, "info": None}

def run_chunk_tests(original: str, rewritten: str, include_semantic: bool = True) -> Tuple[int,int,List[Dict]]:
    results = []
    oc = _CachedText(original)
    rc = _CachedText(rewritten)

    for name, fn in _TEST_ORDER:
        if name == "semantic_similarity" and (not include_semantic or EMBEDDING_FN is None):
            continue
        try:
            try:
                if name in ("word_count_ratio","changed_words_ratio","sentence_coverage","summary_truncation","repetition_burstiness","lexical_entropy","added_proper_nouns"):
                    res = fn(oc, rc)
                elif name in ("contractions","slang","passive_voice"):
                    if fn.__name__ == "<lambda>":
                        res = fn(original, rewritten)
                    else:
                        res = fn(rewritten)
                elif name in ("numbers_preserved","citations_preserved","no_new_urls_emails","semantic_similarity"):
                    res = fn(original, rewritten)
                else:
                    res = fn(original, rewritten)
            except TypeError:
                try:
                    res = fn(original, rewritten)
                except TypeError:
                    res = fn(oc, rc)
        except Exception as e:
            results.append({"name": name, "passed": False, "msg": f"Test exception: {e}", "metric": 0.0, "info": {"exc": str(e)}})
            continue
        nr = _normalize_test_result(res)
        nr["name"] = name
        if "msg" not in nr or nr["msg"] is None:
            nr["msg"] = "OK" if nr.get("passed", False) else "FAILED"
        results.append(nr)

    passed = sum(1 for r in results if r.get("passed", False))
    total = len(results)
    return passed, total, results

def numbers_preserved(original: str, rewritten: str) -> bool:
    ok, _, _, _ = test_numbers_preserved(original, rewritten)
    return bool(ok)

# -----------------------------
# ========== STRICT RUNNER =====
# -----------------------------
def _is_critical_failure(results: List[Dict]) -> Tuple[bool, List[str]]:
    """
    Decide if any failing tests are 'critical' and should stop retries early.
    By default: missing numbers, missing citations, new URLs/emails are critical.
    """
    critical_names = {"numbers_preserved", "citations_preserved", "no_new_urls_emails"}
    failed = [r["name"] for r in results if not r.get("passed", False)]
    critical_failed = [n for n in failed if n in critical_names]
    return (len(critical_failed) > 0), critical_failed

def run_strict_tests(
    original: str,
    rewritten_supplier: Optional[Callable[[int, List[Dict]], str]] = None,
    max_attempts: int = STRICT_MAX_ATTEMPTS,
    wait_seconds: float = STRICT_WAIT_SECONDS,
    require_consecutive: int = STRICT_REQUIRE_CONSECUTIVE_PASSES,
    include_semantic: bool = True,
    save_history_path: Optional[str] = STRICT_SAVE_HISTORY_PATH,
    stop_on_critical: bool = True,
) -> Dict[str, Any]:
    """
    Run the test battery repeatedly until the rewrite is accepted or max_attempts is reached.

    Parameters:
      - original: original source text
      - rewritten_supplier: callable(attempt_index:int, prev_results:List[Dict]) -> rewritten_text
          If None, the same rewritten text must be supplied in attempt 0 using a closure capture or lambda.
      - max_attempts: maximum attempts to run
      - wait_seconds: sleep between attempts
      - require_consecutive: require this many consecutive fully-passing attempts to declare 'stable pass'
      - include_semantic: whether to run semantic tests (requires EMBEDDING_FN)
      - save_history_path: if provided, save attempt history as JSON at this path
      - stop_on_critical: if True and a critical test fails, stop early

    Returns a dict with:
      {
        "final_passed": bool,
        "attempts": int,
        "history": [ { "attempt":i, "passed_count":x, "total":y, "results":[...] , "rewritten": "<short preview>" } ... ],
        "last_results": [...],
      }
    """
    history: List[Dict] = []
    consecutive_passes = 0
    last_results: List[Dict] = []
    final_passed = False

    # If supplier is None, require the caller to provide a static rewritten via a closure.
    if rewritten_supplier is None:
        # use a supplier that returns the same string captured from outer scope:
        raise ValueError("rewritten_supplier is required for run_strict_tests (it should return the rewritten text each attempt).")

    for attempt in range(1, max_attempts + 1):
        try:
            rewritten_text = rewritten_supplier(attempt, last_results)
        except Exception as e:
            return {
                "final_passed": False,
                "attempts": attempt-1,
                "history": history,
                "last_results": [{"name":"supplier_error","passed":False,"msg":str(e),"metric":0.0,"info":None}],
            }

        passed_count, total_tests, results = run_chunk_tests(original, rewritten_text, include_semantic=include_semantic)
        pass_rate = passed_count / (total_tests if total_tests else 1)
        last_results = results

        attempt_record = {
            "attempt": attempt,
            "timestamp": time.time(),
            "passed_count": passed_count,
            "total_tests": total_tests,
            "pass_rate": pass_rate,
            "results": results,
            "rewritten_preview": (rewritten_text[:400] + "...") if len(rewritten_text)>400 else rewritten_text
        }
        history.append(attempt_record)

        # critical failure check
        critical, critical_failed = _is_critical_failure(results)
        if critical and stop_on_critical:
            # save history optionally
            if save_history_path:
                try:
                    with open(save_history_path, "w", encoding="utf-8") as fh:
                        json.dump(history, fh, indent=2)
                except Exception:
                    pass
            return {
                "final_passed": False,
                "attempts": attempt,
                "history": history,
                "last_results": results,
                "reason": "critical_failure",
                "critical_failed": critical_failed
            }

        # determine if this attempt is considered passing
        overall_pass = pass_rate >= TEST_PASS_THRESHOLD
        if overall_pass:
            consecutive_passes += 1
        else:
            consecutive_passes = 0

        if consecutive_passes >= require_consecutive:
            final_passed = True
            if save_history_path:
                try:
                    with open(save_history_path, "w", encoding="utf-8") as fh:
                        json.dump(history, fh, indent=2)
                except Exception:
                    pass
            return {
                "final_passed": True,
                "attempts": attempt,
                "history": history,
                "last_results": results,
            }

        # If not passed, wait and continue
        if attempt < max_attempts:
            time.sleep(wait_seconds)
            continue

    # exhausted attempts
    if save_history_path:
        try:
            with open(save_history_path, "w", encoding="utf-8") as fh:
                json.dump(history, fh, indent=2)
        except Exception:
            pass

    return {
        "final_passed": final_passed,
        "attempts": max_attempts,
        "history": history,
        "last_results": last_results,
    }

# Example helper: a simple supplier that retries the same rewritten text (useful for single-run evaluation)
def static_supplier_factory(rewritten_text: str) -> Callable[[int, List[Dict]], str]:
    def supplier(attempt:int, prev_results:List[Dict]) -> str:
        return rewritten_text
    return supplier

# Example helper: a supplier that calls a user-supplied regenerate callable
def regenerating_supplier_factory(regenerate_fn: Callable[[int, List[Dict]], str]) -> Callable[[int, List[Dict]], str]:
    """
    regenerate_fn: function(attempt_index:int, last_results:List[Dict]) -> new_rewritten_text
    This lets the calling pipeline attempt to modify or re-run the humanizer to produce a new rewrite per attempt.
    """
    def supplier(attempt:int, prev_results:List[Dict]) -> str:
        return regenerate_fn(attempt, prev_results)
    return supplier

# -----------------------------
# End of tests.py
# -----------------------------
