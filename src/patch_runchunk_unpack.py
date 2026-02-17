# patch_runchunk_unpack.py
import re
from pathlib import Path
import sys

MAIN = Path("main.py")
if not MAIN.exists():
    print("main.py not found in current directory.")
    sys.exit(1)

orig = MAIN.read_text(encoding="utf-8")

# regex to find unpack patterns like:
# passed, total, details = run_chunk_tests(chunk, post)
# allow arbitrary whitespace and possible variable names on LHS but require 'run_chunk_tests' call on RHS
pattern = re.compile(
    r"""(?P<lhs>\bpassed\s*,\s*total\s*,\s*details\s*=\s*)  # left side (common)
    (?P<call>run_chunk_tests\s*\([^\)]*\))                    # call with any args
    """,
    re.IGNORECASE | re.VERBOSE,
)

matches = list(pattern.finditer(orig))
if not matches:
    # Try alternative: any unpack of 3 variables assigned to run_chunk_tests
    alt_pattern = re.compile(
        r"""(?P<lhs>\b\w+\s*,\s*\w+\s*,\s*\w+\s*=\s*)(?P<call>run_chunk_tests\s*\([^\)]*\))""",
        re.IGNORECASE | re.VERBOSE,
    )
    matches = list(alt_pattern.finditer(orig))

if not matches:
    print("No unpacking of run_chunk_tests(...) found. Searching for direct 'run_chunk_tests(' occurrences...")
    if "run_chunk_tests(" in orig:
        # show snippet to user
        idx = orig.index("run_chunk_tests(")
        start = max(0, orig.rfind("\n", 0, idx) + 1)
        end = orig.find("\n", idx)
        if end == -1:
            end = len(orig)
        print("Found usage snippet:\n")
        print(orig[start:end])
    else:
        print("No run_chunk_tests call found at all. Exiting.")
    sys.exit(0)

print(f"Found {len(matches)} location(s) to patch.")

# Robust handler to insert (kept concise but complete)
robust_block = r'''
# ---------- Robust run_chunk_tests handler (auto-inserted) ----------
try:
    raw_res = run_chunk_tests(chunk, post)
except Exception as e:
    log(f"Error running tests for {input_path.name} chunk {i} attempt {attempt}: {e}")
    raw_res = None

passed = 0
total = 0
details = []

def _normalize_details_list(raw_details):
    out = []
    if raw_details is None:
        return out
    if isinstance(raw_details, list):
        if not raw_details:
            return []
        first = raw_details[0]
        if isinstance(first, dict):
            for d in raw_details:
                name = d.get("name") or d.get("test") or "unknown"
                passed_flag = bool(d.get("passed", d.get("ok", False)))
                msg = d.get("msg") or d.get("message") or ""
                metric = d.get("metric") if "metric" in d else None
                info = d.get("info") if "info" in d else None
                out.append({"name": str(name), "passed": bool(passed_flag), "msg": str(msg), "metric": float(metric) if isinstance(metric,(int,float)) else None, "info": info})
            return out
        if isinstance(first, (tuple, list)):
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
                        name = str(t); ok = False; msg = ""; metric = None
                except Exception:
                    name = str(t); ok = False; msg = ""; metric = None
                out.append({"name": str(name), "passed": bool(ok), "msg": str(msg), "metric": float(metric) if isinstance(metric,(int,float)) else None, "info": None})
            return out
        for x in raw_details:
            out.append({"name": str(x), "passed": False, "msg": "", "metric": None, "info": None})
        return out
    if isinstance(raw_details, tuple):
        try:
            return _normalize_details_list(list(raw_details[2]) if len(raw_details) >= 3 else list(raw_details))
        except Exception:
            return [{"name":"run_chunk_tests_tuple","passed":False,"msg":repr(raw_details),"metric":None,"info":None}]
    if isinstance(raw_details, dict):
        name = raw_details.get("name","test")
        ok = raw_details.get("passed", raw_details.get("ok", False))
        msg = raw_details.get("msg", raw_details.get("message",""))
        metric = raw_details.get("metric", None)
        info = raw_details.get("info", None)
        return [{"name": str(name), "passed": bool(ok), "msg": str(msg), "metric": float(metric) if isinstance(metric,(int,float)) else None, "info": info}]
    return [{"name":"run_chunk_tests_unknown_return","passed":False,"msg":repr(raw_details),"metric":None,"info":None}]

# Interpret raw_res shapes
if raw_res is None:
    passed = 0; total = 0; details = []
else:
    if isinstance(raw_res, (tuple, list)) and len(raw_res) == 3 and isinstance(raw_res[1], int):
        try:
            passed, total, raw_details = raw_res
            details = _normalize_details_list(raw_details)
        except Exception:
            raw_details = raw_res
            details = _normalize_details_list(raw_details)
            total = len(details)
            passed = sum(1 for d in details if d.get("passed"))
    elif isinstance(raw_res, (tuple, list)) and len(raw_res) == 2:
        a, b = raw_res
        if isinstance(b, list):
            details = _normalize_details_list(b)
            total = len(details)
            passed = sum(1 for d in details if d.get("passed"))
        else:
            try:
                passed = int(a); total = int(b); details = []
            except Exception:
                details = _normalize_details_list(raw_res)
                total = len(details)
                passed = sum(1 for d in details if d.get("passed"))
    elif isinstance(raw_res, list):
        details = _normalize_details_list(raw_res)
        total = len(details)
        passed = sum(1 for d in details if d.get("passed"))
    elif isinstance(raw_res, dict):
        if all(k in raw_res for k in ("passed","total","details")):
            passed = int(raw_res.get("passed",0))
            total = int(raw_res.get("total",0))
            details = _normalize_details_list(raw_res.get("details",[]))
        else:
            details = _normalize_details_list(raw_res)
            total = len(details)
            passed = sum(1 for d in details if d.get("passed"))
    else:
        log(f"run_chunk_tests returned unexpected type: {type(raw_res)}; repr: {repr(raw_res)[:400]}")
        details = _normalize_details_list(raw_res)
        total = len(details)
        passed = sum(1 for d in details if d.get("passed"))

try:
    passed = int(passed)
except Exception:
    passed = sum(1 for d in details if d.get("passed"))
try:
    total = int(total)
except Exception:
    total = len(details)

pass_rate = (passed / total) if total else 0.0
log(f"Chunk {i} attempt {attempt} pass rate {pass_rate:.2f} ({passed}/{total})")

failed_tests = []
for d in details:
    try:
        name = d.get("name") if isinstance(d, dict) else (d[0] if len(d)>0 else str(d))
        ok = d.get("passed") if isinstance(d, dict) else (d[1] if len(d)>1 else False)
    except Exception:
        name = str(d); ok = False
    if not ok:
        failed_tests.append(name)
        log(f"  - Test failed: {name} -- {d.get('msg') if isinstance(d, dict) else ''}")
# ---------- end auto-inserted handler ----------
'''.lstrip()

# Apply replacements from last to first to keep indices valid
new = orig
for m in reversed(matches):
    start, end = m.span()
    # replace the whole matched text with robust handler
    new = new[:start] + robust_block + new[end:]

# backup
bak = MAIN.with_suffix(".py.bak")
bak.write_text(orig, encoding="utf-8")
MAIN.write_text(new, encoding="utf-8")
print(f"Patched {len(matches)} occurrence(s). Backup saved to {bak}.")
print("Done. Please run your pipeline again and check humanizer_log.txt for updated logs.")
