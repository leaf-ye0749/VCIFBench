import os
import re
import json
import time
import importlib
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Callable

import httpx
import openai
from openai import APITimeoutError, APIConnectionError
import logging
import threading
from logging.handlers import RotatingFileHandler


def openai_client_kwargs(api_key: str, base_url: str, timeout: float) -> Dict[str, Any]:
    """Build OpenAI client options without overriding the SDK URL with an empty value."""
    kwargs: Dict[str, Any] = {"api_key": api_key, "timeout": timeout}
    if base_url.strip():
        kwargs["base_url"] = base_url.strip()
    return kwargs


def setup_logger(log_path: str, name: str = "evaluate") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ============================================================
# Utility: robust JSON parsing for LLM responses
# ============================================================
def parse_json_safely(text: str) -> Tuple[Optional[Any], Optional[str]]:
    """
    更鲁棒：
    - 先抓 ```json ... ```
    - 再尝试整段 json.loads
    - 再尝试从文本中“截取”最外层 {...} 或 [...]
    - 最后再尝试找第一段像 JSON 的片段（允许前后有噪声）
    """
    if text is None:
        return None, "empty"
    s = text.strip()
    if not s:
        return None, "empty"

    m = re.search(r"```(?:json)?\s*(.*?)\s*```", s, re.IGNORECASE | re.DOTALL)
    if m:
        cand = (m.group(1) or "").strip()
        try:
            return json.loads(cand), None
        except Exception:
            pass

    try:
        return json.loads(s), None
    except Exception:
        pass

    def _extract_balanced(start_ch: str, end_ch: str) -> Optional[str]:
        start = s.find(start_ch)
        if start < 0:
            return None
        depth = 0
        for i in range(start, len(s)):
            ch = s[i]
            if ch == start_ch:
                depth += 1
            elif ch == end_ch:
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
        return None

    for (a, b) in [("{", "}"), ("[", "]")]:
        cand = _extract_balanced(a, b)
        if cand:
            try:
                return json.loads(cand), None
            except Exception:
                pass

    starts = [i for i, ch in enumerate(s) if ch in "{["]
    for i in starts[:400]:
        for j in range(min(len(s), i + 8000) - 1, i, -1):
            if s[j] not in "}]":
                continue
            cand = s[i:j + 1].strip()
            try:
                return json.loads(cand), None
            except Exception:
                continue

    return None, "no_json_found"


def _normalize_cid_key(k: str) -> str:
    return str(k or "").strip().lower()


def _coerce_01(v: Any) -> int:
    if v is None:
        return 0
    if isinstance(v, bool):
        return 1 if v else 0
    if isinstance(v, (int, float)):
        return 1 if int(v) == 1 else 0
    if isinstance(v, str):
        t = v.strip().lower()
        if t in ("1", "yes", "y", "true", "pass", "passed"):
            return 1
        return 0
    return 0


# ============================================================
# LLM call helpers
# ============================================================
def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        texts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                for k in ("text", "value", "content"):
                    v = part.get(k)
                    if isinstance(v, str) and v.strip():
                        texts.append(v.strip())
                        break
            elif isinstance(part, str) and part.strip():
                texts.append(part.strip())
        return "\n".join(texts).strip()

    if isinstance(content, dict):
        for k in ("text", "value", "content"):
            v = content.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return str(content).strip()


def _extract_text_any(resp: Any) -> str:
    if resp is None:
        return ""

    if isinstance(resp, str):
        return resp.strip()

    try:
        if hasattr(resp, "model_dump"):
            d = resp.model_dump()
            return _extract_text_any(d)
    except Exception:
        pass

    if isinstance(resp, dict):
        try:
            choices = resp.get("choices")
            if isinstance(choices, list) and choices:
                msg = choices[0].get("message") or {}
                content = msg.get("content")
                text = _content_to_text(content)
                if text:
                    return text
        except Exception:
            pass

        try:
            cands = resp.get("candidates")
            if isinstance(cands, list) and cands:
                parts = (cands[0].get("content") or {}).get("parts")
                if isinstance(parts, list):
                    texts = []
                    for p in parts:
                        if isinstance(p, dict):
                            t = p.get("text")
                            if isinstance(t, str) and t.strip():
                                texts.append(t.strip())
                    if texts:
                        return "\n".join(texts).strip()
        except Exception:
            pass

        if isinstance(resp.get("text"), str):
            return resp["text"].strip()

        return ""

    try:
        msg = resp.choices[0].message
        text = _content_to_text(getattr(msg, "content", None))
        return text or ""
    except Exception:
        return ""

def prompt_llm_text_judge_one(
    instruction: str,
    constraint_id: str,
    constraint_content: str,
    model_output: str,
) -> str:
    return f"""
You are a strict text-only judge.

Decide whether the CANDIDATE ANSWER satisfies the constraint, using ONLY:
- ORIGINAL INSTRUCTION
- constraint_content
- CANDIDATE ANSWER

OUTPUT RULES (EXTREMELY IMPORTANT):
1) Output MUST be a single valid JSON object ONLY. No markdown, no extra text.
2) You MUST include the key exactly "{constraint_id}".
3) The value MUST be exactly 0 or 1 (integer). NOT true/false.
4) If unsure, output 0.

ORIGINAL INSTRUCTION:
<<<INSTRUCTION_START
{instruction}
INSTRUCTION_END>>>

CONSTRAINT:
- constraint_id: {constraint_id}
- constraint_content: {constraint_content}

CANDIDATE ANSWER (MODEL OUTPUT):
<<<MODEL_OUTPUT_START
{model_output}
MODEL_OUTPUT_END>>>

Now output ONLY the JSON object:
""".strip()

def call_llm_text(
    client: openai.OpenAI,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 8096,
    max_retries: int = 5,
) -> str:
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = (_extract_text_any(resp) or "").strip()
            if not text:
                try:
                    dump = resp.model_dump() if hasattr(resp, "model_dump") else resp
                    dump_s = json.dumps(dump, ensure_ascii=False)[:1200]
                except Exception:
                    dump_s = str(resp)[:1200]
                print(f"[EMPTY_TEXT_DUMP] model={model} dump_head={dump_s}")
                raise ValueError("empty_model_text")
            return text
        except (
            APITimeoutError, APIConnectionError,
            httpx.WriteTimeout, httpx.ReadTimeout,
            httpx.ConnectTimeout, httpx.RemoteProtocolError,
            ValueError, AttributeError, json.JSONDecodeError
        ) as e:
            last_err = e
            wait = min(20, 2 ** attempt)
            time.sleep(wait)

    raise RuntimeError(f"LLM failed after retries: {last_err}")


def call_llm_json(
    client: openai.OpenAI,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 8096,
    max_retries: int = 5,
) -> Dict[str, Any]:
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            raw = (_extract_text_any(resp) or "").strip()
            if not raw:
                raise ValueError("empty_model_text")
            obj, err = parse_json_safely(raw)

            if err or not isinstance(obj, dict):
                raise ValueError(f"Model output is not a JSON object. err={err}, raw_head={raw[:200]!r}")
            return obj
        except (
            APITimeoutError, APIConnectionError,
            httpx.WriteTimeout, httpx.ReadTimeout,
            httpx.ConnectTimeout, httpx.RemoteProtocolError,
            ValueError, AttributeError, json.JSONDecodeError
        ) as e:
            last_err = e
            wait = min(20, 2 ** attempt)
            time.sleep(wait)

    raise RuntimeError(f"LLM failed after retries: {last_err}")


def call_mllm_json_with_frames(
    client: openai.OpenAI,
    model: str,
    frames_b64: List[str],
    prompt_text: str,
    temperature: float = 0.0,
    max_tokens: int = 8096,
    max_retries: int = 5,
) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for b64 in frames_b64:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                temperature=temperature,
                max_tokens=max_tokens
            )
            raw = (_extract_text_any(resp) or "").strip()
            if not raw:
                raise ValueError("empty_model_text")
            obj, err = parse_json_safely(raw)
            if err or not isinstance(obj, dict):
                raise ValueError(f"Model output is not a JSON object. err={err}, raw_head={raw[:200]!r}")
            return obj
        except (
            APITimeoutError, APIConnectionError,
            httpx.WriteTimeout, httpx.ReadTimeout,
            httpx.ConnectTimeout, httpx.RemoteProtocolError,
            ValueError, AttributeError, json.JSONDecodeError
        ) as e:
            last_err = e
            wait = min(30, 2 ** attempt)
            time.sleep(wait)

    raise RuntimeError(f"MLLM JSON call failed after retries: {last_err}")


# ============================================================
# Dynamic function loader
# ============================================================
def load_functions_module(module_path: str = "evaluation.functions"):
    return importlib.import_module(module_path)


def get_callable_by_name(mod, name: str) -> Callable[..., Any]:
    fn = getattr(mod, name, None)
    if fn is None or not callable(fn):
        raise ValueError(f"Function not found or not callable: {name}")
    return fn


# ============================================================
# Parameter parsing for LLM_PARAMS (||| separated)
# ============================================================
_DELIM = "|||"


def _try_parse_atom(x: str) -> Any:
    s = x.strip()
    if not s:
        return ""
    if s in ("null", "Null", "NULL"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    try:
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        if re.fullmatch(r"-?\d+\.\d+", s):
            return float(s)
    except Exception:
        pass
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s)
        except Exception:
            return s
    return s


def parse_llm_params_response(text: str) -> List[str]:
    if text is None:
        return []
    s = text.strip()

    m = re.search(r"```.*?\n(.*?)```", s, re.DOTALL)
    if m:
        s = (m.group(1) or "").strip()

    s = re.sub(r"^\s*(PARAMS|ARGS)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    if not s:
        return []

    parts = [p.strip() for p in s.split(_DELIM)]
    parts = [p for p in parts if p != ""]
    return parts


def build_call_kwargs_from_tokens(function_signature: str, tokens: List[str]) -> Dict[str, Any]:
    m = re.search(r"\((.*)\)\s*->", function_signature)
    if not m:
        return {}

    inside = m.group(1).strip()
    raw_parts: List[str] = []
    buf = ""
    depth = 0
    for ch in inside:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            raw_parts.append(buf.strip())
            buf = ""
        else:
            buf += ch
    if buf.strip():
        raw_parts.append(buf.strip())

    ordered_names: List[str] = []
    for p in raw_parts:
        if not p or p == "*":
            continue
        name = p.split(":")[0].strip()
        name = name.split("=")[0].strip()
        if name == "model_output":
            continue
        if name:
            ordered_names.append(name)

    has_kv = any("=" in t for t in tokens)
    if has_kv:
        kwargs: Dict[str, Any] = {}
        for t in tokens:
            if "=" not in t:
                continue
            k, v = t.split("=", 1)
            k = k.strip()
            v = v.strip()
            if not k:
                continue
            kwargs[k] = _try_parse_atom(v)
        return kwargs

    kwargs = {}
    for idx, val in enumerate(tokens):
        if idx >= len(ordered_names):
            break
        kwargs[ordered_names[idx]] = _try_parse_atom(val)
    return kwargs


# ============================================================
# LLM prompts
# ============================================================
def prompt_extract_llm_params(
    constraint_id: str,
    constraint_content: str,
    fn_block: Dict[str, Any],
    model_output: str,
) -> str:
    function_id = fn_block.get("function_id", "")
    function_signature = fn_block.get("function_signature", "")
    param_docs = fn_block.get("param_docs", {})
    usage = fn_block.get("usage", "")

    return f"""
You are an evaluation assistant.

We will validate ONE constraint using a LOCAL Python function.
You must decide which parameters to pass into the function based on:
- constraint_content (natural language constraint)
- function_signature (what arguments exist)
- param_docs (meaning of each parameter)
- the model_output (the candidate answer)

CONSTRAINT:
- constraint_id: {constraint_id}
- constraint_content: {constraint_content}

LOCAL FUNCTION:
- function_id: {function_id}
- function_signature: {function_signature}
- usage: {usage}
- param_docs: {json.dumps(param_docs, ensure_ascii=False)}

MODEL OUTPUT (for reference only; do NOT repeat it back unless needed as a parameter value):
<<<MODEL_OUTPUT_START
{model_output}
MODEL_OUTPUT_END>>>

Your task:
1) Determine which parameters (excluding model_output) are needed to evaluate this constraint.
2) Produce parameter values ONLY, separated by the exact delimiter: |||
3) The first argument is ALWAYS model_output and is implicit; you MUST NOT output it.
4) Prefer key=value format for safety, especially for optional parameters.
5) For List values, output JSON arrays; for numbers output plain numbers.
6) Output must be a SINGLE LINE with no extra text.

Now output the parameters line:
""".strip()


def prompt_yes_no_subconstraint(
    constraint_id: str,
    constraint_content: str,
    sub_q: str,
    model_output: str,
    instruction: Optional[str] = None,
) -> str:
    inst_block = ""
    if instruction and constraint_id == "selection_accuracy":
        inst_block = f"""
Based on the instruction, determine which branch the answer claims to follow, and verify it matches the required branch-specific format/content constraints. Did it select the correct branch and comply with that branch?
FULL ORIGINAL INSTRUCTION (the judge MUST use this to verify whether the correct branch was selected):
<<<INSTRUCTION_START
{instruction}
INSTRUCTION_END>>>
""".rstrip()

    return f"""
You are a strict judge.

Decide whether the MODEL OUTPUT satisfies the SUB-CONSTRAINT question.

CONSTRAINT:
- constraint_id: {constraint_id}
- constraint_content: {constraint_content}

SUB-CONSTRAINT QUESTION:
{sub_q}

{inst_block}

MODEL OUTPUT:
<<<MODEL_OUTPUT_START
{model_output}
MODEL_OUTPUT_END>>>

Answer with exactly one token: YES or NO.
If unsure, answer NO.
""".strip()


def prompt_lexical_diversity_hybrid(
    constraint_id: str,
    constraint_content: str,
    fn_block: Dict[str, Any],
    model_output: str,
) -> str:
    function_id = fn_block.get("function_id", "")
    function_signature = fn_block.get("function_signature", "")
    param_docs = fn_block.get("param_docs", {})
    usage = fn_block.get("usage", "")

    return f"""
You are a strict evaluation assistant for the constraint: lexical_diversity.

IMPORTANT: Understand what the LOCAL FUNCTION actually does.
- The function DOES NOT measure general lexical diversity or synonym variety.
- The function ONLY checks repetition limits for SPECIFIED exact words/phrases:
  For each item in `words`, it counts exact occurrences in the MODEL OUTPUT and requires:
  count(word_or_phrase) <= max_repeats

CONSTRAINT:
- constraint_id: {constraint_id}
- constraint_content: {constraint_content}

LOCAL FUNCTION (optional helper for exact repeat limits ONLY):
- function_id: {function_id}
- function_signature: {function_signature}
- usage: {usage}
- param_docs: {json.dumps(param_docs, ensure_ascii=False)}

MODEL OUTPUT:
<<<MODEL_OUTPUT_START
{model_output}
MODEL_OUTPUT_END>>>

Your task:
1) First, decide whether the MODEL OUTPUT satisfies the lexical_diversity constraint (judge=YES/NO).
2) Then decide whether you need the function to justify/enforce the constraint (use_function=YES/NO):
   - use_function=NO when this is a general diversity/synonym requirement (no exact repeat-limited tokens).
   - use_function=YES ONLY when you can provide a clear and correct `words` list and `max_repeats`.

Output format (SINGLE LINE, no extra text):
use_function=YES/NO|||judge=YES/NO|||<optional params...>

Rules:
- The delimiter MUST be exactly: |||
- The first argument model_output is implicit; NEVER output it.
- If use_function=NO, output exactly:
  use_function=NO|||judge=YES/NO
- If use_function=YES, you MUST include at least:
  words=[...]
""".strip()


def parse_yes_no(text: str) -> Optional[bool]:
    if text is None:
        return None
    s = text.strip().upper()
    if not s:
        return None
    m = re.search(r"\b(YES|NO)\b", s[:50])
    if not m:
        return None
    return m.group(1) == "YES"


def parse_lexdiv_hybrid_line(text: str) -> Tuple[Optional[bool], Optional[bool], List[str]]:
    tokens = parse_llm_params_response(text)
    if len(tokens) < 2:
        return None, None, []

    def _get_yesno_from_kv(tok: str, key: str) -> Optional[bool]:
        m = re.match(rf"^{re.escape(key)}\s*=\s*(YES|NO)\s*$", tok.strip(), flags=re.IGNORECASE)
        if not m:
            return None
        return m.group(1).upper() == "YES"

    use_fn = _get_yesno_from_kv(tokens[0], "use_function")
    judge = _get_yesno_from_kv(tokens[1], "judge")

    if use_fn is None or judge is None:
        return None, None, []

    params = tokens[2:] if len(tokens) > 2 else []
    return use_fn, judge, params


# ============================================================
# 新增：opening / closing 适配性判断 prompt（文字保持你原先那套）
# ============================================================
FUNCTION_GUIDE = {
    "fixed_opening": """
Function: check_fixed_opening(model_output: str, opening: Optional[str] = None,
                              normalize_punct: bool = True,
                              allow_wrapped_in_quotes: bool = False) -> bool

Purpose:
- Check whether output begins with a required opening phrase.
- Best for constraints like:
  - Begin with the exact phrase "..."
  - Start your answer with "..."
  - Open with "..."

Parameter extraction:
- opening: the exact required opening phrase
- normalize_punct: usually true
- allow_wrapped_in_quotes:
  - true only if constraint explicitly allows outer quotes or quoted wrapping
  - otherwise false

Use suitable=true only when the constraint is fundamentally about a fixed starting phrase.
""".strip(),

    "fixed_closing": """
Function: check_fixed_closing(model_output: str, closing: Optional[str] = None) -> bool

Purpose:
- Check whether output ends with a required closing phrase.
- Best for constraints like:
  - End with the exact phrase "..."
  - Conclude with "..."
  - Finish with "..."

Parameter extraction:
- closing: the exact required closing phrase

Use suitable=true only when the constraint is fundamentally about a fixed ending phrase.
""".strip(),
}


def prompt_rule_suitability_and_params(
    constraint_id: str,
    constraint_content: str,
    model_output: str,
) -> str:
    guide = FUNCTION_GUIDE[constraint_id]

    return f"""
You are a strict parameter extraction assistant.

Your task:
1) Decide whether the given constraint is suitable for the provided rule function.
2) If suitable, extract the function parameters from the constraint.
3) Do NOT judge the final pass/fail yourself. Only decide suitability and extract parameters.

Constraint:
- constraint_id: {constraint_id}
- constraint_content: {constraint_content}

Model output (for context only; you are not deciding pass/fail here):
<<<MODEL_OUTPUT_START
{model_output}
MODEL_OUTPUT_END>>>

Rule function guide:
{guide}

Return STRICT JSON ONLY, with this schema:

For fixed_opening:
{{
  "suitable": true or false,
  "reason": "brief reason",
  "params": {{
    "opening": string or null,
    "normalize_punct": true or false,
    "allow_wrapped_in_quotes": true or false
  }}
}}

For fixed_closing:
{{
  "suitable": true or false,
  "reason": "brief reason",
  "params": {{
    "closing": string or null
  }}
}}

Rules:
- If the constraint cannot be faithfully represented by the function, set suitable to false.
- When suitable is false, still return a valid JSON object and keep params fields null / reasonable defaults.
- No markdown. No explanation outside JSON.
""".strip()


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    s = str(text or "").strip()
    if not s:
        return None

    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        chunk = s[start:end + 1]
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None

    return None


# ============================================================
# 直接 YES/NO prompt（保持你 unified 里的文字）
# ============================================================
def prompt_direct_yes_no_constraint(
    constraint_id: str,
    constraint_content: str,
    model_output: str,
    instruction: str = "",
) -> str:
    return f"""
You are a strict evaluator.

Decide whether the MODEL OUTPUT satisfies the constraint.

ORIGINAL INSTRUCTION:
<<<INSTRUCTION_START
{instruction}
INSTRUCTION_END>>>

Constraint:
- constraint_id: {constraint_id}
- constraint_content: {constraint_content}

MODEL OUTPUT:
<<<MODEL_OUTPUT_START
{model_output}
MODEL_OUTPUT_END>>>

Answer with exactly one token: YES or NO.
If unsure, answer NO.
""".strip()

# ============================================================
# MLLM judge config
# ============================================================
MLLM_JUDGE_CIDS = {
    "chronological",
    "causal",
    "spatial_grouping",
    "hierarchical",
    "counterfactual",
}

SUBQ_LLM_JUDGE_CIDS = {
    "focus",
    "summary",
    "summarize",
    "tracking",
    "content_inclusion",
    "selection_accuracy",
}


def prompt_mllm_batch_judge(
    instruction: str,
    model_output: str,
    constraints_pack: List[Dict[str, str]],
) -> str:
    cids = [x.get("constraint_id", "") for x in constraints_pack]
    return f"""
You are a strict multimodal judge. You can see the video frames attached after this text.

TASK:
For EACH constraint_id in the list, decide whether the CANDIDATE ANSWER satisfies the constraint, given:
- VIDEO FRAMES (visual evidence)
- ORIGINAL INSTRUCTION
- constraint_content

OUTPUT RULES (EXTREMELY IMPORTANT):
1) Output MUST be a single valid JSON object ONLY. No markdown, no extra text.
2) You MUST include EVERY constraint_id key listed below.
3) Each value MUST be exactly 0 or 1 (integer). NOT true/false.
4) If unsure, output 0 for that constraint_id.
5) Keys must match the given constraint_id strings exactly.

CONSTRAINT_ID LIST (MUST respond to ALL of them):
{json.dumps(cids, ensure_ascii=False)}

ORIGINAL INSTRUCTION:
<<<INSTRUCTION_START
{instruction}
INSTRUCTION_END>>>

CANDIDATE ANSWER (MODEL OUTPUT):
<<<MODEL_OUTPUT_START
{model_output}
MODEL_OUTPUT_END>>>

CONSTRAINTS (id + content):
{json.dumps(constraints_pack, ensure_ascii=False, indent=2)}

Now output ONLY the JSON object:
""".strip()


def extract_cid01_from_json_obj(obj: Any, expected_cids: List[str]) -> Dict[str, int]:
    out: Dict[str, int] = {cid: 0 for cid in expected_cids}
    if not isinstance(obj, dict):
        return out

    exp_map = {_normalize_cid_key(cid): cid for cid in expected_cids}

    for k, v in obj.items():
        lk = _normalize_cid_key(k)
        if lk in exp_map:
            out[exp_map[lk]] = _coerce_01(v)

    return out


# ============================================================
# Output writer: JSONL append
# ============================================================
class JsonlWriter:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, obj: Dict[str, Any]) -> None:
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ============================================================
# Evaluation session
# ============================================================
@dataclass
class EvalConfig:
    base_url: str = os.environ.get("OPENAI_BASE_URL", "")
    api_key: str = ""
    llm_model: str = "gpt-5"
    functions_module: str = "evaluation.functions"
    max_retries: int = 6
    temperature: float = 0.0


class EvaluationSession:
    """
    统一后的逻辑：
    1) RULE -> 直接函数评测
    2) LLM_PARAMS
       - lexical_diversity -> 单独 hybrid 逻辑
       - fixed_opening / fixed_closing -> 先判断 suitable，再抽参数再跑函数
       - 其他 -> 原参数抽取逻辑
    3) LLM_ONLY_JUDGE_CONSTRAINTS
       - {"focus","summary","summarize","tracking","content_inclusion","selection_accuracy"} -> subq
       - MLLM_JUDGE_CIDS -> 打包传视频
       - 其他 -> direct yes/no，仅传 constraint_content + model_output
    """
    def __init__(self, model_name: str, out_dir: Path, cfg: EvalConfig, *, infer_model: str, judge_model: str):
        self.model_name = model_name
        self.cfg = cfg

        self.infer_model = infer_model
        self.judge_model = judge_model

        def _safe(x: str) -> str:
            x = str(x or "")
            x = re.sub(r"[^A-Za-z0-9._\-]+", "_", x).strip("_")
            return x or "unknown"

        self.safe_infer = _safe(self.infer_model)
        self.safe_judge = _safe(self.judge_model)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_path = out_dir / f"infer={self.safe_infer}__judge={self.safe_judge}__{ts}.jsonl"
        self.writer = JsonlWriter(self.output_path)

        self.client = openai.OpenAI(**openai_client_kwargs(cfg.api_key, cfg.base_url, 300))

        self.logger = setup_logger(str(out_dir / "evaluate.log"), name="evaluate")
        self.logger.info(f"[INIT] output_path={self.output_path}")
        self.logger.info(f"[INIT] infer_model={self.infer_model} judge_model={self.judge_model}")
        self.logger.info(f"[INIT] judge_temperature={self.cfg.temperature}")
        self.logger.info(f"[INIT] evaluate.py location: {__file__}")

        self.fn_mod = load_functions_module(cfg.functions_module)

    def evaluate_one(
        self,
        record: Dict[str, Any],
        model_output: str,
        *,
        video_path: Optional[Path] = None,
        frames_b64: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        video_id = record.get("video_id", "")
        instruction = record.get("normalized_instruction", record.get("instruction", ""))
        constraints = record.get("constraints", [])
        if not isinstance(constraints, list):
            constraints = []

        constraints_pass: Dict[str, bool] = {}
        eval_errors: List[Dict[str, str]] = []
        all_pass = True

        # 先收集需要视频打包 judge 的约束
        mllm_pack_constraints: List[Dict[str, str]] = []
        for c in constraints:
            if not isinstance(c, dict):
                continue
            if c.get("bucket") != "LLM_ONLY_JUDGE_CONSTRAINTS":
                continue
            cid = c.get("constraint_id", "")
            if _normalize_cid_key(cid) in {x.lower() for x in MLLM_JUDGE_CIDS}:
                mllm_pack_constraints.append({
                    "constraint_id": cid,
                    "constraint_content": c.get("constraint_content", ""),
                })

        mllm_pack_results: Dict[str, int] = {}
        if mllm_pack_constraints:
            if not frames_b64:
                self.logger.warning(f"[MLLM_PACK_SKIP_NO_FRAMES] video_id={video_id} need={len(mllm_pack_constraints)}")
            else:
                prompt = prompt_mllm_batch_judge(
                    instruction=instruction,
                    model_output=model_output,
                    constraints_pack=mllm_pack_constraints,
                )
                try:
                    obj = call_mllm_json_with_frames(
                        client=self.client,
                        model=self.cfg.llm_model,
                        frames_b64=frames_b64,
                        prompt_text=prompt,
                        temperature=self.cfg.temperature,
                        max_tokens=8096,
                        max_retries=self.cfg.max_retries,
                    )
                    expected = [x["constraint_id"] for x in mllm_pack_constraints]
                    mllm_pack_results = extract_cid01_from_json_obj(obj, expected)
                    self.logger.info(f"[MLLM_PACK_OK] video_id={video_id} judged={len(mllm_pack_results)}")
                except Exception as e:
                    self.logger.exception(f"[MLLM_PACK_ERR] video_id={video_id} err={type(e).__name__}: {e}")

        for idx, c in enumerate(constraints):
            if not isinstance(c, dict):
                self.logger.warning(f"[SKIP] video_id={video_id} constraint_idx={idx} invalid_constraint_type")
                continue

            cid = c.get("constraint_id", "UNKNOWN")
            bucket = c.get("bucket", "")

            try:
                if bucket == "RULE":
                    ok = self._eval_rule(c, model_output)
                elif bucket == "LLM_PARAMS":
                    ok = self._eval_llm_params(c, model_output)
                elif bucket == "LLM_ONLY_JUDGE_CONSTRAINTS":
                    cid_norm = _normalize_cid_key(cid)

                    if cid_norm in {_normalize_cid_key(x) for x in SUBQ_LLM_JUDGE_CIDS}:
                        ok = self._eval_llm_only_subq(c, model_output, instruction)
                    elif cid_norm in {x.lower() for x in MLLM_JUDGE_CIDS}:
                        ok = bool(mllm_pack_results.get(cid, 0) == 1)
                    else:
                        ok = self._eval_llm_only_direct(c, model_output, instruction)
                else:
                    ok = False
                    self.logger.warning(f"[UNKNOWN_BUCKET] video_id={video_id} cid={cid} bucket={bucket!r}")
            except Exception as e:
                ok = False
                eval_errors.append({
                    "constraint_id": str(cid),
                    "bucket": str(bucket),
                    "error_type": type(e).__name__,
                    "error": str(e),
                })
                self.logger.exception(f"[EVAL_ERROR] video_id={video_id} cid={cid} bucket={bucket} err={type(e).__name__}: {e}")

            constraints_pass[f"{cid}"] = bool(ok)
            if not ok:
                all_pass = False

        out = {
            "video_id": video_id,
            "infer_model": self.infer_model,
            "judge_model": self.judge_model,
            "instruction": instruction,
            "model_output": model_output,
            "video_path": str(video_path) if video_path else None,
            "instruction_pass": bool(all_pass),
            "constraints_pass": constraints_pass,
        }
        if eval_errors:
            out["eval_errors"] = eval_errors

        self.writer.append(out)
        self.logger.info(f"[DONE_ONE] video_id={video_id} pass={all_pass} constraints={len(constraints_pass)}")
        return out

    # ----------------------------
    # RULE
    # ----------------------------
    def _eval_rule(self, c: Dict[str, Any], model_output: str) -> bool:
        fn_block = c.get("function") or {}
        function_id = fn_block.get("function_id")
        if not function_id:
            return False
        fn = get_callable_by_name(self.fn_mod, function_id)
        return bool(fn(model_output))

    # ----------------------------
    # LLM_PARAMS
    # ----------------------------
    def _eval_llm_params(self, c: Dict[str, Any], model_output: str) -> bool:
        fn_block = c.get("function") or {}
        function_id = fn_block.get("function_id")
        function_signature = fn_block.get("function_signature")

        if not function_id or not function_signature:
            return False

        fn = get_callable_by_name(self.fn_mod, function_id)

        constraint_id = c.get("constraint_id", "")
        constraint_content = c.get("constraint_content", "")
        cid_norm = _normalize_cid_key(constraint_id)

        # lexical_diversity 保持单独逻辑
        if cid_norm == "lexical_diversity":
            prompt = prompt_lexical_diversity_hybrid(
                constraint_id=constraint_id,
                constraint_content=constraint_content,
                fn_block=fn_block,
                model_output=model_output,
            )

            raw = call_llm_text(
                client=self.client,
                model=self.cfg.llm_model,
                prompt=prompt,
                temperature=self.cfg.temperature,
                max_tokens=8096,
                max_retries=self.cfg.max_retries,
            )

            use_fn, judge_yes, param_tokens = parse_lexdiv_hybrid_line(raw)
            if use_fn is None or judge_yes is None:
                return False
            if judge_yes is not True:
                return False
            if use_fn is False:
                return True

            kwargs = build_call_kwargs_from_tokens(function_signature, param_tokens)
            try:
                return bool(fn(model_output, **kwargs))
            except Exception:
                return False

        # fixed_opening / fixed_closing：先做 suitable + params
        if cid_norm in {"fixed_opening", "fixed_closing"}:
            prompt = prompt_rule_suitability_and_params(
                constraint_id=constraint_id,
                constraint_content=constraint_content,
                model_output=model_output,
            )

            raw = call_llm_text(
                client=self.client,
                model=self.cfg.llm_model,
                prompt=prompt,
                temperature=self.cfg.temperature,
                max_tokens=8096,
                max_retries=self.cfg.max_retries,
            )

            info = extract_json_object(raw)
            if not isinstance(info, dict):
                self.logger.warning(f"[RULE_PARAM_PARSE_FAIL] cid={constraint_id} raw_head={raw[:200]!r}")
                return False

            suitable = bool(info.get("suitable", False))
            params = info.get("params") if isinstance(info.get("params"), dict) else {}

            if not suitable:
                self.logger.info(f"[RULE_NOT_SUITABLE] cid={constraint_id}")
                return False

            try:
                return bool(fn(model_output, **params))
            except Exception as e:
                self.logger.warning(f"[RULE_RUN_ERR] cid={constraint_id} err={type(e).__name__}: {e}")
                return False

        # 其他 LLM_PARAMS：原逻辑
        prompt = prompt_extract_llm_params(
            constraint_id=constraint_id,
            constraint_content=constraint_content,
            fn_block=fn_block,
            model_output=model_output,
        )

        raw = call_llm_text(
            client=self.client,
            model=self.cfg.llm_model,
            prompt=prompt,
            temperature=self.cfg.temperature,
            max_tokens=8096,
            max_retries=self.cfg.max_retries,
        )

        tokens = parse_llm_params_response(raw)
        kwargs = build_call_kwargs_from_tokens(function_signature, tokens)

        try:
            return bool(fn(model_output, **kwargs))
        except Exception:
            return False

    # ----------------------------
    # LLM_ONLY -> subq
    # ----------------------------
    def _eval_llm_only_subq(self, c: Dict[str, Any], model_output: str, instruction: str = "") -> bool:
        sub_constraints = c.get("sub_constraints", [])
        if not isinstance(sub_constraints, list) or not sub_constraints:
            return False

        constraint_id = c.get("constraint_id", "")
        constraint_content = c.get("constraint_content", "")

        for sc_i, sc in enumerate(sub_constraints):
            if not isinstance(sc, dict):
                return False
            q = sc.get("q", "")
            if not q:
                return False

            prompt = prompt_yes_no_subconstraint(
                constraint_id=constraint_id,
                constraint_content=constraint_content,
                sub_q=q,
                model_output=model_output,
                instruction=instruction,
            )

            raw = call_llm_text(
                client=self.client,
                model=self.cfg.llm_model,
                prompt=prompt,
                temperature=self.cfg.temperature,
                max_tokens=8096,
                max_retries=self.cfg.max_retries,
            )

            yn = parse_yes_no(raw)

            raw_head = (raw or "").replace("\n", "\\n")[:120]
            self.logger.info(
                f"[JUDGE_YN] cid={constraint_id} sub={sc_i} "
                f"parsed={'YES' if yn is True else 'NO' if yn is False else 'NONE'} "
                f"raw_head={raw_head!r}"
            )

            if yn is not True:
                return False

        return True

    # ----------------------------
    # LLM_ONLY -> direct constraint_content judge
    # ----------------------------
    
    def _eval_llm_only_direct(self, c: Dict[str, Any], model_output: str, instruction: str = "") -> bool:
        constraint_id = c.get("constraint_id", "")
        constraint_content = c.get("constraint_content", "")

        prompt = prompt_llm_text_judge_one(
            instruction=instruction,
            constraint_id=constraint_id,
            constraint_content=constraint_content,
            model_output=model_output,
        )

        raw_obj = call_llm_json(
            client=self.client,
            model=self.cfg.llm_model,
            prompt=prompt,
            temperature=self.cfg.temperature,
            max_tokens=8096,
            max_retries=self.cfg.max_retries,
        )

        res = extract_cid01_from_json_obj(raw_obj, [constraint_id])
        return bool(res.get(constraint_id, 0) == 1)
