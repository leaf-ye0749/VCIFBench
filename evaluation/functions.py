import json
import re
from typing import Any, Optional


from typing import Iterable


def _parse_json_from_codeblock(text: str) -> Optional[Any]:
    codeblock_pat = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
    for m in codeblock_pat.finditer(text):
        candidate = (m.group(1) or "").strip()
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return None

def _strip_codeblocks(text: str) -> str:
    return re.sub(r"```(?:json)?\s*.*?\s*```", "", text, flags=re.IGNORECASE | re.DOTALL)


_LIGHT_OK_RE = re.compile(
    r"""^[\s\.,:;!?\-–—'"“”‘’()\[\]{}<>|/\\]*       # 纯标点/空白也行
        (?:                                        # 或者短提示语（多语言）
          (?:答案|结果|输出|如下|见下|如下所示|为|是)|
          (?:answer|output|result|here|below|following|json|csv)
        )?
        [\s\.,:;!?\-–—'"“”‘’()\[\]{}<>|/\\]*$""",
    re.IGNORECASE | re.VERBOSE
)

def _only_light_wrapper(rest: str, *, max_chars: int = 80) -> bool:
    """
    允许代码块外有“很短的提示语 + 标点”。
    - max_chars 控制最多允许多少字符（建议 50~120）
    - 同时用正则限制内容形态，避免长篇解释混进来。
    """
    if rest is None:
        return True
    r = rest.strip()
    if not r:
        return True
    if len(r) > max_chars:
        return False

    return _LIGHT_OK_RE.match(r) is not None


def check_json(
    model_output: str,
    *,
    allow_codeblock: bool = True,
    allow_extra_text_outside_codeblock: bool = False,
    allow_light_wrapper_outside_codeblock: bool = True,  
    light_wrapper_max_chars: int = 80,                   
    require_object: bool = False,
    require_array: bool = False,
    single_key: Optional[str] = None,
    expected_keys: Optional[Iterable[str]] = None,
) -> bool:
    if model_output is None:
        return False
    s = model_output.strip()
    if not s:
        return False

    obj = None


    if allow_codeblock:
        obj = _parse_json_from_codeblock(model_output)
        if obj is not None:
            if not allow_extra_text_outside_codeblock:
                rest = _strip_codeblocks(model_output)
                if rest.strip():
                    if not (allow_light_wrapper_outside_codeblock and
                            _only_light_wrapper(rest, max_chars=light_wrapper_max_chars)):
                        return False


    if obj is None:
        try:
            obj = json.loads(s)
        except Exception:
            return False


    if require_object and not isinstance(obj, dict):
        return False
    if require_array and not isinstance(obj, list):
        return False
    if not require_object and not require_array and not isinstance(obj, (dict, list)):


        return False


    if single_key is not None:
        if not isinstance(obj, dict):
            return False

        if set(obj.keys()) != {single_key}:
            return False

    if expected_keys is not None:
        if not isinstance(obj, dict):
            return False
        if set(obj.keys()) != set(expected_keys):
            return False

    return True


def _legacy_check_plain_text(model_output: str) -> bool:
    """
    统一返回：True / False

    True 条件（尽量贴合你给的 12 条 plain_text 语义）：
    - 是“纯文本”：不包含常见结构化/格式化标记（markdown/html/latex 等）
    - 不允许 bullet points / numbering（因为样本里明确写了“no bullet points or numbering”）
    - 不允许 markdown 符号/块（```、#、>、表格、列表等）
    - 同时：如果输出整体看起来就是 JSON（{...} 或 [...]），通常不应算 plain text → False

    注意：
    - “单句/短句”“不能计算”等属于其他约束，不在 plain_text 检查里做。
    """
    if model_output is None:
        return False
    s = model_output.strip()
    if not s:
        return False


    t = s
    if (t.startswith("{") and t.endswith("}")) or (t.startswith("[") and t.endswith("]")):

        return False


    if "```" in s or "~~~" in s:
        return False
    if re.search(r"`[^`]+`", s):
        return False


    if re.search(r"(?m)^\s{0,3}#{1,6}\s+\S+", s):
        return False
    if re.search(r"(?m)^\s{0,3}>\s+\S+", s):
        return False


    if "|" in s and re.search(r"(?m)^\s*\|?.*\|.*\n\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$", s):
        return False


    if re.search(r"<[A-Za-z][^>]*>", s):
        return False


    if ("\\[" in s or "\\]" in s or "\\(" in s or "\\)" in s or "$$" in s or
        re.search(r"(?m)^\\begin\{.*\}", s)):
        return False


    emphasis = re.findall(r"\*{1,2}[^\s\*]+\*{1,2}", s)
    if len(emphasis) > 1:
        return False


    return True


import re

def check_markdown(model_output: str) -> bool:
    """
    constraint_id = markdown
    统一返回：True / False（只返回布尔值）

    判定目标（贴合你给的样本分布）：
    - 要求“使用 Markdown 格式/有效 markdown”
    - 因为“有效 markdown”没有唯一的形式，这里采用工程化判定：
      ✅ 只要出现至少一种“明确的 Markdown 结构/语法特征”就算通过
      ❌ 若完全是纯文本（没有任何 markdown 结构），则不通过

    认可的 Markdown 特征（满足任意一项即 True）：
    1) 标题：# / ## / ### ...
    2) 列表：- / * / +  或  1. / 1)
    3) 强调：*italic* / **bold** / __bold__ / _italic_
       - 也覆盖样本里“bold for important numbers”“single italicized line”
    4) 引用：> quote
    5) 代码块/行内代码：``` ``` 或 `code`
    6) 链接/图片：[text](url) / ![alt](url)
    7) 分隔线：--- / *** / ___
    8) 表格：含 | 且有分隔行 ---（常见 markdown 表格形态）

    注：
    - 不强行校验“必须最后一行斜体”或“必须 bullet list”，那属于更细粒度的子约束；
      这里仅检查是否“使用了 markdown 格式”。
    """

    if model_output is None:
        return False
    s = model_output.strip()
    if not s:
        return False


    if re.search(r"(?m)^\s{0,3}#{1,6}\s+\S+", s):
        return True


    if re.search(r"(?m)^\s{0,3}(\-|\*|\+)\s+\S+", s):
        return True
    if re.search(r"(?m)^\s{0,3}\d+[\.\)]\s+\S+", s):
        return True
    if re.search(r"(?m)^\s{0,3}\(\d+\)\s+\S+", s):
        return True


    if re.search(r"\*\*[^*\n]+\*\*", s) or re.search(r"__[^_\n]+__", s):
        return True

    if re.search(r"(?<!\*)\*[^\s\*\n][^*\n]*\*(?!\*)", s):
        return True
    if re.search(r"(?<!_)_[^\s_\n][^_\n]*_(?!_)", s):
        return True


    if re.search(r"(?m)^\s{0,3}>\s+\S+", s):
        return True


    if "```" in s or "~~~" in s:
        return True
    if re.search(r"`[^`\n]+`", s):
        return True


    if re.search(r"!\[[^\]]*\]\([^)]+\)", s):
        return True
    if re.search(r"\[[^\]]+\]\([^)]+\)", s):
        return True


    if re.search(r"(?m)^\s{0,3}(-{3,}|\*{3,}|_{3,})\s*$", s):
        return True


    if "|" in s and re.search(
        r"(?m)^\s*\|?.*\|.*\n\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$",
        s
    ):
        return True


    return False

import re

def _legacy_check_bullet_list(model_output: str) -> bool:
    """
    constraint_id = bullet_list
    统一返回：True / False

    目标：高召回，允许段落中夹 bullet，允许无空格，允许多种“分隔/项目符号”。

    通过条件：
    - 文本中出现： (某个 bullet/分隔符号) + 可选空白 + (内容字符)
      内容字符：字母/数字/下划线/中文（宽松）

    轻微防误判：
    - 避免把 '---' 分隔线当 bullet：'-' 后面不能立刻还是 '-'
    - 避免把 '**bold**' 的 '**' 当 bullet：'*' 后面不能立刻还是 '*'
    """

    if model_output is None:
        return False
    text = model_output.strip()
    if not text:
        return False


    content_char = r"(?:\w|[\u4e00-\u9fff])"


    bullet_chars = (
        r"•●◦‣⁃·∙⋅"           
        r"–—―"                
        r"→⇒➜➤➔►▸"            
        r"▪▫■□▢▣"             
        r"○◉◌"                
        r"✓✔✗✘☑"              
        r"*"                  
        r"\+"                 
    )


    pat_dash = re.compile(rf"-(?!-)\s*{content_char}")


    pat_star = re.compile(rf"\*(?!\*)\s*{content_char}")


    pat_other = re.compile(rf"[{bullet_chars}]\s*{content_char}")


    return bool(pat_dash.search(text) or pat_star.search(text) or pat_other.search(text))

import re

def _legacy_check_numbered_list(model_output: str) -> bool:
    if not model_output:
        return False
    text = model_output.strip()
    if not text:
        return False

    content_char = r"(?:\w|[\u4e00-\u9fff])"


    pat = re.compile(
        rf"(?<!\d)("
        rf"\(\d{{1,3}}\)"                 
        rf"|"
        rf"\d{{1,3}}(?:\.|:|\)|、|,)"      
        rf")\s*{content_char}"
    )

    return bool(pat.search(text))

import csv
import io
import re
from typing import List, Optional

RE_CSV_CODEBLOCK = re.compile(r"```(?:csv)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)

def _legacy_check_csv(
    model_output: str,
    delimiter: str = ",",
    required_header: Optional[List[str]] = None,
    min_rows: int = 1,
    *,
    repair_unquoted_commas: bool = True,
) -> bool:
    if model_output is None:
        return False
    text = model_output.strip()
    if not text:
        return False


    m = RE_CSV_CODEBLOCK.search(text)
    if m:
        candidate = (m.group(1) or "").strip()
        if candidate:
            text = candidate

    lines = [ln.rstrip("\n") for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False


    if len(lines) >= 2:
        best, cur = [], []
        for ln in lines:
            if delimiter in ln:
                cur.append(ln)
            else:
                if len(cur) > len(best):
                    best = cur
                cur = []
        if len(cur) > len(best):
            best = cur
        if best:
            lines = best

    csv_text = "\n".join(lines).strip()
    if not csv_text or delimiter not in csv_text:
        return False


    try:
        reader = csv.reader(io.StringIO(csv_text), delimiter=delimiter)
        rows = [row for row in reader]
    except Exception:
        return False

    rows = [r for r in rows if any(str(c).strip() for c in r)]
    if len(rows) < min_rows:
        return False

    if required_header is not None:
        expected_cols = len(required_header)
    else:
        expected_cols = max(2, len(rows[0]))

    if expected_cols < 2:
        return False


    if repair_unquoted_commas:
        repaired = []
        for r in rows:
            if len(r) < expected_cols:
                return False
            if len(r) > expected_cols:
                head = r[: expected_cols - 1]
                tail = delimiter.join(r[expected_cols - 1:]).strip()
                r = head + [tail]
            repaired.append(r)
        rows = repaired
    else:
        if any(len(r) != expected_cols for r in rows):
            return False


    if required_header is not None:
        header = [c.strip() for c in rows[0]]
        def _norm_header_cell(s: str) -> str:
            return re.sub(r"[\s\.;:]+$", "", str(s).strip().strip('"').strip("'"))
        required = [_norm_header_cell(c) for c in required_header]
        header_norm = [_norm_header_cell(c) for c in header]
        if len(header) < len(required):
            return False
        for i, col in enumerate(required):
            if header_norm[i] != col:
                return False

    return True


import re
from typing import Optional


_CONTRACTION_PAT_STRICT = re.compile(
    r"""
    (?ix)                           # ignorecase + verbose
    \b\w+                           # 前面是一个词
    (?:                             # contraction group
        (?:'|’)t                    # can't, won't (won't 是 't)
      | (?:'|’)re                   # you're
      | (?:'|’)ve                   # I've
      | (?:'|’)ll                   # we'll
      | (?:'|’)m                    # I'm
      | (?:'|’)d                    # I'd / we'd (would/had)
      | (?:'|’)s                    # it's / John's (严格模式都算)
    )
    \b
    """,
    re.VERBOSE | re.IGNORECASE
)

_CONTRACTION_PAT_NO_S = re.compile(
    r"""
    (?ix)
    \b\w+
    (?:
        (?:'|’)t          # <- 这里不再可选，必须有撇号：n't / 't
      | (?:'|’)re
      | (?:'|’)ve
      | (?:'|’)ll
      | (?:'|’)m
      | (?:'|’)d
    )
    \b
    |
    \bwon(?:'|’)t\b       # won't 特例（可选但推荐）
    """,
    re.VERBOSE | re.IGNORECASE
)

def _legacy_check_no_contractions(model_output: str, allow_possessive_s: bool = True) -> bool:
    """
    constraint_id = no_contractions
    统一返回：True / False

    通过条件：输出中不出现英语 contractions。

    参数：
    - allow_possessive_s=False（默认严格）：
        * 把 "'s/’s" 也当成违规（最符合“full forms / no contractions”的常见严格期望）
    - allow_possessive_s=True：
        * 不检查 "'s/’s"（会放过 John's 也会放过 it's，整体会更宽松）
    """
    allow_possessive_s=True
    if model_output is None or not isinstance(model_output, str):
        return False

    text = model_output.strip()
    if not text:

        return True

    pat = _CONTRACTION_PAT_NO_S if allow_possessive_s else _CONTRACTION_PAT_STRICT
    return pat.search(text) is None


import re
from typing import Optional


_LATIN_WORD = r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:[\'’\-][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*"


_CJK_CHAR = r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]"

_TOKEN_RE = re.compile(rf"(?:{_LATIN_WORD})|(?:{_CJK_CHAR})")

def check_word_count(model_output: str, min_words: Optional[int] = None, max_words: Optional[int] = None) -> bool:

    if model_output is None:
        return False

    text = model_output.strip()
    n = 0 if not text else len(_TOKEN_RE.findall(text))

    if min_words is not None and max_words is not None and min_words > max_words:
        min_words, max_words = max_words, min_words

    if min_words is not None and n < min_words:
        return False
    if max_words is not None and n > max_words:
        return False
    return True

import re
from typing import Optional


_URL_RE = re.compile(
    r"(?i)\bhttps?://\S+|\bwww\.\S+|\b\S+\.(?:com|org|net|io|edu|gov|co|uk|jp|de|fr|es|cn|ru)\b"
)


_ABBR_RE = re.compile(
    r"(?i)\b(?:e\.g|i\.e|etc|vs|mr|mrs|ms|dr|prof|sr|jr|u\.s|u\.k|p\.s|a\.m|p\.m)\."
)


_VERSION_RE = re.compile(r"\b(?:v)?\d+(?:\.\d+){2,}\b", re.IGNORECASE)


_SENT_END_RE = re.compile(
    r"(?:"
    r"\.{2,}(?=\s|$|[\"'”’)\]\}])|"     
    r"\.(?=\s|$|[\"'”’)\]\}])|"         
    r"…+(?=\s|$|[\"'”’)\]\}])|"         
    r"[。]+|"                           
    r"[！!]+|"                          
    r"[？\?]+|"                         
    r"[؟]+|"                            
    r"[؛]+|"                            
    r"[。]+|"                           
    r"[．]+(?=\s|$|[\"'”’)\]\}])"        
    r")"
)


_DECIMAL_DOT_RE = re.compile(r"(?<=\d)[\.．](?=\d)")

def check_sentence_count(
    model_output: str,
    min_sentences: Optional[int] = None,
    max_sentences: Optional[int] = None
) -> bool:
    """
    Count sentences by detecting end-of-sentence punctuation blocks.
    Improvements over naive counting:
    - Protects decimal dots (e.g., 45641.35) and full-width decimals (123．45).
    - Protects common URLs/domains so internal dots do not count.
    - Protects common dotted abbreviations (e.g., e.g., i.e., Dr., U.S.).
    - Protects multi-dot version numbers (e.g., v1.2.3).
    - Does NOT treat semicolons as sentence ends (avoids overcounting).
    """
    if model_output is None:
        return False

    text = model_output.strip()
    if not text:
        n = 0
    else:

        text = _DECIMAL_DOT_RE.sub("<DECIMAL_DOT>", text)


        text = _URL_RE.sub("<URL>", text)


        text = _ABBR_RE.sub(lambda m: m.group(0)[:-1] + "<ABBR_DOT>", text)


        text = _VERSION_RE.sub(lambda m: m.group(0).replace(".", "<VER_DOT>"), text)

        text = re.sub(r"(?m)^\s*(\d{1,3})\.\s+", r"\1<LIST_DOT> ", text)


        text = re.sub(r"(?m)^\s*(\d{1,3})\)\s+", r"\1<LIST_RPAREN> ", text)
        text = re.sub(r"(?m)^\s*\((\d{1,3})\)\s+", r"(<LIST_PAREN>\1) ", text)
        text = re.sub(r"(?m)^\s*(\d{1,3})、\s+", r"\1<LIST_DUN> ", text)
        text = re.sub(r"(?m)^\s*(\d{1,3}):\s+", r"\1<LIST_COLON> ", text)

        n = len(_SENT_END_RE.findall(text))


    if min_sentences is not None and max_sentences is not None and min_sentences > max_sentences:
        min_sentences, max_sentences = max_sentences, min_sentences

    if min_sentences is not None and n < min_sentences:
        return False
    if max_sentences is not None and n > max_sentences:
        return False
    return True

import re
from typing import Optional


_PARA_SPLIT_RE = re.compile(r"(?:\r?\n)[ \t]*(?:\r?\n)+")

def check_paragraph_count(model_output: str, min_paragraphs: Optional[int] = None, max_paragraphs: Optional[int] = None) -> bool:
    """
    constraint_id = paragraph_count
    统一返回：True / False

    设计选择（鲁棒 + 低误判）：
    - 只把“空行”当作段落分隔（至少两个换行，中间允许空白）。
      这样不会把 bullet/编号换行误判成多个段落。
    - 过滤掉全空段落。
    - 支持 one_side 与上下限：
        * min_paragraphs=None 表示只检查上限
        * max_paragraphs=None 表示只检查下限
    - inclusive：n >= min, n <= max
    - 若 min > max 自动交换，增强鲁棒性
    """

    if model_output is None:
        return False

    text = model_output.strip()
    if not text:
        n = 0
    else:

        parts = _PARA_SPLIT_RE.split(text)

        parts = [p.strip() for p in parts if p.strip()]
        n = len(parts)

    if min_paragraphs is not None and max_paragraphs is not None and min_paragraphs > max_paragraphs:
        min_paragraphs, max_paragraphs = max_paragraphs, min_paragraphs

    if min_paragraphs is not None and n < min_paragraphs:
        return False
    if max_paragraphs is not None and n > max_paragraphs:
        return False
    return True


import re
from typing import Optional


_LEADING_FORMAT_RE = re.compile(
    r"^(?:"
    r"\ufeff|"
    r"[ \t\r\n]+|"
    r"(?:`{3,}|~{3,})\s*\w*\s*|"
    r"(?:#{1,6}[ \t]+)|"
    r"(?:>\s+)|"
    r"(?:(?:\-|\*|\+)\s+)|"
    r"(?:\*\*+|\*+|_+)[ \t]*|"
    r"[\"'“”‘’]+[ \t]*|"                 
    r"[.。!！?？;；:：,，…\-–—]+[ \t]*|"   
    r")+",
    re.DOTALL
)

_TRAILING_JUNK_AFTER_RE = re.compile(
    r"^(?:"
    r"[ \t\r\n]+|"
    r"[\"'“”‘’]+|"
    r"[)\]}>]+|"
    r"(?:`{3,}|~{3,})\s*|"
    r"[.。!！?？;；:：,，…\-–—]+|"
    r")*$",
    re.DOTALL
)

_CODE_FENCE_OPEN = re.compile(r"^\s*(?:`{3,}|~{3,})\s*\w*\s*\n", re.DOTALL)
_CODE_FENCE_CLOSE = re.compile(r"\n\s*(?:`{3,}|~{3,})\s*$", re.DOTALL)

def _normalize_punct_basic(s: str) -> str:
    return (
        s.replace("’", "'").replace("‘", "'")
         .replace("“", '"').replace("”", '"')
         .replace("：", ":")
    )

def _strip_outer_code_fence(text: str) -> str:
    text = _CODE_FENCE_OPEN.sub("", text)
    text = _CODE_FENCE_CLOSE.sub("", text)
    return text.strip()

def _escape_with_ws_and_optional_ellipsis(required: str) -> str:
    """
    required -> regex fragment
    - whitespace-insensitive: any whitespace run in required => \\s+
    - ellipsis-optional: "..." or "…" in required => OPTIONAL in output
      (output may omit it; if present, allow either form)
    - everything else exact
    """
    out = []
    i = 0
    while i < len(required):
        ch = required[i]

        if ch.isspace():
            while i < len(required) and required[i].isspace():
                i += 1
            out.append(r"\s+")
            continue

        if required.startswith("...", i):
            out.append(r"(?:(?:\.\.\.|…)\s*)?")
            i += 3
            continue

        if ch == "…":
            out.append(r"(?:(?:\.\.\.|…)\s*)?")
            i += 1
            continue

        out.append(re.escape(ch))
        i += 1

    return "".join(out)

def _compile_opening_pattern(required_opening: str, normalize_punct: bool) -> re.Pattern:
    ro = _normalize_punct_basic(required_opening) if normalize_punct else required_opening
    frag = _escape_with_ws_and_optional_ellipsis(ro)
    return re.compile(r"^\s*" + frag, re.DOTALL)

def _compile_closing_pattern(required_closing: str) -> re.Pattern:
    rc = _normalize_punct_basic(required_closing)
    frag = _escape_with_ws_and_optional_ellipsis(rc)
    return re.compile(frag, re.DOTALL)


def check_fixed_opening(
    model_output: str,
    opening: Optional[str] = None,
    normalize_punct: bool = True,
    allow_wrapped_in_quotes: bool = False,
) -> bool:
    """
    Fixed opening check:
    - whitespace-insensitive: required spaces/newlines are treated as equivalent
    - ellipsis-optional: if REQUIRED opening contains "..." or "…", output may omit ellipsis entirely
      (and if present, allow either "..." or "…")
    - allow_wrapped_in_quotes: allow an outer quote right before opening
    - JSON-first-key fallback supported
    """
    if model_output is None:
        return False
    if not opening:
        return True

    text = model_output.lstrip("\ufeff")
    text = _strip_outer_code_fence(text)


    t = _LEADING_FORMAT_RE.sub("", text)

    if allow_wrapped_in_quotes:
        t = t.lstrip(" \t\r\n\"'“”‘’")

    t_cmp = _normalize_punct_basic(t) if normalize_punct else t

    op_pat = _compile_opening_pattern(opening, normalize_punct)
    if op_pat.match(t_cmp):
        return True


    try:
        obj = json.loads(text.strip())
    except Exception:
        return False

    if isinstance(obj, dict):
        keys = list(obj.keys())
        if not keys:
            return False
        k0 = keys[0]
        k0_cmp = _normalize_punct_basic(k0) if normalize_punct else k0
        if allow_wrapped_in_quotes:
            k0_cmp = k0_cmp.lstrip(" \t\r\n\"'“”‘’")
        return op_pat.match(k0_cmp) is not None

    return False


def check_fixed_closing(model_output: str, closing: Optional[str] = None) -> bool:
    """
    Fixed closing check (signature unchanged):
    - whitespace-insensitive inside closing phrase
    - ellipsis-optional inside closing phrase (same rule as opening)
    - allows minimal trailing junk (punct/quotes/whitespace/fences)
    """
    if model_output is None:
        return False
    if not closing or not isinstance(closing, str):
        return True

    text = model_output.rstrip()
    if not text:
        return False

    text2 = _strip_outer_code_fence(text)
    hay = _normalize_punct_basic(text2)

    pat = _compile_closing_pattern(closing)

    last_m = None
    for m in pat.finditer(hay):
        last_m = m
    if last_m is None:
        return False

    after = hay[last_m.end():]
    return _TRAILING_JUNK_AFTER_RE.match(after) is not None


import re
from typing import Optional, Iterable, Set, List

_SENT_BOUNDARY_RE = re.compile(r"[.!?。！？；;\n]+")  
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")

def _is_cased_letter(ch: str) -> bool:
    """是否为“有大小写之分”的字母（Unicode-aware）"""
    return ch.isalpha() and (ch.lower() != ch.upper())

def _all_cased_letters_are(text: str, *, want: str) -> bool:
    """
    want = 'lower' or 'upper'
    """
    for ch in text:
        if not _is_cased_letter(ch):
            continue
        if want == "lower" and ch != ch.lower():
            return False
        if want == "upper" and ch != ch.upper():
            return False
    return True

def _remove_prefix_once(text: str, prefix: str) -> str:
    if text.startswith(prefix):
        return text[len(prefix):]
    return text

def _check_terms_case(text: str, terms: Iterable[str], *, want_lower: bool) -> bool:
    """
    检查：terms 中每个词在文本里出现时，是否都以指定大小写出现。
    简化假设：按“单词边界”匹配（避免匹配到子串）。
    """
    for term in terms:
        if not term:
            continue
        t = term.strip()
        if not t:
            continue

        pat = re.compile(rf"\b{re.escape(t)}\b", re.IGNORECASE)
        for m in pat.finditer(text):
            found = m.group(0)
            if want_lower and found != found.lower():
                return False
            if (not want_lower) and found != found.upper():
                return False
    return True

def check_letter_case(
    model_output: str,
    case: Optional[str] = None,
    *,

    ignore_prefixes: Optional[List[str]] = None,     
    allow_acronyms: Optional[Set[str]] = None,       
    allow_pronoun_I: bool = True,                    
    terms_lower: Optional[Iterable[str]] = None,     
    terms_upper: Optional[Iterable[str]] = None,     
) -> bool:
    """
    更现实的 letter_case 判定：
    - lowercase / uppercase：对所有“有大小写的字母”做 Unicode-aware 检查
    - sentence_case：句首首个字母大写，其余默认小写，但允许 I / acronyms / 固定前缀例外
    - terms_lower/terms_upper：用于“仅某些术语大小写”的约束
    """
    if model_output is None:
        return False
    if not case or not isinstance(case, str):
        return False

    text = model_output.strip()
    if not text:
        return False


    if ignore_prefixes:
        for p in ignore_prefixes:
            if p:
                text = _remove_prefix_once(text, p)

    case_norm = case.strip().lower()


    if terms_lower is not None:
        if not _check_terms_case(text, terms_lower, want_lower=True):
            return False
    if terms_upper is not None:
        if not _check_terms_case(text, terms_upper, want_lower=False):
            return False

    if case_norm == "lowercase":
        return _all_cased_letters_are(text, want="lower")

    if case_norm == "uppercase":
        return _all_cased_letters_are(text, want="upper")

    if case_norm == "title_case":
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['’][A-Za-zÀ-ÖØ-öø-ÿ]+)?", text)
        checked = [w for w in words if len(w) > 1]
        if not checked:
            return False
        small_words = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
        for w in checked:
            if w.lower() in small_words:
                continue
            if w[0] != w[0].upper():
                return False
        return True

    if case_norm == "sentence_case":
        acronyms = set(allow_acronyms or set())

        parts = [p.strip() for p in _SENT_BOUNDARY_RE.split(text) if p.strip()]
        if not parts:
            return False

        for p in parts:

            first_idx = None
            for i, ch in enumerate(p):
                if _is_cased_letter(ch):
                    first_idx = i
                    break
            if first_idx is None:
                continue  


            first_ch = p[first_idx]
            if first_ch != first_ch.upper():
                return False


            rest = p[first_idx + 1 :]


            if allow_pronoun_I:
                rest_wo_I = re.sub(r"\bI\b", "i", rest)
            else:
                rest_wo_I = rest


            rest_norm = rest_wo_I
            if acronyms:
                for a in acronyms:
                    if a and a.isalpha():
                        rest_norm = re.sub(rf"\b{re.escape(a)}\b", a.lower(), rest_norm)

            if not _all_cased_letters_are(rest_norm, want="lower"):
                return False

        return True

    return False


import re
from typing import Optional, Iterable


_CODEBLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`]*`")

_BOLD_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")  
_ITALIC_RE = re.compile(r"(?<!\*)\*(?=\S)(.+?)(?<=\S)\*(?!\*)")  

_EXCL_RE = re.compile(r"[!！]+")

_ARROW_SYMBOL_RE = re.compile(r"(->|→|➡|⇒|⟶|⟹|←|↔|⇄)")
_ARROW_WORD_RE = re.compile(r"\b(arrows?|arrow)\b", re.IGNORECASE)
_ARROW_WORD_ZH_RE = re.compile(r"(箭头|指向|连线|连接)")

_ALLCAPS_WORD_RE = re.compile(r"\b[A-Z]{3,}\b")
_DEFAULT_ACRONYM_BLOCKLIST = {
    "AI", "USA", "US", "UK", "EU", "CEO", "CFO", "CTO", "GDP", "CPU", "GPU", "API", "ID", "OK"
}

def _normalize_text(text: str) -> str:
    t = _CODEBLOCK_RE.sub(" ", text)
    t = _INLINE_CODE_RE.sub(" ", t)
    return t.strip()

def _has_caps_emphasis(text: str, acronym_blocklist: Optional[Iterable[str]] = None) -> bool:
    block = set(acronym_blocklist or _DEFAULT_ACRONYM_BLOCKLIST)
    for m in _ALLCAPS_WORD_RE.finditer(text):
        w = m.group(0)
        if w in block:
            continue
        return True
    return False


def infer_emphasis_mode(constraint_content: Optional[str]) -> str:
    """
    从 constraint_content 推断 emphasis 的 mode。
    推不出来则返回 'any'。
    - double asterisks / surrounding double asterisks (**) / **bold** / bold formatting/text
    - single asterisks (*) / *prediction* / italics
    - generic "asterisks" / "emphasis (such as asterisks)"
    - arrow / capitalization / exclamation 也顺手支持
    """
    if not constraint_content:
        return "any"

    s = constraint_content.strip()
    if not s:
        return "any"

    low = s.lower()


    if "double asterisks" in low or "(**" in low or "**)" in low or "markdown emphasis" in low:
        return "double_asterisks"


    if re.search(r"\bbold\b", low):
        return "double_asterisks"


    if "single asterisks" in low or "(*)" in low or "italics" in low or "italic" in low:
        return "single_asterisks"


    if "asterisks" in low or "with asterisks" in low or "such as asterisks" in low:
        return "asterisks"


    if "exclamation" in low or "exclaim" in low:
        return "exclamation"
    if "capitalization" in low or "all caps" in low or "all-caps" in low:
        return "all_caps"
    if "arrow" in low or "arrows" in low or "箭头" in s:
        return "arrow"

    return "any"


def check_emphasis(
    model_output: str,
    mode: Optional[str] = None,
    *,
    constraint_content: Optional[str] = None,
    allow_codeblock_markers: bool = False,
    acronym_blocklist: Optional[Iterable[str]] = None,
) -> bool:
    """
    - 优先使用显式 mode
    - 否则从 constraint_content 推断 mode
    - 推不出则落入 any
    """
    if model_output is None:
        return False
    raw = model_output.strip()
    if not raw:
        return False

    text = raw if allow_codeblock_markers else _normalize_text(raw)
    if not text:
        return False

    inferred = infer_emphasis_mode(constraint_content)
    m = (mode or inferred or "any").strip().lower()

    has_bold = _BOLD_RE.search(text) is not None
    has_italic = _ITALIC_RE.search(text) is not None
    has_excl = _EXCL_RE.search(text) is not None
    has_caps = _has_caps_emphasis(text, acronym_blocklist=acronym_blocklist)

    has_arrow = (
        _ARROW_SYMBOL_RE.search(text) is not None
        or _ARROW_WORD_RE.search(text) is not None
        or _ARROW_WORD_ZH_RE.search(text) is not None
    )

    if m in ("double_asterisks", "bold", "double-asterisks"):
        return has_bold
    if m in ("single_asterisks", "italic", "single-asterisks"):
        return has_italic
    if m in ("asterisks", "stars"):
        return has_bold or has_italic
    if m in ("all_caps", "caps", "capitalization"):
        return has_caps
    if m in ("exclamation", "exclaim", "exclamations"):
        return has_excl
    if m in ("caps_or_exclamation", "capitalization_or_exclamation"):
        return has_caps or has_excl
    if m in ("arrow", "arrows", "arrow_diagram", "diagram_arrows"):
        return has_arrow


    return has_bold or has_italic or has_caps or has_excl or has_arrow


import re
from typing import Optional

def check_exact_word_inclusion(
    model_output: str,
    *,
    term: Optional[str] = None,
    min_occurs: int = 1,
    max_occurs: Optional[int] = None,
    match_case: bool = False,
    whole_word: bool = True,
    ignore_trailing_period: bool = True,
    normalize_whitespace: bool = True,
) -> bool:
    if not isinstance(model_output, str) or not model_output.strip():
        return False
    if not isinstance(term, str) or not term.strip():


        return True

    text = model_output
    target = term.strip()

    if len(target) >= 2 and (
        (target[0] == target[-1] == '"') or
        (target[0] == target[-1] == "'")
    ):
        target = target[1:-1].strip()

    if ignore_trailing_period:
        target = re.sub(r"[\.。!！\?？]+$", "", target).rstrip()
        if not target:
            return False

    try:
        min_n = int(min_occurs)
    except Exception:
        return False
    if min_n < 0:
        return False

    max_n = None
    if max_occurs is not None:
        try:
            max_n = int(max_occurs)
        except Exception:
            return False
        if max_n < min_n:
            return False

    if normalize_whitespace:
        text_norm = re.sub(r"\s+", " ", text).strip()
        target_norm = re.sub(r"\s+", " ", target).strip()
    else:
        text_norm = text
        target_norm = target

    if not match_case:
        text_cmp = text_norm.casefold()
        target_cmp = target_norm.casefold()
    else:
        text_cmp = text_norm
        target_cmp = target_norm

    if whole_word:
        pattern = re.compile(
            rf"(?<![\wÀ-ÖØ-öø-ÿ]){re.escape(target_cmp)}(?![\wÀ-ÖØ-öø-ÿ])"
        )
        occurrences = len(pattern.findall(text_cmp))
    else:
        occurrences = text_cmp.count(target_cmp)

    if occurrences < min_n:
        return False
    if max_n is not None and occurrences > max_n:
        return False
    return True


import re
from typing import List, Optional

def check_exact_word_exclusion(
    model_output: str,
    *,
    terms: Optional[List[str]] = None,
    match_case: bool = False,
    whole_word: bool = True,
    ignore_trailing_period: bool = True,
) -> bool:
    """
    constraint_id = exact_word_exclusion
    统一返回：True / False

    目标：输出中“不出现”指定禁用词/短语（可以多个）。

    参数（外部模型提取后传入）：
    - terms: 禁用项列表，例如 ["battery", "fuel"] 或 ["life cycle"] 或 ["Forex"]
    - match_case:
        * 默认 False（更稳健：Forex/forex 都算违规）
        * 若你确实要严格大小写，再传 True
    - whole_word:
        * 仅对“单词型 term”启用边界匹配（避免 boxing 匹配到 boxings）
        * 对短语（含空格/标点等）自动走“精确子串”匹配
    - ignore_trailing_period:
        * 若 term 末尾带 '.' 或 '。'，可忽略该句点（你前面说句点可不对上）

    通过条件：
    - 对所有 terms：在输出中都找不到匹配 => True
    - 任意一个命中 => False
    """
    if model_output is None:
        return False
    text = model_output
    if not isinstance(text, str) or not text.strip():

        return True

    if not terms:


        return True

    cleaned: List[str] = []
    for t in terms:
        if not isinstance(t, str):
            continue
        s = t.strip()
        if not s:
            continue
        if ignore_trailing_period and s.endswith((".", "。")):
            s = s[:-1].rstrip()
        if s:
            cleaned.append(s)

    if not cleaned:
        return False

    flags = 0 if match_case else re.IGNORECASE

    def is_single_token(s: str) -> bool:
        return re.fullmatch(r"[\wÀ-ÖØ-öø-ÿ]+", s) is not None

    for term in cleaned:
        if whole_word and is_single_token(term):
            pat = re.compile(rf"\b{re.escape(term)}\b", flags)
            if pat.search(text) is not None:
                return False
        else:
            if match_case:
                if term in text:
                    return False
            else:
                if term.lower() in text.lower():
                    return False

    return True

import re
from typing import Optional

def check_output_language(model_output: str, language: Optional[str] = None, min_ratio: float = 0.85) -> bool:


    if model_output is None or not isinstance(model_output, str):
        return False
    text = model_output.strip()
    if not text:
        return False
    if not language or not isinstance(language, str):
        return False

    lang = language.strip().lower()

    alias = {
        "en": "english", "eng": "english", "english": "english",
        "es": "spanish", "spa": "spanish", "spanish": "spanish",
        "fr": "french",  "fra": "french",  "french": "french",
        "ja": "japanese","jp": "japanese","japanese": "japanese",
        "zh": "chinese", "cn": "chinese", "chinese": "chinese",
        "de": "german", "ger": "german", "german": "german",
        "it": "italian", "ita": "italian", "italian": "italian",
        "pt": "portuguese", "por": "portuguese", "portuguese": "portuguese",
    }
    lang = alias.get(lang, lang)


    def count_matches(pattern: str) -> int:
        return len(re.findall(pattern, text))


    latin = count_matches(r"[A-Za-zÀ-ÖØ-öø-ÿ]")

    han = count_matches(r"[\u4E00-\u9FFF]")

    hira = count_matches(r"[\u3040-\u309F]")   
    kata = count_matches(r"[\u30A0-\u30FF]")   
    kana = hira + kata

    hangul = count_matches(r"[\uAC00-\uD7AF]")


    detectable = latin + han + kana + hangul
    if detectable == 0:

        return False


    spanish_feat = count_matches(r"[ñÑáÁéÉíÍóÓúÚüÜ¿¡]")

    french_feat = count_matches(r"[çÇœŒæÆàÀâÂêÊîÎôÔûÛëËïÏüÜÿŸéÉèÈùÙ]")


    def ratio(x: int) -> float:
        return x / detectable if detectable else 0.0


    if lang == "japanese":

        cjk = han + kana
        if cjk == 0:
            return False

        kana_ratio_in_cjk = kana / cjk  
        han_ratio_in_cjk  = han / cjk


        min_kana_abs = 8

        min_kana_adaptive = min(30, max(min_kana_abs, int(0.06 * cjk)))  
        if kana < min_kana_adaptive:
            return False


        if kana_ratio_in_cjk < 0.12:
            return False


        if han_ratio_in_cjk > 0.96:
            return False

        return True


    if lang == "chinese":

        return (ratio(han) >= min_ratio) and (ratio(kana) <= 0.10)


    if lang in ("english", "spanish", "french", "german", "italian", "portuguese"):

        if ratio(latin) < min_ratio:
            return False


        if lang == "english":

            return (spanish_feat + french_feat) <= max(2, int(0.02 * detectable))


        if lang == "spanish":
            if french_feat >= max(2, int(0.02 * detectable)) and spanish_feat == 0:
                return False
            return True


        if lang == "french":
            if spanish_feat >= max(2, int(0.02 * detectable)) and french_feat == 0:
                return False
            return True

        if lang in ("german", "italian", "portuguese"):
            return True


    return False
import re
from typing import List, Optional

def check_prefix_label(
    model_output: str,
    *,
    prefixes: Optional[List[str]] = None,
    match_case: bool = True,
    strip_leading_symbols: bool = True,
) -> bool:
    """
    更稳的 prefix_label 检查（仍然：出现一次即可通过）
    - 默认 prefixes 当字面量精确匹配
    - 若某条 prefix 以 're:' 开头，则其余部分按正则处理
    - 行首允许 0 个或多个噪声（避免假阴性）
    """
    if model_output is None or not isinstance(model_output, str):
        return False
    text = model_output.strip()
    if not text or not prefixes:
        return False

    flags = 0 if match_case else re.IGNORECASE

    if strip_leading_symbols:

        lead = (
            r"^[ \t]*"
            r"(?:\d+[)\.\:\-]\s*)?"  
            r"[ \t]*"
            r"(?:[>*\"'“”‘’\(\)\[\]\{\}—–\-•·●◦▪︎◆◇★☆_#=|]+[ \t]*)*"
        )
    else:
        lead = r"^[ \t]*"

    for raw in prefixes:
        if not isinstance(raw, str):
            continue
        p = raw.strip()
        if not p:
            continue

        is_regex = False
        core = p
        if p.startswith("re:"):
            is_regex = True
            core = p[3:].strip()
            if not core:
                continue

        if not is_regex:
            core = re.escape(core)

        try:
            pat = re.compile(lead + core, flags | re.MULTILINE)
        except re.error:

            continue

        if pat.search(text) is not None:
            return True

    literal_prefixes = [p.strip() for p in prefixes if isinstance(p, str) and p.strip() and not p.strip().startswith("re:")]
    if literal_prefixes:
        cmp_text = text if match_case else text.lower()
        cmp_prefixes = literal_prefixes if match_case else [p.lower() for p in literal_prefixes]
        if all(p in cmp_text for p in cmp_prefixes):
            return True

    return False


import re
from typing import List, Optional

def check_lexical_diversity(
    model_output: str,
    *,
    words: Optional[List[str]] = None,
    max_repeats: int = 2,
    case_sensitive: bool = False,
    ignore_trailing_punct: bool = True,
) -> bool:
    """
    只处理“确切词语不能使用超过几次”的情况（exact-match）。
    统一返回：True / False

    通过条件：
    - 对于 words 中的每个词/短语，在输出中出现次数 <= max_repeats

    计数规则（偏鲁棒，适配多语言/标点）：
    - 支持单词（battery）与短语（mechanical advantage）
    - 默认不区分大小写（case_sensitive=False）
    - 默认忽略词语末尾的常见标点（ignore_trailing_punct=True），例如：
        "butterfly." 计作 "butterfly" 一次
        "cueva," 计作 "cueva" 一次
    - 对“单词”使用词边界；对“短语”使用“两侧不为字母数字/下划线”的边界（更宽松）

    注意：
    - 这是 EXACT WORD/PHRASE 的计数，不做词形还原（butterflies 不算 butterfly）。
    """
    if model_output is None or not isinstance(model_output, str):
        return False
    if not words or max_repeats < 0:


        return True

    text = model_output
    flags = 0 if case_sensitive else re.IGNORECASE


    tail_punct = r"""[ \t\r\n]*[.,!?;:，。！？；：、】【（）()\[\]{}"'“”‘’·—–-]*"""
    for w in words:
        if not isinstance(w, str):
            return False
        target = w.strip()
        if not target:
            return False

        is_phrase = bool(re.search(r"\s", target))

        if is_phrase:


            core = re.escape(target)
            pat = rf"(?<![\w]){core}(?={tail_punct})(?![\w])"
        else:

            core = re.escape(target)
            if ignore_trailing_punct:
                pat = rf"\b{core}\b(?={tail_punct})"
            else:
                pat = rf"\b{core}\b"

        count = len(re.findall(pat, text, flags))
        if count > max_repeats:
            return False

    return True


_CLEAN_BULLET_LINE_RE = re.compile(
    r"^\s*(?:[-+•‣◦▪▫–—→⇒✓✔])\s+\S|^\s*\*(?!\*)\s+\S",
    re.MULTILINE,
)
_CLEAN_NUMBERED_LINE_RE = re.compile(
    r"^\s*(?:\(\d{1,3}\)|\d{1,3}(?:[.)、:]))\s+\S",
    re.MULTILINE,
)
_CLEAN_CONTRACTION_STRICT_RE = re.compile(
    r"(?i)\b\w+(?:['’]t|['’]re|['’]ve|['’]ll|['’]m|['’]d|['’]s)\b"
)
_CLEAN_CONTRACTION_NO_S_RE = re.compile(
    r"(?i)\b\w+(?:['’]t|['’]re|['’]ve|['’]ll|['’]m|['’]d)\b"
)


def check_bullet_list(model_output: str) -> bool:
    if model_output is None:
        return False
    text = str(model_output).strip()
    if not text:
        return False
    return bool(_CLEAN_BULLET_LINE_RE.search(text))


def check_numbered_list(model_output: str) -> bool:
    if model_output is None:
        return False
    text = str(model_output).strip()
    if not text:
        return False
    return bool(_CLEAN_NUMBERED_LINE_RE.search(text))


def check_item_count(
    model_output: str,
    min_items: Optional[int] = None,
    max_items: Optional[int] = None,
    item_type: Optional[str] = None,
) -> bool:
    """
    Count visible top-level output items for VCIF item_count constraints.

    item_type can be "bullet", "numbered", "csv", "json", or None/auto.
    The checker is intentionally conservative: it counts explicit list rows,
    CSV data rows, or JSON array/object entries, and falls back to paragraph
    lines only when no structured item marker is present.
    """
    if model_output is None:
        return False
    text = str(model_output).strip()
    if not text:
        return False

    def _within(n: int) -> bool:
        if min_items is not None and n < min_items:
            return False
        if max_items is not None and n > max_items:
            return False
        return True

    kind = (item_type or "").strip().lower()

    if kind in ("json", ""):
        try:
            json_text = text
            m = re.search(r"```(?:json)?\s*(.*?)\s*```", json_text, re.I | re.S)
            if m:
                json_text = m.group(1).strip()
            obj = json.loads(json_text)
            if isinstance(obj, list):
                n = len(obj)
                if kind == "json" or n > 0:
                    return _within(n)
            if isinstance(obj, dict):


                for preferred_key in ("evidence", "items", "observations", "steps", "points"):
                    val = obj.get(preferred_key)
                    if isinstance(val, list):
                        return _within(len(val))
                list_values = [v for v in obj.values() if isinstance(v, list)]
                if len(list_values) == 1:
                    return _within(len(list_values[0]))
                n = len(obj)
                if kind == "json" or n > 0:
                    return _within(n)
        except Exception:
            if kind == "json":
                return False

    numbered = _CLEAN_NUMBERED_LINE_RE.findall(text)
    bullets = _CLEAN_BULLET_LINE_RE.findall(text)

    if kind in ("numbered", "ordered"):
        return _within(len(numbered))
    if kind in ("bullet", "bulleted", "unordered"):
        return _within(len(bullets))

    if numbered:
        return _within(len(numbered))
    if bullets:
        return _within(len(bullets))

    inline_numbered = re.findall(r"(?<!\w)\d+[\.\)]\s+", text)
    if inline_numbered:
        return _within(len(inline_numbered))

    if kind == "":
        try:
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if len(lines) >= 2 and "," in lines[0]:
                rows = list(csv.reader(lines))
                data_rows = [r for r in rows[1:] if any(cell.strip() for cell in r)]
                if data_rows and _within(len(data_rows)):
                    return True
        except Exception:
            pass

    if kind in ("csv",):
        try:
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if len(lines) >= 2 and "," in lines[0]:
                rows = list(csv.reader(lines))
                data_rows = [r for r in rows[1:] if any(cell.strip() for cell in r)]
                return _within(len(data_rows))
        except Exception:
            if kind == "csv":
                return False

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) > 1:
        return _within(len(lines))
    return _within(1)


def check_plain_text(model_output: str) -> bool:
    if model_output is None:
        return False
    text = str(model_output).strip()
    if not text:
        return False


    if check_json(text):
        return False
    if "```" in text or "~~~" in text:
        return False
    if re.search(r"`[^`]+`", text):
        return False
    if re.search(r"\*\*[^*\n]+\*\*|__[^_\n]+__", text):
        return False
    if re.search(r"(?<!\*)\*(?![\s*])[^*\n]+\*(?!\*)", text):
        return False
    if re.search(r"(?m)^\s{0,3}#{1,6}\s+\S+", text):
        return False
    if re.search(r"(?m)^\s{0,3}>\s+\S+", text):
        return False
    if re.search(r"(?m)^\s*\|?.*\|.*\n\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$", text):
        return False
    if re.search(r"<[A-Za-z][^>]*>", text):
        return False
    if "\\[" in text or "\\]" in text or "\\(" in text or "\\)" in text or "$$" in text:
        return False
    return True


def check_no_contractions(model_output: str, allow_possessive_s: bool = True) -> bool:
    if model_output is None or not isinstance(model_output, str):
        return False
    text = model_output.strip()
    if not text:
        return True
    pat = _CLEAN_CONTRACTION_NO_S_RE if allow_possessive_s else _CLEAN_CONTRACTION_STRICT_RE
    if pat.search(text) is not None:
        return False
    if allow_possessive_s:
        clear_s_contraction = re.compile(
            r"(?i)\b(?:it|he|she|that|this|what|who|where|when|why|how|there|here|let|"
            r"someone|somebody|something|everyone|everybody|everything|nobody|nothing|one)['’]s\b"
        )
        if clear_s_contraction.search(text) is not None:
            return False
    return True


def check_csv(
    model_output: str,
    delimiter: str = ",",
    required_header: Optional[List[str]] = None,
    min_rows: int = 2,
    *,
    repair_unquoted_commas: bool = True,
) -> bool:
    if model_output is None:
        return False
    text = str(model_output).strip()
    if not text:
        return False

    m = RE_CSV_CODEBLOCK.search(text)
    if m:
        text = (m.group(1) or "").strip()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < min_rows:
        return False
    if not all(delimiter in ln for ln in lines):
        best, cur = [], []
        for ln in lines:
            if delimiter in ln:
                cur.append(ln)
            else:
                if len(cur) > len(best):
                    best = cur
                cur = []
        if len(cur) > len(best):
            best = cur
        if len(best) < min_rows:
            return False
        lines = best

    try:
        parsed = [row for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)]
    except Exception:
        return False
    parsed = [row for row in parsed if any(str(c).strip() for c in row)]
    if len(parsed) < min_rows:
        return False

    expected_cols = len(required_header) if required_header is not None else len(parsed[0])
    if expected_cols < 2:
        return False

    repaired = []
    for row in parsed:
        if len(row) < expected_cols:
            return False
        if len(row) > expected_cols:
            if not repair_unquoted_commas:
                return False
            row = row[: expected_cols - 1] + [delimiter.join(row[expected_cols - 1:]).strip()]
        repaired.append(row)
    parsed = repaired

    if any(len(row) != expected_cols for row in parsed):
        return False
    if required_header is not None:
        def _norm_header_cell(s: str) -> str:
            return re.sub(r"[\s\.;:]+$", "", str(s).strip().strip('"').strip("'"))
        header = [_norm_header_cell(c) for c in parsed[0]]
        required = [_norm_header_cell(c) for c in required_header]
        if header[: len(required)] != required:
            return False
    return True
