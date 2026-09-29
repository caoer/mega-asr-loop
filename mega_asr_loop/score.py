"""The scorer: tokens, alignment and error rates for Chinese, English and mixed text.

A token is one CJK character or one Latin word, so the token error rate (substitutions + deletions + insertions
over reference tokens) is CER on Chinese-only text, WER on English-only text and MER, the mixed error rate, on
mixed text. Four modes, from two lineages:

normalized  The headline. NFKC, lower case, punctuation removed, fillers removed (呃 嗯 唔 anywhere; um uh hmm er
            erm mm ah eh uhm emm en as words), Chinese numeral runs that start with a digit or 十 turned Arabic
            (千问 and 百分之 stay words), Latin words split on '-' and '_' (GPT-6 = GPT 6), 她/它 → 他.
verbatim    NFKC only: case, punctuation (one token per mark) and fillers all count. Punctuation and filler
            errors are read from this mode as side counts, never from the headline.
asrbench    mega-asr's `asrbench score` exactly (its internal/score): width fold, lower case, a letter↔digit
            change splits a word (RTX4090 = RTX 4090), fillers 嗯 呃 um uh uhm erm hmm mm mhm dropped, number
            words zero…ninety as digits, 他/她/它 → 他 and 的/地/得 → 的, a run of spelled letters is one word
            (c c c = ccc; a run of only a/i stays). tests/fixtures/asrbench-parity.tsv holds asrbench's own rows.
folded      The LoRA gate's text (decision 21): traditional characters written simplified first (t2s below), then
            asrbench plus the two folds the Python side adds. Disfluency
            folding drops the extra fillers 啊 哎 唉 诶 欸 额 哦 噢 ah oh er eh and collapses an immediate repeat
            of a 1–4 token n-gram to one copy (我们我们 = 我们): every repeat in the reference, and a hypothesis
            repeat only where the reference repeats that n-gram too (tokens(hyp, mode, ref)), so the fold never
            charges a deletion for words the hypothesis said. Numeral normalization writes numbers one way on both
            sides (二零一五 = 2015, 百分之十四 = 14% = 14, 三千五 = 3500, 零点零一 = 0.01, 3万 = 30000,
            2,000 = 2000); every numeral run converts, words included (一个 = 1个), on both sides alike.

normalized and verbatim are the calibration lineage (the reference-building work's scorer); asrbench and folded
are the runtime and gate lineage. They differ on purpose: 的/地/得, number words and spelled letters fold in one and
not the other, so compare numbers only within a mode.

A reference's uncertainty marks `[?a|b]` score as their first alternative; the clip counts the marks.

Side counts, never a gated measure, read the verbatim score: punctuation, fillers, erhua (儿) and case. A gated count
(content deletions, decode events) runs on the gate's own mode alignment (`deletions(..., mode)`). With a label's
backing votes (backing.py) a clip also carries the backed-only columns: errors on backed reference tokens over backed
tokens, the unconfirmed share, and `ref-gap` insertions (a token 2 or more voting families also inserted there).
"""
import bisect
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from importlib import resources

MODES = ("normalized", "verbatim", "asrbench", "folded")

# CJK characters, one token each: Go's unicode.Han, Hiragana, Katakana and Hangul (Unicode 15.0), merged.
_CJK = (
    (0x1100, 0x11FF), (0x2E80, 0x2E99), (0x2E9B, 0x2EF3), (0x2F00, 0x2FD5), (0x3005, 0x3005), (0x3007, 0x3007),
    (0x3021, 0x3029), (0x302E, 0x302F), (0x3038, 0x303B), (0x3041, 0x3096), (0x309D, 0x309F), (0x30A1, 0x30FA),
    (0x30FD, 0x30FF), (0x3131, 0x318E), (0x31F0, 0x321E), (0x3260, 0x327E), (0x32D0, 0x32FE), (0x3300, 0x3357),
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xA960, 0xA97C), (0xAC00, 0xD7A3), (0xD7B0, 0xD7C6), (0xD7CB, 0xD7FB),
    (0xF900, 0xFA6D), (0xFA70, 0xFAD9), (0xFF66, 0xFF6F), (0xFF71, 0xFF9D), (0xFFA0, 0xFFBE), (0xFFC2, 0xFFC7),
    (0xFFCA, 0xFFCF), (0xFFD2, 0xFFD7), (0xFFDA, 0xFFDC), (0x16FE2, 0x16FE3), (0x16FF0, 0x16FF1), (0x1AFF0, 0x1AFF3),
    (0x1AFF5, 0x1AFFB), (0x1AFFD, 0x1AFFE), (0x1B000, 0x1B122), (0x1B132, 0x1B132), (0x1B150, 0x1B152),
    (0x1B155, 0x1B155), (0x1B164, 0x1B167), (0x1F200, 0x1F200), (0x20000, 0x2A6DF), (0x2A700, 0x2B739),
    (0x2B740, 0x2B81D), (0x2B820, 0x2CEA1), (0x2CEB0, 0x2EBE0), (0x2F800, 0x2FA1D), (0x30000, 0x3134A),
    (0x31350, 0x323AF),
)
_CJK_LO = [lo for lo, _ in _CJK]


def is_cjk(ch):
    o = ord(ch)
    i = bisect.bisect_right(_CJK_LO, o) - 1
    return i >= 0 and o <= _CJK[i][1]


# --- uncertainty marks -------------------------------------------------------------------------------------------

UNCERTAIN = re.compile(r"\[\?([^\]|]*)(?:\|([^\]]*))?\]")


def best_guess(text):
    """Resolve every [?a|b] mark to its first alternative."""
    return UNCERTAIN.sub(lambda m: m.group(1), text or "")


def uncertain_spans(text):
    return [(m.group(1), m.group(2)) for m in UNCERTAIN.finditer(text or "")]


# --- normalized and verbatim ---------------------------------------------------------------------------------------

FILLERS_ZH = "呃嗯唔"                      # removed anywhere: never content in dictation
FILLERS_EN = {"um", "uh", "hmm", "er", "erm", "mm", "ah", "eh", "uhm", "emm", "en"}
_LATIN = re.compile(r"[A-Za-z0-9]+(?:[-.'’][A-Za-z0-9]+)*")
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CN_NUM = re.compile("[" + "".join(_CN_DIGITS) + "".join(_CN_UNITS) + "]+")
_TA = str.maketrans("她它", "他他")


def _cn_to_int(s):
    """一百二十三 → 123; 十五 → 15; 二零二六 → 2026 (a digit string when there are no units)."""
    if not any(c in _CN_UNITS for c in s):
        return "".join(str(_CN_DIGITS[c]) for c in s)
    total = section = num = 0
    for c in s:
        if c in _CN_DIGITS:
            num = _CN_DIGITS[c]
        elif c == "万":
            total += (section + num) * 10000
            section = num = 0
        else:
            section += (num or 1) * _CN_UNITS[c]
            num = 0
    return str(total + section + num)


def _cn_num_repl(m):
    """Convert a numeral run only when it starts with a digit or 十 (千问, 百分, 万一 stay), spaced so that
    paper一下 becomes paper 1 下, not paper1."""
    run = m.group(0)
    if run[0] in _CN_DIGITS or run[0] == "十":
        return " " + _cn_to_int(run) + " "
    return run


def _tokens_calib(text, mode):
    s = unicodedata.normalize("NFKC", text or "")
    if mode == "normalized":
        s = s.lower()
        s = re.sub(f"[{FILLERS_ZH}]", "", s)
        s = _CN_NUM.sub(_cn_num_repl, s)
        s = s.translate(_TA)
    toks, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        m = _LATIN.match(s, i)
        if m:
            if mode == "normalized":
                toks.extend(t for t in re.split(r"[-_]", m.group(0)) if t)
            else:
                toks.append(m.group(0))
            i = m.end()
            continue
        if is_cjk(ch) or mode == "verbatim":     # verbatim keeps punctuation and symbols, one token per mark
            toks.append(ch)
        i += 1
    if mode == "normalized":
        toks = [t for t in toks if t not in FILLERS_EN]
    return toks


def is_punct(tok):
    return len(tok) == 1 and not is_cjk(tok) and not tok.isalnum()


def is_filler(tok):
    return tok in FILLERS_EN or (len(tok) == 1 and tok in FILLERS_ZH)


# --- asrbench and folded -------------------------------------------------------------------------------------------
# A port of mega-asr internal/score (Tokenize, DropFillers, joinLetters) and of the session's fold_score.py.
# A token is [text, punct] while tokenizing: punct is the class of the mark that follows it, which decides
# where a run of spelled letters ends.

_PEND, _PPAUSE = "e", "p"
AB_FILLERS = {"嗯", "呃", "um", "uh", "uhm", "erm", "hmm", "mm", "mhm"}
EXTRA_FILLERS = {"啊", "哎", "唉", "诶", "欸", "额", "哦", "噢", "ah", "oh", "er", "eh"}
_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_NUMBER_WORDS.update({w: str(30 + 10 * i) for i, w in enumerate(
    "thirty forty fifty sixty seventy eighty ninety".split())})
_HOMOPHONES = {"她": "他", "它": "他", "地": "的", "得": "的"}


def _fold(c):
    o = ord(c)
    if 0xFF01 <= o <= 0xFF5E:
        return chr(o - 0xFEE0)
    if o == 0x3000:
        return " "
    if o == 0xFF61:
        return "。"
    if o == 0xFF64:
        return "、"
    if c in "’‘":
        return "'"
    return c


def _is_letter(c):
    return unicodedata.category(c).startswith("L")


def _is_digit(c):
    return unicodedata.category(c) == "Nd"


def _pclass(c):
    if c in ".。?!…":
        return _PEND
    if c in ",、;:":
        return _PPAUSE
    return None


def _ab_tokenize(s):
    rs = [_fold(c) for c in s or ""]
    toks, word, digits = [], [], False

    def flush():
        if word:
            toks.append(["".join(word).lower(), None])
            word.clear()

    def nxt(i):
        return rs[i + 1] if i + 1 < len(rs) else "\0"

    for i, r in enumerate(rs):
        if is_cjk(r):
            flush()
            toks.append([r, None])
        elif _is_letter(r) or _is_digit(r):
            d = _is_digit(r)
            if word and d != digits:
                flush()
            if not word:
                digits = d
            word.append(r)
        elif unicodedata.category(r) == "Mn" and word:
            word.append(r)
        elif r == "'" and word and not digits and _is_letter(nxt(i)) and not is_cjk(nxt(i)):
            word.append(r)
        elif r == "." and word and digits and _is_digit(nxt(i)):
            word.append(r)
        else:
            flush()
            c = _pclass(r)
            if c and toks and toks[-1][1] != _PEND:
                toks[-1][1] = c
    flush()
    return toks


def _single_letter(t):
    return len(t[0]) == 1 and ord(t[0]) < 0x7F and t[0].isalpha()


def _join_letters(toks):
    out, i = [], 0
    while i < len(toks):
        j = i
        while j < len(toks) and _single_letter(toks[j]) and (j == i or toks[j - 1][1] is None):
            j += 1
        if j - i < 2 or all(toks[k][0] in ("a", "i") for k in range(i, j)):
            out.append(toks[i])
            i += 1
            continue
        out.append(["".join(toks[k][0] for k in range(i, j)), toks[j - 1][1]])
        i = j
    return out


def _drop_fillers(toks):
    out = []
    for t in toks:
        if t[0] in AB_FILLERS:
            continue
        w = _NUMBER_WORDS.get(t[0], t[0])
        out.append([_HOMOPHONES.get(w, w), t[1]])
    return _join_letters(out)


def _repeat_mask(w):
    """True for every token inside an immediate n-gram repeat (n = 1..4)."""
    m = [False] * len(w)
    for n in range(1, 5):
        for i in range(len(w) - 2 * n + 1):
            if w[i:i + n] == w[i + n:i + 2 * n]:
                for k in range(i, i + 2 * n):
                    m[k] = True
    return m


def _folded_raw(text):
    """`folded`'s tokens before the repeat collapse: the extra fillers are already dropped."""
    return [t[0] for t in _drop_fillers(_ab_tokenize(numerals(t2s(text)))) if t[0] not in EXTRA_FILLERS]


def _repeated_there(h, r):
    """where(i, n) for _collapse: does the reference r repeat h[i:i + n] where h's repeat at i aligns to r? The raw
    tokens of both are aligned; the repeat's aligned reference span must meet a repeat of the same n-gram in r."""
    spans = {}
    for n in range(1, 5):
        for p in range(len(r) - 2 * n + 1):
            if r[p:p + n] == r[p + n:p + 2 * n]:
                spans.setdefault(tuple(r[p:p + n]), []).append((p, p + 2 * n - 1))
    at = []                       # the reference index each h token aligns to (an insertion: the next one)

    def where(i, n):
        ss = spans.get(tuple(h[i:i + n]))
        if not ss:
            return False
        if not at:
            k = 0
            for op, _r, _h in align(r, h):
                if op != "D":
                    at.append(k)
                if op != "I":
                    k += 1
        lo, hi = at[i], at[i + 2 * n - 1]
        return any(p <= hi and lo <= q for p, q in ss)
    return where


def _collapse(toks, where=None):
    """Every immediate repeat of a 1–4 token n-gram collapsed to one copy; with `where`, the repeats it admits."""
    out, i = [], 0
    while i < len(toks):
        for n in range(4, 0, -1):
            if i + 2 * n <= len(toks) and toks[i:i + n] == toks[i + n:i + 2 * n] and (
                    where is None or where(i, n)):
                i += n
                break
        else:
            out.append(toks[i])
            i += 1
    return out


_CN_DIG = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}
_CN_BIG = {"万": 10 ** 4, "亿": 10 ** 8}
_CN_RUN = re.compile(r"(百分之)?([零〇一二两三四五六七八九十百千万亿]+)(?:点([零〇一二三四五六七八九]+))?")
_AR_UNIT = re.compile(r"(\d+(?:\.\d+)?)([十百千万亿])")


def _cn_int(run):
    if not any(c in _CN_UNIT or c in _CN_BIG for c in run):
        return "".join(str(_CN_DIG[c]) for c in run)
    total = section = num = 0
    for c in run:
        if c in _CN_DIG:
            num = _CN_DIG[c]
        elif c in _CN_UNIT:
            section += (num or (1 if c == "十" else 0)) * _CN_UNIT[c]
            num = 0
        else:
            total += (section + num or 1) * _CN_BIG[c]
            section = num = 0
    if num and len(run) > 1 and run[-2] in _CN_UNIT and _CN_UNIT[run[-2]] >= 100:
        num *= _CN_UNIT[run[-2]] // 10          # 三千五 = 3500
    elif num and len(run) > 1 and run[-2] in _CN_BIG:
        num *= _CN_BIG[run[-2]] // 10           # 两万三 = 23000
    return str(total + section + num)


def numerals(s):
    """Numbers written one way: Chinese numerals as Arabic, units applied to Arabic numbers, thousands commas
    dropped."""
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s or "")

    def ar(m):
        v = float(m.group(1)) * {**_CN_UNIT, **_CN_BIG}[m.group(2)]
        return str(int(v)) if v == int(v) else str(v)

    def cn(m):
        out = _cn_int(m.group(2))
        if m.group(3):
            out += "." + "".join(str(_CN_DIG[c]) for c in m.group(3))
        return " " + out + " "

    return _CN_RUN.sub(cn, _AR_UNIT.sub(ar, s))


# --- traditional → simplified -----------------------------------------------------------------------------------------

_T2S = []


def t2s_fold():
    """(name, function) of the traditional → simplified fold in use: `opencc` when it is importable, else the
    built-in table mega_asr_loop/t2s.txt (OpenCC's TSCharacters, one character each)."""
    if not _T2S:
        try:
            import opencc
            _T2S.append(("opencc", opencc.OpenCC("t2s").convert))
        except Exception:  # not installed, or a build without the t2s config: the built-in table
            text = resources.files(__package__).joinpath("t2s.txt").read_text(encoding="utf-8")
            table = {}
            for line in text.splitlines():
                if line and not line.startswith("#"):
                    a, b = line.split("\t")
                    table[ord(a)] = b
            _T2S.append(("table", lambda s: s.translate(table)))
    return _T2S[0]


def t2s(text):
    """Traditional characters written simplified, before any vote or `folded` alignment."""
    return t2s_fold()[1](text or "")


# --- tokens, alignment, one clip -----------------------------------------------------------------------------------

def tokens(text, mode="normalized", ref=None):
    """The token list of text in a mode. ref is the reference text a hypothesis is scored against: in `folded` a
    hypothesis repeat collapses only where the reference repeats that n-gram too (at the aligned place), so a repeat
    the reference writes differently (deploy 的 deploy 的 against deployed 的 deploy 的) is scored, not charged as
    deletions. Without ref (a reference, a term) every repeat collapses; other modes ignore ref."""
    if mode in ("normalized", "verbatim"):
        return _tokens_calib(text, mode)
    if mode == "asrbench":
        return [t[0] for t in _drop_fillers(_ab_tokenize(text))]
    if mode == "folded":
        w = _folded_raw(text)
        return _collapse(w, None if ref is None else _repeated_there(w, _folded_raw(ref)))
    raise ValueError(f"unknown scoring mode {mode!r}; one of {', '.join(MODES)}")


def term_tokens(term, mode="normalized"):
    """A named term's tokens as a mode matches them. asrbench reads its terms without the filler, number-word,
    homophone and spelled-letter folds (so a term holding 得 or 地 never matches its folded text); every other mode
    tokenizes a term as it tokenizes the text."""
    if mode == "asrbench":
        return [t[0] for t in _ab_tokenize(term)]
    return tokens(term, mode)


def align(ref, hyp):
    """Token-level Levenshtein alignment with asrbench's backtrace: a list of (kind, ref_tok, hyp_tok), kind in
    '=' (match), 'S', 'D' (a reference token missing), 'I'; the absent side is None."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        ri, Di, Dp = ref[i - 1], D[i], D[i - 1]
        for j in range(1, m + 1):
            Di[j] = min(Dp[j - 1] + (ri != hyp[j - 1]), Dp[j] + 1, Di[j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def _count(w, t):
    """Non-overlapping occurrences of the token sequence t in w, as asrbench counts them."""
    n = i = 0
    while i + len(t) <= len(w):
        if w[i:i + len(t)] == t:
            n += 1
            i += len(t)
        else:
            i += 1
    return n


@dataclass
class Clip:
    """One reference/hypothesis pair scored in one mode."""
    mode: str
    ref: int                    # reference tokens
    sub: int
    dele: int
    ins: int
    ops: list = field(repr=False)
    guesses: int = 0            # [?a|b] marks in the reference, scored as their first alternative
    han_ref: int = 0            # CJK reference tokens, and the errors on CJK tokens
    han_err: int = 0
    lat_ref: int = 0            # Latin/digit reference tokens, and the errors on them
    lat_err: int = 0
    term_ref: int = 0           # named-term occurrences in the reference, and how many the hypothesis kept
    term_hit: int = 0
    marks: str = None           # the reference tokens' backing (b/s/u) when the comparison is measured, else None
    bref: int = 0               # backed reference tokens
    berr: int = 0               # errors on backed tokens, plus insertions that are not ref-gap: the backed-only count
    unconf: int = 0             # unconfirmed reference tokens (no voting family holds them)
    refgap: int = 0             # insertions that 2 or more voting families also make there

    @property
    def errors(self):
        return self.sub + self.dele + self.ins

    @property
    def rate(self):
        return self.errors / self.ref if self.ref else 0.0

    def punctuation(self):
        """(errors touching a punctuation mark, reference marks): verbatim mode only."""
        return side_counts(self.ops, is_punct)

    def fillers(self):
        """(deleted, inserted, reference fillers): verbatim mode only."""
        dele = sum(1 for k, r, h in self.ops if k in "SD" and r is not None and is_filler(r)
                   and not (h is not None and is_filler(h)))
        ins = sum(1 for k, r, h in self.ops if k in "SI" and h is not None and is_filler(h)
                  and not (r is not None and is_filler(r)))
        return dele, ins, sum(1 for _, r, _h in self.ops if r is not None and is_filler(r))

    def erhua(self):
        """(deleted, inserted, reference) 儿: verbatim mode only; a convention, never a gated measure."""
        return _one_token(self.ops, ERHUA)

    def case(self):
        """Substitutions that differ only in letter case: verbatim mode only."""
        return sum(1 for k, r, h in self.ops if k == "S" and r.lower() == h.lower())

    @property
    def backed_rate(self):
        return self.berr / self.bref if self.bref else 0.0


ERHUA = "儿"


def _one_token(ops, tok):
    dele = sum(1 for k, r, h in ops if k in "SD" and r == tok and h != tok)
    ins = sum(1 for k, r, h in ops if k in "SI" and h == tok and r != tok)
    return dele, ins, sum(1 for _, r, _h in ops if r == tok)


def _script(tok):
    """'han' for a CJK token, 'lat' for a letter or digit word, None for a mark."""
    if is_cjk(tok[0]):
        return "han"
    return "lat" if (tok[0].isalnum() or len(tok) > 1) else None


def score(ref, hyp, mode="normalized", terms=(), marks=None, gaps=None):
    """Score hypothesis text against reference text. terms are named terms (strings) whose hits are counted. marks
    (one b/s/u per reference token, backing_mask's) and gaps (ref_gaps') add the backed-only columns; marks that do
    not line up with the reference's tokens in this mode raise ValueError."""
    rg = best_guess(ref)
    r, h = tokens(rg, mode), tokens(hyp, mode, rg)
    ops = align(r, h)
    kinds = Counter(k for k, _, _ in ops)
    c = Clip(mode, len(r), kinds["S"], kinds["D"], kinds["I"], ops, guesses=len(uncertain_spans(ref)))
    if marks is not None:
        if len(marks) != len(r):
            raise ValueError(f"{len(marks)} backing marks for {len(r)} {mode} reference tokens")
        c.marks = marks
        c.bref, c.unconf = marks.count(BACKED), marks.count(UNCONFIRMED)
        i = 0
        for k, _rt, ht in ops:
            if k == "I":
                if (gaps or {}).get(i, {}).get(ht, 0) >= 2:
                    c.refgap += 1
                else:
                    c.berr += 1
                continue
            if k != "=" and marks[i] == BACKED:
                c.berr += 1
            i += 1
    for t in r:
        s = _script(t)
        if s:
            setattr(c, s + "_ref", getattr(c, s + "_ref") + 1)
    for k, rt, ht in ops:
        if k == "=":
            continue
        s = _script(rt if k in "SD" else ht)
        if s:
            setattr(c, s + "_err", getattr(c, s + "_err") + 1)
    for term in terms:
        t = term_tokens(term, mode)
        if t:
            nr = _count(r, t)
            c.term_ref += nr
            c.term_hit += min(nr, _count(h, t))
    return c


def side_counts(ops, pred):
    """Errors that touch tokens satisfying pred, and the reference's count of such tokens."""
    err = sum(1 for k, r, h in ops if k != "=" and ((r is not None and pred(r)) or (h is not None and pred(h))))
    return err, sum(1 for _, r, _h in ops if r is not None and pred(r))


def deletion_kind(tok, in_repeat):
    return "filler" if tok in EXTRA_FILLERS else "repeat" if in_repeat else "content"


def deletions(ref, hyp, mode="folded"):
    """The deleted reference tokens of the alignment in `mode` (the gate's: decision 8), by kind: `filler` (an extra
    filler), `repeat` (inside an immediate 1–4-gram repeat of the reference) and `content` (anything else). Content
    deletions are the gate's deletion count. In `folded` mode fillers and repeats are folded before the alignment,
    and 一二三 against 123 is no deletion at all; `asrbench` mode keeps them, for parity with `megameet score`."""
    rg = best_guess(ref)
    rw, hw = tokens(rg, mode), tokens(hyp, mode, rg)
    mask = _repeat_mask(rw)
    out = Counter(filler=0, repeat=0, content=0)
    i = 0
    for k, r, _h in align(rw, hw):
        if k == "D":
            out[deletion_kind(r, mask[i])] += 1
        if k != "I":
            i += 1
    return out


def ref_gaps(ref, family_texts, mode="folded"):
    """{gap: {token: families}}: the tokens each family's outputs insert between reference tokens gap-1 and gap, ref
    being the reference text. A family counts once however many outputs it has. family_texts should hold the
    comparison's voters only."""
    rg = best_guess(ref)
    ref_tokens = tokens(rg, mode)
    out = {}
    for texts in family_texts.values():
        seen = set()
        for t in texts:
            i = 0
            for k, _r, h in align(ref_tokens, tokens(t, mode, rg)):
                if k == "I":
                    seen.add((i, h))
                else:
                    i += 1
        for g, tok in seen:
            out.setdefault(g, Counter())[tok] += 1
    return out


# --- per segment: categories and decode events (decisions 9 and 17) ---------------------------------------------------

EDGE = 3                   # an error within this many tokens of a chunk boundary goes to the boundary's category
EVENT_RUN = 8              # consecutive deleted reference tokens that make a decode event
EVENT_SEGMENT = 20         # reference tokens the segment must hold
EVENT_BACKED = 6           # of the run's tokens backed, when the comparison has votes


def boundary_category(reason):
    """The category of a chunk boundary from its cut reason: a forced cut (`max`) or a pause."""
    return "chunk-forced" if reason == "max" else "chunk-pause"


def by_segment(ref, parts, mode="folded", marks=None):
    """One take's errors per segment (decision 17). parts is [(text, category, end_reason)] in order: the take's
    per-segment hypothesis texts, each segment's category and the reason of its end edge. The reference is aligned to
    the segments' tokens in order; a hypothesis token belongs to its segment, a deleted reference token to the
    segment of the last hypothesis token before it (the first segment when none precedes). Errors within EDGE tokens
    of a boundary between two chunks go to the boundary's category.

    A decode event (decision 9) is a run of EVENT_RUN or more consecutive deleted reference tokens, placed whole in
    the segment where it begins, when that segment holds EVENT_SEGMENT or more reference tokens and, with marks,
    EVENT_BACKED or more of the run's tokens are backed. Returns {"cats": {category: {ref, err, cdel, events}},
    "events": [{segment, category, start, len, backed}]}; segment is 1-based."""
    rg = best_guess(ref)
    r = tokens(rg, mode)
    if marks is not None and len(marks) != len(r):
        marks = None
    hyp, seg_of, bounds = [], [], []
    for k, (text, _cat, end) in enumerate(parts):
        t = tokens(text or "", mode, rg)
        hyp += t
        seg_of += [k] * len(t)
        if k < len(parts) - 1:
            bounds.append((len(hyp), boundary_category(end)))
    cats = [c or "whole" for _t, c, _e in parts]
    rep = _repeat_mask(r)
    out = {}

    def cell(c):
        return out.setdefault(c, {"ref": 0, "err": 0, "cdel": 0, "events": 0})

    def edge(pos, gap):
        for p, bc in bounds:
            if (abs(pos - p) < EDGE) if gap else (p - EDGE <= pos < p + EDGE):
                return bc
        return None

    i = j = 0
    seg_ref = Counter()
    dels = []                    # (ref index, segment) of each deletion, in order
    for k, rt, ht in align(r, hyp):
        if k == "D":
            sg = seg_of[j - 1] if j else 0
            where = edge(j, True) or cats[sg]
            cell(cats[sg])["ref"] += 1
            seg_ref[sg] += 1
            cell(where)["err"] += 1
            if deletion_kind(rt, rep[i]) == "content":
                cell(where)["cdel"] += 1
            dels.append((i, sg))
            i += 1
            continue
        sg = seg_of[j]
        if k != "I":
            cell(cats[sg])["ref"] += 1
            seg_ref[sg] += 1
        if k != "=":
            cell(edge(j, False) or cats[sg])["err"] += 1
        if k != "I":
            i += 1
        j += 1
    events, n = [], 0
    while n < len(dels):
        m = n
        while m + 1 < len(dels) and dels[m + 1][0] == dels[m][0] + 1:
            m += 1
        start, sg, length = dels[n][0], dels[n][1], m - n + 1
        backed = marks[start:start + length].count(BACKED) if marks is not None else None
        if length >= EVENT_RUN and seg_ref[sg] >= EVENT_SEGMENT and (backed is None or backed >= EVENT_BACKED):
            events.append({"segment": sg + 1, "category": cats[sg], "start": start, "len": length, "backed": backed})
            cell(cats[sg])["events"] += 1
        n = m + 1
    return {"cats": out, "events": events}


# --- backing: which independent families heard each reference token ------------------------------------------------

UNKNOWN = "unknown"
BACKED, SPLIT, UNCONFIRMED = "b", "s", "u"


class Unmeasured(Exception):
    """Fewer than 2 families may vote on a comparison: its backed-only measures are `unmeasured`."""


def backing_mask(votes, exclude=()):
    """(voters, marks) for one comparison. `votes` is a label's {family: "0110…"} (mega_asr_loop/backing.py); the
    voters are its families but `unknown` and those in `exclude` (the candidate's, the reference's provenance
    family, any the run names). marks holds one character per label token: `b` backed (2 or more voters contain it,
    so both of 2), `s` split (1 does), `u` unconfirmed (none does). Fewer than 2 voters raise Unmeasured."""
    voters = sorted(f for f in (votes or {}) if f != UNKNOWN and f not in set(exclude))
    if len(voters) < 2:
        raise Unmeasured(f"{len(voters)} voting famil{'y' if len(voters) == 1 else 'ies'}"
                         f"{' (' + ', '.join(voters) + ')' if voters else ''} after excluding "
                         f"{', '.join(sorted(set(exclude))) or 'none'}; a comparison needs 2")
    n = {len(votes[f]) for f in voters}
    if len(n) != 1:
        raise ValueError(f"votes of different lengths: {', '.join(f'{f} {len(votes[f])}' for f in voters)}")
    marks = []
    for i in range(n.pop()):
        c = sum(votes[f][i] == "1" for f in voters)
        marks.append(BACKED if c >= 2 else SPLIT if c == 1 else UNCONFIRMED)
    return voters, "".join(marks)


# --- aggregation and comparison ------------------------------------------------------------------------------------

class Tally:
    """Clips summed into one cell: the token-weighted rate (errors over reference tokens, summed) beside the
    per-take mean."""

    def __init__(self):
        self.takes = self.ref = self.sub = self.dele = self.ins = self.exact = self.guessed = 0
        self.punct_err = self.punct_ref = self.fill_del = self.fill_ins = self.fill_ref = 0
        self.er_del = self.er_ins = self.er_ref = self.case = 0
        self.term_ref = self.term_hit = 0
        self.measured = self.mref = self.bref = self.berr = self.unconf = self.refgap = 0
        self.rates = []

    def add(self, c):
        self.takes += 1
        self.ref += c.ref
        self.sub += c.sub
        self.dele += c.dele
        self.ins += c.ins
        self.exact += c.errors == 0
        self.guessed += c.guesses > 0
        self.term_ref += c.term_ref
        self.term_hit += c.term_hit
        self.rates.append(c.rate)
        if c.marks is not None:
            self.measured += 1
            self.mref += c.ref
            self.bref += c.bref
            self.berr += c.berr
            self.unconf += c.unconf
            self.refgap += c.refgap
        if c.mode == "verbatim":
            pe, pr = c.punctuation()
            fd, fi, fr = c.fillers()
            self.punct_err += pe
            self.punct_ref += pr
            self.fill_del += fd
            self.fill_ins += fi
            self.fill_ref += fr
            ed, ei, er = c.erhua()
            self.er_del += ed
            self.er_ins += ei
            self.er_ref += er
            self.case += c.case()

    @property
    def errors(self):
        return self.sub + self.dele + self.ins

    @property
    def rate(self):
        return self.errors / self.ref if self.ref else 0.0

    @property
    def macro(self):
        return sum(self.rates) / len(self.rates) if self.rates else 0.0

    @property
    def backed_rate(self):
        """Errors on backed tokens (and insertions that are not ref-gap) over backed tokens, on measured takes."""
        return self.berr / self.bref if self.bref else None

    @property
    def unconfirmed(self):
        """The unconfirmed share of the measured takes' reference tokens."""
        return self.unconf / self.mref if self.mref else None

    def as_dict(self):
        return {"takes": self.takes, "ref": self.ref, "errors": self.errors, "rate": self.rate, "macro": self.macro,
                "S": self.sub, "D": self.dele, "I": self.ins, "exact": self.exact, "guessed": self.guessed,
                "term_ref": self.term_ref, "term_hit": self.term_hit,
                "punct_err": self.punct_err, "punct_ref": self.punct_ref,
                "filler_del": self.fill_del, "filler_ins": self.fill_ins, "filler_ref": self.fill_ref,
                "erhua_del": self.er_del, "erhua_ins": self.er_ins, "erhua_ref": self.er_ref, "case": self.case,
                "measured": self.measured, "backed_ref": self.bref, "backed_err": self.berr,
                "backed_rate": self.backed_rate, "unconfirmed": self.unconfirmed, "ref_gap": self.refgap}


def paired_bootstrap(ref, base_err, cand_err, resamples=10000, seed=1):
    """95 % CI of the rate change (candidate − base) / reference tokens, resampling takes with replacement; the three
    lists are per take, in the same order. A CI whose low end is above zero means the candidate is worse."""
    k = len(ref)
    if not k:
        return 0.0, 0.0
    rng, ds = random.Random(seed), []
    for _ in range(resamples):
        idx = rng.choices(range(k), k=k)
        r = sum(ref[j] for j in idx)
        ds.append(sum(cand_err[j] - base_err[j] for j in idx) / r if r else 0.0)
    ds.sort()
    return ds[int(0.025 * resamples)], ds[int(0.975 * resamples) - 1]


def read_terms(path):
    """Named terms, one per line; a line starting with '#' is a comment (asrbench's rule, so `C#` stays a term)."""
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


# --- the store: every output of every take with a reference ----------------------------------------------------------

TIERS = ("consensus", "edit", "reviewed", "label")     # weakest first; gates and score use `reviewed` and above
FIELDS = ("text", "text_raw")                          # after the engine's post chain, and before it


def _tag(v):
    """A take's split or language: the value itself, or its `tag`."""
    if isinstance(v, dict):
        v = v.get("tag")
    return v if isinstance(v, str) and v else "-"


def output_label(o):
    """engine[/model] kind[/path]: one scored column per output identity (config_sha aside)."""
    s = o.get("engine") or "?"
    if o.get("model"):
        s += "/" + o["model"]
    kp = "/".join(x for x in (o.get("kind"), o.get("path")) if x)
    return f"{s} {kp}" if kp else s


def overall_label(o):
    """engine[/model] kind/*: the engine's overall row over its decode paths, or None for an output without a path."""
    if not o.get("path"):
        return None
    s = (o.get("engine") or "?") + ("/" + o["model"] if o.get("model") else "")
    return f"{s} {o.get('kind') or ''}/*"


def is_overall(label):
    return label.endswith("/*")


GROUPS = {"lang": ("zh", "en", "mixed"), "class": ("close-talk", "far-field", "unknown")}


def group_of(row, by="lang"):
    """The take's group: its language tag, or its device's class (close-talk, far-field, unknown)."""
    if by == "class":
        c = (row.get("device") or {}).get("class")
        return c if c in GROUPS["class"] else "unknown"
    return _tag(row.get("lang"))


def score_store(rows, modes=("normalized", "verbatim"), min_tier="reviewed", terms=(), by="lang", backing=None):
    """Score every output of every take whose reference has a tier at or above min_tier.

    Returns (cells, clips, info): cells {(label, field, mode, split, group): Tally}, the group being the take's
    language (by="lang") or device class (by="class"), with split and group also rolled up as "all"; clips
    {(label, field, mode): {id: (split, group, ref tokens, errors)}} for paired comparisons; info counts what was
    scored and skipped. An engine that scored on two or more decode paths (megavoice's `recorded/whole` and
    `recorded/chunked`) also gets its overall label, `engine kind/*`: the token-weighted sum of its paths.

    backing, when given, is a function (row, output, mode) -> (marks, gaps) or None (backing.for_score): a clip it
    measures carries the backed-only columns; one it cannot (fewer than 2 voters, votes in another mode) does not."""
    floor = TIERS.index(min_tier)
    cells, clips = {}, {}
    paths = {}
    info = Counter()
    for row in rows:
        ref = row.get("reference") or {}
        if not (ref.get("text") or "").strip():
            continue
        if ref.get("tier") not in TIERS or TIERS.index(ref["tier"]) < floor:
            info["below tier"] += 1
            continue
        info["takes"] += 1
        info["guessed"] += bool(uncertain_spans(ref["text"]))
        split, lang = _tag(row.get("split")), group_of(row, by)
        for o in row.get("outputs", []):
            if o.get("error"):
                info["failed outputs"] += 1
                continue
            label, top = output_label(o), overall_label(o)
            if top:
                paths.setdefault(top, set()).add(o["path"])
            for fld in FIELDS:
                if o.get(fld) is None:
                    continue
                for mode in modes:
                    bk = backing(row, o, mode) if backing and mode != "verbatim" else None
                    try:
                        c = score(ref["text"], o[fld], mode, terms, *(bk or (None, None)))
                    except ValueError:        # votes of another label text or mode: not measured here
                        c = score(ref["text"], o[fld], mode, terms)
                    for lb in (label, top) if top else (label,):
                        for sp in (split, "all"):
                            for lg in (lang, "all"):
                                cells.setdefault((lb, fld, mode, sp, lg), Tally()).add(c)
                    clips.setdefault((label, fld, mode), {})[row["id"]] = (split, lang, c.ref, c.errors)
                    if top:
                        at = clips.setdefault((top, fld, mode), {})
                        _, _, r0, e0 = at.get(row["id"], (split, lang, 0, 0))
                        at[row["id"]] = (split, lang, r0 + c.ref, e0 + c.errors)
    one = {t for t, ps in paths.items() if len(ps) < 2}  # a single path's overall row would repeat it
    cells = {k: t for k, t in cells.items() if k[0] not in one}
    clips = {k: v for k, v in clips.items() if k[0] not in one}
    return cells, clips, info


def pairwise(clips, mode="normalized", fld="text", resamples=10000):
    """For each pair of outputs scored on shared takes: [(a, b, split, takes, rate a, rate b, (lo, hi))]."""
    labels = sorted(lb for lb, f, m in clips if f == fld and m == mode)
    out = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            if is_overall(a) != is_overall(b):  # an engine overall pairs with overalls, a path with paths
                continue
            A, B = clips[(a, fld, mode)], clips[(b, fld, mode)]
            ids = [k for k in A if k in B]
            for sp in sorted({A[k][0] for k in ids}) + ["all"]:
                sel = [k for k in ids if sp == "all" or A[k][0] == sp]
                ref = [A[k][2] for k in sel]
                if not sum(ref):
                    continue
                ea, eb = [A[k][3] for k in sel], [B[k][3] for k in sel]
                out.append((a, b, sp, len(sel), sum(ea) / sum(ref), sum(eb) / sum(ref),
                            paired_bootstrap(ref, ea, eb, resamples)))
    return out


def _pct(x):
    return f"{100 * x:.2f} %"


def render(cells, clips, info, modes, min_tier, terms=(), resamples=10000, by="lang"):
    """The score tables as markdown; `by` names the group score_store keyed the cells by."""
    labels = sorted({k[0] for k in cells})
    splits = sorted({k[3] for k in cells} - {"all"}) + ["all"]
    langs = [lg for lg in GROUPS[by] if any(k[4] == lg for k in cells)]
    per = {"lang": "Per language", "class": "Per device class"}[by]
    L = [f"# Scores: {info['takes']} takes with a reference of tier {min_tier} or above",
         "",
         f"Skipped: {info['below tier']} takes below the tier, {info['failed outputs']} failed outputs. "
         f"{info['guessed']} takes carry `[?a|b]` marks, scored as their first alternative. "
         "Rate = token edits / reference tokens (zh CER, en WER, mixed MER); per-take mean beside it."]
    if any(is_overall(lb) for lb in labels):
        L[-1] += " An output `engine kind/*` is that engine over all its decode paths; its paths follow it."
    for mode in modes:
        L += ["", f"## {mode}", ""]
        if mode == "verbatim":
            L += ["| output | field | split | takes | rate | punctuation errors / marks | fillers deleted / ref · inserted "
                  "| 儿 deleted / ref · inserted | case-only |",
                  "|---|---|---|---|---|---|---|---|---|"]
        else:
            L += ["| output | field | split | takes | ref tokens | rate | per-take mean | S / D / I | exact |"
                  + (" terms |" if terms else ""),
                  "|---|---|---|---|---|---|---|---|---|" + ("---|" if terms else "")]
        for lb in labels:
            for fld in FIELDS:
                for sp in splits:
                    t = cells.get((lb, fld, mode, sp, "all"))
                    if not t:
                        continue
                    if mode == "verbatim":
                        p = f"{t.punct_err} / {t.punct_ref}" + (f" = {100 * t.punct_err / t.punct_ref:.1f} %" if t.punct_ref else "")
                        L.append(f"| {lb} | {fld} | {sp} | {t.takes} | {_pct(t.rate)} | {p} | "
                                 f"{t.fill_del} / {t.fill_ref} · {t.fill_ins} | {t.er_del} / {t.er_ref} · {t.er_ins} "
                                 f"| {t.case} |")
                    else:
                        tm = f" {t.term_hit}/{t.term_ref} |" if terms else ""
                        L.append(f"| {lb} | {fld} | {sp} | {t.takes} | {t.ref:,} | {_pct(t.rate)} | {_pct(t.macro)} | "
                                 f"{t.sub} / {t.dele} / {t.ins} | {t.exact} |{tm}")
        backed = [(lb, fld, sp, t) for lb in labels for fld in FIELDS for sp in splits
                  if (t := cells.get((lb, fld, mode, sp, "all"))) and t.measured]
        if mode != "verbatim" and backed:
            L += ["", f"Reference sensitivity, {mode}: the charged rate beside the backed-only rate (errors on tokens "
                  "2 or more independent families heard, over those tokens; `ref-gap` insertions not charged) and the "
                  "share of reference tokens no voting family heard, over the takes whose comparison has 2 or more "
                  "voting families.", "",
                  f"| output | field | split | measured takes | charged ({mode}) | backed-only ({mode}) | unconfirmed "
                  "| ref-gap insertions |", "|---|---|---|---|---|---|---|---|"]
            for lb, fld, sp, t in backed:
                L.append(f"| {lb} | {fld} | {sp} | {t.measured} | {_pct(t.rate)} | {_pct(t.backed_rate or 0)} | "
                         f"{_pct(t.unconfirmed or 0)} | {t.refgap} |")
        if mode != "verbatim" and langs:
            L += ["", f"{per}, `text`, {mode}: cells are rate (takes, reference tokens).", "",
                  "| output | split | " + " | ".join(langs) + " |", "|---|---|" + "---|" * len(langs)]
            for lb in labels:
                for sp in splits:
                    row = [cells.get((lb, "text", mode, sp, lg)) for lg in langs]
                    if any(row):
                        L.append(f"| {lb} | {sp} | " + " | ".join(
                            f"{_pct(t.rate)} ({t.takes}, {t.ref:,})" if t else "–" for t in row) + " |")
    head = next((m for m in modes if m != "verbatim"), None)
    pairs = pairwise(clips, head, "text", resamples) if head else []
    if pairs:
        L += ["", f"## Pairs, `text`, {head}: the change B − A, paired bootstrap 95 % CI over shared takes", "",
              "| A | B | split | takes | A | B | Δ | 95 % CI |", "|---|---|---|---|---|---|---|---|"]
        for a, b, sp, n, ra, rb, (lo, hi) in pairs:
            L.append(f"| {a} | {b} | {sp} | {n} | {_pct(ra)} | {_pct(rb)} | {100 * (rb - ra):+.2f} pt | "
                     f"[{100 * lo:+.2f}, {100 * hi:+.2f}] |")
    return "\n".join(L) + "\n"
