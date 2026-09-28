#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers==0.23.2"]
# ///
"""prepare.py's segments -> cleaned Fun-ASR-Nano training data.

  uv run recipes/funasr-nano/clean.py DATA [--corrections F] [--label-fixes F] [--vocab F]... | [--terms F] [--speaker TEXT]
                             [--speakers F [--speaker-class C]] [--second F [--keep-p P]] [--drop-ids F]
                             [--relabel F [--relabel-min-latin S] [--repair]] [--runtime-hotwords F [--runtime-share S]]
                             [--term-floor N [--term-repeat-max K]] [--valid-clips F] [--tokenizer F]

Reads DATA/segments.jsonl and writes DATA/train.jsonl and DATA/valid.jsonl
(the ChatML rows FunASR trains on, audio paths relative to DATA),
DATA/decisions.jsonl (what happened to every segment) and
DATA/clean-report.json (the counts per step). Steps, in order:

  1. empty        drop segments whose label is empty (a silent chunk)
     speaker      with --speakers (speakers.py split's output), keep only the
                  segments of --speaker-class (default single: you alone)
  2. mismatch     drop segments whose label and today's model disagree on more
                  than --max-mismatch of the label's tokens: a label cut in the
                  wrong place, truncated, or belonging to other audio
  3. corrections  apply a megavoice corrections table (mishearing TAB intended,
                  longest first, every occurrence) to the labels, as megavoice
                  applies it to its own output. Then --label-fixes, the labels'
                  own mishearings of your names (same format, e.g. "orbit lee TAB
                  Orbitly"), case-insensitive at word boundaries, spaces and
                  hyphens optional: the runtime table is written for the
                  runtime's mishearings and rarely matches a label's.
  4. jev          ask Jev (TypeSafe) per segment whether the label renders a
                  name or term wrongly; P >= --min-p flags the segment. Which
                  --vocab term the speaker said is asked too and recorded, not
                  used: on a labelled sample it fired on correct text. A flagged
                  segment is dropped unless --second has another recognizer's
                  transcript of it. Then the two are aligned token by token,
                  and Jev judges each place where the label has words the
                  second transcript does not: are the label's words a
                  mishearing? No place at P >= --min-p: keep the label. Every
                  such place inside a vocabulary term of the second transcript,
                  the term Jev named for the flag: write the term into the
                  label (fix). Otherwise drop. --keep-p sets a stricter cutoff
                  for keeping (every place under it); fixes stay at --min-p.
                  --drop-ids drops listed segments afterwards (a reviewer's
                  rejections). Needs
                  TYPESAFE_API_KEY; without it the step is skipped. Answers are
                  cached in DATA/jev.jsonl and DATA/second.jsonl, so a rerun
                  asks only for new labels. With --relabel and --repair, a
                  flagged segment is not settled here: it is relabelled like
                  every other, and the repair step decides it.
  5. relabel      with --relabel, an English-heavy label (Latin words >= --relabel-min-latin
                  of its tokens; 0 relabels every segment) becomes the other
                  recognizer's text, fillers stripped, both tables applied. Where the two differ and
                  the label's words there hold a vocabulary term, or the label is
                  all English and the other text has Chinese there, the label's words
                  stay: a general recognizer misses personal terms more often
                  than it misses function words, and can switch language
                  mid-English.
     repair       with --repair: a flagged segment whose label lacks
                  the term Jev named (P >= --min-p) gets it written over the
                  label's closest spelling of it (letters alike >= 0.7 where
                  the two recognizers differ, >= 0.85 elsewhere; never over
                  another of your names); with no such place it is dropped. A flag that names no term keeps the
                  relabelled text: the other recognizer fixed the word.
  6. prompt       the user turn megavoice's runtime sends: "语音转写：" or,
                  with hotwords, funasr get_prompt()'s 热词列表 header. A label
                  holding vocabulary terms gets them plus 0-3 random other
                  terms; --distractor-rate of the others get 1-3 random terms
                  only, so a hotword never forces its way into the text. With
                  --runtime-hotwords (megavoice's hotwords.txt), --runtime-share
                  of the rows with hotwords get exactly that list instead: the
                  prompt the runtime sends is then in the training data.
  7. split        whole days go to valid.jsonl when
                  sha256("mega-asr-valid-v1:" + day) falls under --valid; when
                  no day does, the day with the lowest hash. With --valid-clips
                  (the loop's export split), the listed clips go to valid.jsonl
                  and every other to train.jsonl instead.
     floor        with --term-floor N, train rows holding a name that fewer than
                  N train rows hold are repeated until it reaches N (at most
                  --term-repeat-max extra copies of a row). clean-report.json
                  lists every name's train and valid rows before and after.

Terms: --terms (terms.py's terms.tsv) gives the names: the terms of kind "name"
are protected in the relabel, asked about by Jev, and are the hotword pool.
Without it, --vocab's terms are.
"""
import argparse, difflib, hashlib, http.client, json, os, random, re, sys, time, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import FILLERS, is_cjk, units  # noqa: E402

JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.13.0"
TOKENIZER_URL = ("https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/resolve/"
                 "272c57b82523ada6fd87095e955f8e29100979ab/Qwen3-0.6B/tokenizer.json")
HOTWORD_HEADER = "请结合上下文信息，更加准确地完成语音转写任务。如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n"
SPEAKER = "Speech-to-text output of one speaker."


def prompt(hotwords):
    """The user turn before the audio, as funasr/models/fun_asr_nano/model.py
    get_prompt() and megavoice's llama-funasr-cli build it."""
    head = HOTWORD_HEADER + "热词列表：[" + ", ".join(hotwords) + "]\n" if hotwords else ""
    return head + "语音转写："


def read_corrections(path):
    rules = []
    for line in Path(path).expanduser().read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        src, sep, dst = line.rstrip("\r").partition("\t")
        if sep and src:
            rules.append((src, dst))
    return sorted(rules, key=lambda r: -len(r[0].encode()))  # megavoice: longest (bytes) first, stable


def fix_rules(rules):
    """A label-side mishearing table as regexes: case-insensitive, at word
    boundaries, spaces and hyphens between words optional ("Nimbus Ops D",
    "nimbus opsd" and "Nimbus-OpsD" are one rule), longest first."""
    out = []
    for src, dst in sorted(rules, key=lambda r: -len(r[0])):
        words = [w for w in re.split(r"[\s\-]+", src) if w]
        if words:
            out.append((re.compile(r"(?<![A-Za-z0-9])" + r"[\s\-]*".join(map(re.escape, words)) + r"(?![A-Za-z0-9])",
                                   re.I), dst))
    return out


def apply_fixes(text, fixes):
    for pat, dst in fixes:
        text = pat.sub(dst, text)
    return text


def read_vocab(paths):
    """term -> description; TSV (term TAB what it is) or one term per line."""
    terms = {}
    for p in paths:
        for line in Path(p).expanduser().read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                term, _, what = line.partition("\t")
                terms.setdefault(term.strip(), what.strip() or None)
    return terms


def has_term(tokens, term_tokens):
    n = len(term_tokens)
    return n > 0 and any(tokens[i:i + n] == term_tokens for i in range(len(tokens) - n + 1))


def jev_ask(key, text, terms, speaker):
    qs = {
        "e": {"type": "noul", "instructions": {
            "transcript": text,
            "question": "Does `transcript` contain a word the speech recognizer got wrong: a proper noun, "
                        "product name or technical term rendered as a different-sounding word, spelled-out "
                        "letters, or Chinese characters that make no sense in context?"},
            "criteria": {"true": "At least one span is clearly a mishearing of a name or term.",
                         "false": "Every word reads as what the speaker meant."}},
        "t": {"type": "choice", "instructions": {
            "transcript": text,
            "question": "If `transcript` contains a mishearing of one of these vocabulary terms, which term "
                        "was the speaker actually saying?"},
            "criteria": {**terms, "none": "No vocabulary term is misheard in the transcript "
                                          "(a term written correctly counts as none)."}},
    }
    a = jev_post(key, {"transcript": text, "source": speaker}, qs)
    t = a["t"]
    return {"p_error": a["e"]["noul"], "term": t["choice"], "p_term": t["probabilities"][t["choice"]]}


def jev_post(key, state, questions):
    body = json.dumps({"model": JEV_MODEL, "state": state, "questions": questions}).encode()
    for attempt in range(5):
        req = urllib.request.Request(JEV_URL, data=body, method="POST", headers={
            "Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                a = json.load(r)["answers"]
            if set(a) >= set(questions):
                return a
            e = KeyError(sorted(set(questions) - set(a)))
        except (OSError, http.client.HTTPException) as err:  # URLError, timeouts, resets
            e = err
        if attempt == 4:
            raise SystemExit(f"clean: jev failed 5 times, last: {e}")
        time.sleep(2 ** attempt)


def diff_places(label, second):
    """Where two transcripts of one segment differ, token by token (units()):
    [(i1, i2, j1, j2)] ranges into units(label) and units(second). A place
    that differs only in spacing or case ("browse r" / "browser") is not one."""
    a, b = units(label), units(second)
    ops = difflib.SequenceMatcher(None, [u[0] for u in a], [u[0] for u in b], autojunk=False).get_opcodes()
    return a, b, [(i1, i2, j1, j2) for op, i1, i2, j1, j2 in ops if op != "equal"
                  and "".join(u[0] for u in a[i1:i2]) != "".join(u[0] for u in b[j1:j2])]


def second_ask(key, label, second, speaker):
    """Jev, per place where the label has words the second transcript does
    not: are the label's words there a mishearing (a name, a term, or an
    ordinary word)? Places where the label has nothing (the second transcript
    heard an extra word, often a repeat) are not asked."""
    a, b, places = diff_places(label, second)
    asked = [p for p in places if p[1] > p[0]]
    qs = {}
    for n, (i1, i2, j1, j2) in enumerate(asked):
        st, en = a[i1][1], a[i2 - 1][2]
        qs[str(n)] = {"type": "noul", "instructions": {
            "marked": label[:st] + "⟦" + label[st:en] + "⟧" + label[en:],
            "second_reads": second[b[j1][1]:b[j2 - 1][2]] if j2 > j1 else "",
            "question": "`transcript` and `second_transcript` are two speech recognizers' transcripts of the same "
                        "audio. `marked` is `transcript` with ⟦ ⟧ around words where it differs from "
                        "`second_transcript`, which heard `second_reads` there. Are the words in ⟦ ⟧ a mishearing: "
                        "words the speaker most likely did not say, such as a name or term rendered as a "
                        "different-sounding word or spelled-out letters, Chinese characters that make no sense in "
                        "context, or an ordinary word that does not fit where `second_reads` does?"},
            "criteria": {"true": "The words in ⟦ ⟧ are a mishearing: the speaker most likely said something else "
                                 "there.",
                         "false": "The words in ⟦ ⟧ are plausibly what the speaker said: `second_reads` is no better "
                                  "(a filler, spelling, number format, grammar variant, or the second recognizer's "
                                  "own mistake)."}}
    ans = jev_post(key, {"transcript": label, "second_transcript": second, "source": speaker}, qs) if qs else {}
    return [{"at": list(p), "p": ans[str(n)]["noul"]} for n, p in enumerate(asked)]


def consensus(label, second, asked, min_p, term_joins, jev_term, keep_p):
    """keep / fix / drop for a Jev-flagged label, given a second transcript and
    second_ask()'s answers. A place is suspect when Jev puts P >= min_p on the
    label's words there being a mishearing. No suspect place, and every place
    under keep_p: the second transcript agrees with the label wherever the
    flagged term can be, keep.
    Every suspect place a vocabulary-term fix (the place lies inside a
    vocabulary term of the second transcript, and it is the term Jev named
    when it flagged the label, jev_term): write the term into the label. Any
    other suspect place: they disagree, drop."""
    a, b, _ = diff_places(label, second)
    occ = [(j, j + n, term_joins[k]) for j in range(len(b)) for n in range(1, min(6, len(b) - j) + 1)
           if (k := "".join(u[0] for u in b[j:j + n])) in term_joins]
    fixes, suspect = [], [h for h in asked if h["p"] >= min_p]
    for h in suspect:
        i1, i2, j1, j2 = h["at"]
        hit = [(o1, o2, t) for o1, o2, t in occ if j2 > j1 and o1 <= j1 and j2 <= o2 and t == jev_term]
        if not hit:
            return "drop", label, len(suspect), []
        o1, o2, term = hit[0]
        new = term if (o1, o2) == (j1, j2) else second[b[j1][1]:b[j2 - 1][2]]
        fixes.append((a[i1][1], a[i2 - 1][2], new))
    if not fixes:
        return ("keep", label, 0, []) if all(h["p"] < keep_p for h in asked) else ("drop", label, 0, [])
    text = label
    for st, en, new in sorted(fixes, reverse=True):
        text = text[:st] + new + text[en:]
    return "fix", text, len(suspect), [f"{label[st:en]} → {new}" for st, en, new in fixes]


FILLER_RE = re.compile(r"(?:(?<![\w'])(?:" + "|".join(sorted((f for f in FILLERS if f.isascii()), key=len, reverse=True))
                       + r")(?![\w'])|" + "|".join(f for f in FILLERS if not f.isascii()) + r")[\s,.!?;:，。！？；：、…]*",
                       re.I)


def strip_fillers(text):
    """Drop the scorer's fillers with the marks around them ("Uh, take the
    file, um, now" -> "Take the file now")."""
    t = re.sub(r"(?<![\w'])(?:" + "|".join(f for f in FILLERS if f.isascii()) + r")(?=[A-Z])", " ", text)  # "uhStarting"
    t = re.sub(r"([,，、]?)\s*" + FILLER_RE.pattern, lambda m: m[1] + " ", t, flags=re.I)
    t = re.sub(r"\s+([,.!?;:，。！？；：、])", r"\1", t)
    t = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", t)
    t = re.sub(r"\s+", " ", t).strip(" ,，、")
    return t[:1].upper() + t[1:] if t[:1].isascii() and text.lstrip()[:1].isupper() else t


def latin_share(text):
    """Latin words / (Latin words + Han characters) of a label."""
    u = [t for t, _, _ in units(text)]
    return sum(not is_cjk(t[0]) for t in u) / len(u) if u else 0.0


def relabel(label, other, term_joins):
    """other (another recognizer's transcript, fillers stripped) as the new
    label, except where the two differ and the label's words there hold a
    vocabulary term, or the label is all English and the other has Chinese
    there (a recognizer that switches language mid-English): that place keeps the
    label's words. Returns (text, the places that kept the label)."""
    a, b, places = diff_places(label, other)
    occ = [(i, i + n) for i in range(len(a)) for n in range(1, min(6, len(a) - i) + 1)
           if "".join(u[0] for u in a[i:i + n]) in term_joins]
    han = lambda us: any(is_cjk(u[0][0]) for u in us)
    keep = [(i1, i2, j1, j2) for i1, i2, j1, j2 in places
            if any(o1 < i2 and i1 < o2 if i2 > i1 else o1 < i1 < o2 for o1, o2 in occ)
            or not han(a) and han(b[j1:j2])]  # Chinese in an all-English label: a switch only the other heard
    word = lambda c: c.isalnum() and not is_cjk(c)
    text, kept = other, []
    for i1, i2, j1, j2 in sorted(keep, key=lambda p: p[2], reverse=True):
        old = label[a[i1][1]:a[i2 - 1][2]] if i2 > i1 else ""
        if j2 > j1:
            st, en = b[j1][1], b[j2 - 1][2]
        else:  # the other transcript has nothing there: insert after its previous token
            st = en = b[j1 - 1][2] if j1 else 0
        kept.insert(0, f"{text[st:en]} → {old}")
        if old and st > 0 and word(text[st - 1]) and word(old[0]):
            old = " " + old
        if old and en < len(text) and word(text[en]) and word(old[-1]):
            old += " "
        text = text[:st] + old + text[en:]
    text = re.sub(r"  +", " ", text).strip()
    # a term the label holds keeps the label's spelling ("Nim bus", "duck DB" differ only in spacing or case)
    surface = {"".join(u[0] for u in a[o1:o2]): label[a[o1][1]:a[o2 - 1][2]] for o1, o2 in occ}
    c = units(text)
    runs = sorted(((i, i + n) for i in range(len(c)) for n in range(1, min(6, len(c) - i) + 1)
                   if "".join(u[0] for u in c[i:i + n]) in surface), key=lambda r: r[0] - r[1])
    used, spans = set(), []
    for i, j in runs:
        if used.isdisjoint(range(i, j)):
            used.update(range(i, j))
            new, st, en = surface["".join(u[0] for u in c[i:j])], c[i][1], c[j - 1][2]
            if text[st:en] != new:
                spans.append((st, en, new))
    for st, en, new in sorted(spans, reverse=True):
        kept.append(f"{text[st:en]} → {new}")
        text = text[:st] + new + text[en:]
    return text, kept


def read_terms(path):
    """terms.py's terms.tsv -> {name: description} for the terms of kind name."""
    out = {}
    for line in Path(path).expanduser().read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            f = line.split("\t")
            if len(f) > 1 and f[1] == "name":
                out[f[0]] = (f[5] if len(f) > 5 else "") or None
    return out


def letters(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def term_re(term):
    """A term in any case, spaces or hyphens between its words optional."""
    words = [w for w in re.split(r"[\s\-]+", term) if w]
    return re.compile(r"(?<![A-Za-z0-9])" + r"[\s\-]*".join(map(re.escape, words)) + r"(?![A-Za-z0-9])", re.I)


def repair(label, old, other, term, names=()):
    """Write `term` over the label's closest spelling of it: a run of 1-4
    Latin words whose letters are 0.6-1.5x as many as the term's and >= 0.7
    alike (difflib ratio) inside a place where the old label and the other
    text differ, or >= 0.85 anywhere. The best ratio wins, then the shorter
    run. A run holding a number or overlapping another of your names is
    left alone.
    Returns the new label, or None."""
    k = letters(term)
    taken = [(m.start(), m.end()) for n in names if letters(n) != k for m in term_re(n).finditer(label)]
    u = units(label)
    diff = set()
    if old and other:
        _, b, places = diff_places(old, other)
        for _, _, j1, j2 in places:
            diff |= {w for w, _, _ in b[j1:j2]}
    best = None
    for i in range(len(u)):
        for n in (1, 2, 3, 4):
            span = u[i:i + n]
            if len(span) < n or any(is_cjk(w[0]) for w, _, _ in span):
                break
            st, en = span[0][1], span[-1][2]
            s = letters(label[st:en])
            if (not 0.6 * len(k) <= len(s) <= 1.5 * len(k) or any(w.isdigit() for w, _, _ in span)
                    or any(a < en and st < b for a, b in taken)):
                continue
            r = difflib.SequenceMatcher(None, s, k).ratio()
            if r >= (0.7 if any(w in diff for w, _, _ in span) else 0.85) and (best is None or (r, -n) > best[0]):
                best = ((r, -n), st, en)
    if best is None:
        return None
    _, st, en = best
    return label[:st] + term + label[en:]


def tokenizer(data, path=None):
    from tokenizers import Tokenizer
    if path:
        return Tokenizer.from_file(str(Path(path).expanduser()))
    p = data / ".qwen3-tokenizer.json"
    if not p.exists():
        urllib.request.urlretrieve(TOKENIZER_URL, p)
    return Tokenizer.from_file(str(p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="prepare.py's --out folder")
    ap.add_argument("--corrections", default="~/.config/megavoice/corrections.tsv")
    ap.add_argument("--vocab", action="append", help="vocabulary: TSV term TAB description, or one term per line "
                    "(default ~/.config/megavoice/vocabulary.tsv and hotwords.txt)")
    ap.add_argument("--speaker", default=SPEAKER, help="who is speaking, for Jev")
    ap.add_argument("--max-mismatch", type=float, default=0.6)
    ap.add_argument("--min-p", type=float, default=0.5)
    ap.add_argument("--distractor-rate", type=float, default=0.3)
    ap.add_argument("--valid", type=float, default=0.05, help="share of days held out for validation")
    ap.add_argument("--workers", type=int, default=12, help="parallel Jev requests")
    ap.add_argument("--keep-p", type=float, help="with --second: keep a flagged label only when every judged "
                    "place is under this P (default --min-p); a fix is still decided at --min-p")
    ap.add_argument("--drop-ids", help="file of segment ids to drop, one per line (a reviewer's rejections)")
    ap.add_argument("--second", help="a second transcript of the segments, JSONL {id, text} (e.g. "
                    "a cloud engine's outputs; rows with an error are ignored): settles Jev's flags")
    ap.add_argument("--relabel", help="another recognizer's transcript of the segments, JSONL {id, text} (e.g. "
                    "the outputs of the recognizer your references come from): it "
                    "becomes the label of every kept segment whose label is at least --relabel-min-latin Latin words, "
                    "fillers stripped and corrections applied; where the two differ on a vocabulary term the label "
                    "had, or the label is all English and the other has Chinese there, the label's words stay")
    ap.add_argument("--relabel-min-latin", type=float, default=0.5,
                    help="Latin words / (Latin words + Han characters) of a label for --relabel to replace it")
    ap.add_argument("--label-fixes", help="the labels' mishearings of your names, TSV mishearing TAB intended, applied "
                    "case-insensitively at word boundaries after --corrections, to labels and --relabel text")
    ap.add_argument("--repair", action="store_true", help="with --relabel: relabel Jev-flagged segments too and "
                    "write the term Jev named into the label, instead of settling them with --second")
    ap.add_argument("--terms", help="terms.py's terms.tsv: its names replace --vocab")
    ap.add_argument("--speakers", help="speakers.py split's output, JSONL {id, class}: keep --speaker-class only")
    ap.add_argument("--speaker-class", default="single", help="single (you alone), multi or unsure")
    ap.add_argument("--runtime-hotwords", help="megavoice's hotwords.txt: --runtime-share of the hotword prompts "
                    "carry exactly this list")
    ap.add_argument("--runtime-share", type=float, default=0.2)
    ap.add_argument("--term-floor", type=int, default=0, help="repeat train rows of a name held by fewer rows")
    ap.add_argument("--term-repeat-max", type=int, default=4, help="most extra copies of one row")
    ap.add_argument("--valid-clips", help="clip names (segments.jsonl `clip`), one per line: these go to valid.jsonl, "
                    "every other clip to train.jsonl, in place of the --valid day hash")
    ap.add_argument("--tokenizer", help="the Qwen3 tokenizer.json (default: downloaded once into DATA at the pinned "
                    "Fun-ASR-Nano revision)")
    a = ap.parse_args()
    data = a.data.expanduser().resolve()
    vocab_files = a.vocab or [p for p in ("~/.config/megavoice/vocabulary.tsv", "~/.config/megavoice/hotwords.txt")
                              if Path(p).expanduser().exists()]
    terms = read_terms(a.terms) if a.terms else read_vocab(vocab_files)
    term_toks = {t: [x for x, _, _ in units(t)] for t in terms}
    rules = read_corrections(a.corrections) if Path(a.corrections).expanduser().exists() else []
    fixes = fix_rules(read_corrections(a.label_fixes)) if a.label_fixes else []
    second = {}
    if a.second:
        for l in open(Path(a.second).expanduser()):
            r = json.loads(l)
            if r.get("error") is None and (r.get("text") or "").strip():
                second[r["id"]] = r["text"]
    segs = [json.loads(l) for l in open(data / "segments.jsonl")]
    hours = lambda rows: round(sum(r["dur_s"] for r in rows) / 3600, 2)
    report, decisions, audit = {"segments": len(segs), "hours": hours(segs), "steps": []}, {}, {}

    def step(name, rows, dropped=0, fixed=0, note=""):
        report["steps"].append({"step": name, "dropped": dropped, "fixed": fixed, "kept": len(rows),
                                "hours_kept": hours(rows), **({"note": note} if note else {})})
        print(f"{name:12s} dropped {dropped:5d}  fixed {fixed:5d}  kept {len(rows):6d}  {hours(rows):6.2f} h  {note}",
              file=sys.stderr)

    rows = []
    for s in segs:
        if s["text"] and s["ref_tokens"]:
            rows.append(s)
        else:
            decisions[s["id"]] = "empty"
    step("empty", rows, dropped=len(segs) - len(rows))

    if a.speakers:
        cls = {}
        for l in open(Path(a.speakers).expanduser()):
            r = json.loads(l); cls[r["id"]] = r["class"]
        kept = []
        for s in rows:
            c = cls.get(s["id"], "unscanned")
            if c == a.speaker_class:
                kept.append(s)
            else:
                decisions[s["id"]] = f"speaker:{c}"
        n = Counter(cls.get(s["id"], "unscanned") for s in rows)
        report["speaker"] = {"file": a.speakers, "class": a.speaker_class, **{k: {"segments": v, "hours": hours(
            [s for s in rows if cls.get(s["id"], "unscanned") == k])} for k, v in n.items()}}
        step("speaker", kept, dropped=len(rows) - len(kept), note=f"keep {a.speaker_class}: " + ", ".join(
            f"{k} {v}" for k, v in sorted(n.items())))
        rows = kept

    kept = []
    for s in rows:
        if s["errors"] / s["ref_tokens"] > a.max_mismatch:
            decisions[s["id"]] = "mismatch"
        else:
            kept.append(s)
    step("mismatch", kept, dropped=len(rows) - len(kept), note=f"errors/label tokens > {a.max_mismatch}")
    rows = kept

    fixed = fixed2 = 0
    for s in rows:
        t = s["text"]
        for src, dst in rules:
            t = t.replace(src, dst)
        fixed += t != s["text"]
        t2 = apply_fixes(t, fixes)
        fixed2 += t2 != t
        if t2 != s["text"]:
            s["label_orig"], s["text"] = s["text"], t2
    step("corrections", rows, fixed=fixed + fixed2, note=f"{len(rules)} rules: {fixed} labels" + (
        f"; label fixes {len(fixes)} rules: {fixed2} labels" if a.label_fixes else ""))

    key = os.environ.get("TYPESAFE_API_KEY")
    if key:
        cache_p = data / "jev.jsonl"
        cache = {}
        if cache_p.exists():
            for l in open(cache_p):
                c = json.loads(l)
                cache[c["sha"]] = c
        sha = lambda s: hashlib.sha256((s["text"] + "\0" + a.speaker + "\0" + ",".join(terms)).encode()).hexdigest()[:16]
        todo = [s for s in rows if sha(s) not in cache]
        print(f"jev: {len(todo)} segments to ask, {len(rows) - len(todo)} cached", file=sys.stderr)
        with open(cache_p, "a") as f, ThreadPoolExecutor(a.workers) as ex:
            for n, (s, ans) in enumerate(zip(todo, ex.map(lambda s: jev_ask(key, s["text"], terms, a.speaker), todo)), 1):
                c = {"sha": sha(s), "id": s["id"], **ans}
                cache[c["sha"]] = c
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
                if n % 500 == 0:
                    f.flush()
                    print(f"jev: {n}/{len(todo)}", file=sys.stderr)
        flagged = []
        for s in rows:
            c = cache[sha(s)]
            s["jev"] = {k: c[k] for k in ("p_error", "term", "p_term")}
            if c["p_error"] >= a.min_p:
                decisions[s["id"]] = f"jev:{c['p_error']:.2f}:{c['term']}"
                flagged.append(s)
        note = f"P >= {a.min_p}, {JEV_MODEL}"
        rescued, fixed = set(), 0
        if second:
            seconds = [s for s in flagged if s["id"] in second]
            sp = data / "second.jsonl"
            cache2 = {}
            if sp.exists():
                for l in open(sp):
                    c = json.loads(l)
                    cache2[c["sha"]] = c
            sha2 = lambda s: hashlib.sha256((s["text"] + "\0" + second[s["id"]] + "\0" + a.speaker + "\0"
                                             + JEV_MODEL).encode()).hexdigest()[:16]
            todo = [s for s in seconds if sha2(s) not in cache2]
            print(f"second: {len(todo)} flagged segments to ask, {len(seconds) - len(todo)} cached", file=sys.stderr)
            with open(sp, "a") as f, ThreadPoolExecutor(a.workers) as ex:
                for s, ans in zip(todo, ex.map(lambda s: second_ask(key, s["text"], second[s["id"]], a.speaker), todo)):
                    c = {"sha": sha2(s), "id": s["id"], "places": ans}
                    cache2[c["sha"]] = c
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
            term_joins = {"".join(term_toks[t]): t for t in terms if term_toks[t]}
            keep_p = a.min_p if a.keep_p is None else a.keep_p
            outcome = Counter()
            for s in seconds:
                label = s["text"]
                verdict, text, n_suspect, edits = consensus(label, second[s["id"]], cache2[sha2(s)]["places"],
                                                            a.min_p, term_joins, s["jev"]["term"], keep_p)
                outcome[verdict] += 1
                la, lb, _ = diff_places(label, second[s["id"]])
                places = [{"label": label[la[i1][1]:la[i2 - 1][2]],
                           "second": second[s["id"]][lb[j1][1]:lb[j2 - 1][2]] if j2 > j1 else "", "p": h["p"]}
                          for h in cache2[sha2(s)]["places"] for i1, i2, j1, j2 in [h["at"]]]
                s["second"] = {"verdict": verdict, "suspect": n_suspect, **({"edits": edits} if edits else {}),
                               "label": label, "text": second[s["id"]], "places": places}
                audit[s["id"]] = s
                decisions[s["id"]] = f"second:{verdict}:{n_suspect}:{decisions[s['id']]}"
                if verdict != "drop":
                    rescued.add(s["id"])
                if verdict == "fix":
                    s.setdefault("label_orig", label)
                    s["text"] = text
                    fixed += 1
            note += (f"; flagged {len(flagged)}: second transcript keep {outcome['keep']}, fix {outcome['fix']}, "
                     f"drop {outcome['drop']}; none {len(flagged) - len(seconds)}")
            report["second"] = {"file": a.second, **outcome, "none": len(flagged) - len(seconds),
                                "hours_rescued": hours([s for s in flagged if s["id"] in rescued])}
        if a.repair and a.relabel:  # relabel, then repair decides a flagged segment
            drop = set()
            note += f"; flagged {len(flagged)} go to relabel and repair"
        else:
            drop = {s["id"] for s in flagged} - rescued
        kept = [s for s in rows if s["id"] not in drop]
        step("jev", kept, dropped=len(drop), fixed=fixed, note=note)
        rows = kept
    else:
        step("jev", rows, note="skipped: no TYPESAFE_API_KEY")

    if a.drop_ids:
        reject = {l.strip() for l in open(Path(a.drop_ids).expanduser()) if l.strip() and not l.startswith("#")}
        kept = [s for s in rows if s["id"] not in reject]
        for s in rows:
            if s["id"] in reject:
                decisions[s["id"]] = "rejected"
        step("rejected", kept, dropped=len(rows) - len(kept), note=f"--drop-ids, {len(reject)} ids")
        rows = kept

    if a.relabel:
        other = {}
        for l in open(Path(a.relabel).expanduser()):
            r = json.loads(l)
            if r.get("error") is None and (r.get("text") or "").strip():
                other[r["id"]] = r["text"]
        term_joins = {"".join(term_toks[t]): t for t in terms if term_toks[t]}
        n = Counter()
        for s in rows:
            if latin_share(s["text"]) < a.relabel_min_latin:
                continue
            n["eligible"] += 1
            t = strip_fillers(other.get(s["id"], ""))
            for src, dst in rules:
                t = t.replace(src, dst)
            t = apply_fixes(t, fixes)
            s["other"] = t
            if not units(t):
                n["no transcript"] += 1
                continue
            text, kept_places = relabel(s["text"], t, term_joins)
            n["terms kept"] += bool(kept_places)
            if text != s["text"]:
                n["relabelled"] += 1
                s.setdefault("label_orig", s["text"])
                s["relabel"] = {"label": s["text"], "other": other[s["id"]], **({"terms": kept_places} if kept_places else {})}
                s["text"] = text
                audit[s["id"]] = s
        report["relabel"] = {"file": a.relabel, "min_latin": a.relabel_min_latin, **n,
                             "hours_relabelled": hours([s for s in rows if "relabel" in s])}
        step("relabel", rows, fixed=n["relabelled"], note=f"Latin share >= {a.relabel_min_latin}: " + ", ".join(
            f"{k} {v}" for k, v in n.items()))

        if key and a.repair:
            out_r, kept = Counter(), []
            for s in rows:
                j = s.get("jev") or {}
                if not (j.get("p_error", 0) >= a.min_p):
                    kept.append(s); continue
                t = j.get("term")
                if t not in terms or j.get("p_term", 0) < a.min_p:
                    out_r["no term named"] += 1; kept.append(s)
                    decisions[s["id"]] = "jev-flag:no-term"; continue
                if term_re(t).search(s["text"]):
                    out_r["term present"] += 1; kept.append(s)
                    decisions[s["id"]] = f"jev-flag:present:{t}"; continue
                new = repair(s["text"], s["relabel"]["label"] if "relabel" in s else s["text"], s.get("other"), t, terms)
                if new is None:
                    out_r["dropped"] += 1
                    decisions[s["id"]] = f"jev-flag:dropped:{t}"
                    continue
                out_r["repaired"] += 1
                s.setdefault("label_orig", s["text"])
                s["repair"] = {"term": t, "before": s["text"], "after": new}
                s["text"] = new
                audit[s["id"]] = s
                decisions[s["id"]] = f"jev-flag:repaired:{t}"
                kept.append(s)
            report["repair"] = dict(out_r)
            step("repair", kept, dropped=len(rows) - len(kept), fixed=out_r["repaired"],
                 note=", ".join(f"{k} {v}" for k, v in out_r.items()))
            rows = kept

    if a.valid_clips:
        valid_clips = {l.strip() for l in open(Path(a.valid_clips).expanduser()) if l.strip()}
        in_valid = lambda s: s["clip"] in valid_clips
    else:
        day_hash = lambda d: int(hashlib.sha256(f"mega-asr-valid-v1:{d}".encode()).hexdigest(), 16) / 2 ** 256
        days = {s["date"] for s in rows}
        valid_days = {d for d in days if day_hash(d) < a.valid} or {min(days, key=day_hash)}
        in_valid = lambda s: s["date"] in valid_days
    tok = tokenizer(data, a.tokenizer)
    names = sorted(terms)
    runtime_hw = [t for t in read_vocab([a.runtime_hotwords])] if a.runtime_hotwords else []
    with_hw = Counter()
    out = {"train": [], "valid": []}
    for s in rows:
        rng = random.Random(s["id"])
        toks = [x for x, _, _ in units(s["text"])]
        present = [t for t in names if has_term(toks, term_toks[t])]
        others = [t for t in names if t not in present]
        if present:
            hw = present + rng.sample(others, min(len(others), rng.randint(0, 3)))
        elif rng.random() < a.distractor_rate:
            hw = rng.sample(others, min(len(others), rng.randint(1, 3)))
        else:
            hw = []
        rng.shuffle(hw)
        if hw and runtime_hw and rng.random() < a.runtime_share:
            hw = runtime_hw
            with_hw["runtime list"] += 1
        with_hw["with terms" if present else "distractors only" if hw else "plain"] += 1
        wav = os.path.relpath(s["wav"], data)
        row = {"key": s["id"], "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"{prompt(hw)}<|startofspeech|>!{wav}<|endofspeech|>"},
            {"role": "assistant", "content": s["text"]}],
            "speech_length": int((s["dur_s"] * 1000 - 25) // 10 + 1),
            "text_length": len(tok.encode(s["text"], add_special_tokens=False).ids)}
        part = "valid" if in_valid(s) else "train"
        out[part].append((row, s))
        decisions[s["id"]] = f"{part}:" + ("hotwords" if hw else "plain") + (
            f":second-{s['second']['verdict']}" if "second" in s else "") + (":relabel" if "relabel" in s else "") + (
            ":repair" if "repair" in s else "")
    step("prompt", rows, note=", ".join(f"{k} {v}" for k, v in with_hw.items()))
    holds = lambda s: [t for t in names if has_term([x for x, _, _ in units(s["text"])], term_toks[t])]
    occ = {part: Counter(t for _, s in items for t in holds(s)) for part, items in out.items()}
    if a.term_floor:
        extra = []
        for row, s in out["train"]:
            rare = [t for t in holds(s) if occ["train"][t] < a.term_floor]
            k = min(a.term_repeat_max, max((-(-a.term_floor // occ["train"][t]) - 1 for t in rare), default=0))
            for i in range(1, k + 1):
                extra.append(({**row, "key": f"{row['key']}#r{i}"}, s))
        out["train"] += extra
        step("floor", rows, note=f"--term-floor {a.term_floor}: {len(extra)} repeated train rows")
    after = Counter(t for _, s in out["train"] for t in holds(s))
    report["terms"] = {t: {"train": occ["train"][t], "train_after_floor": after[t], "valid": occ["valid"][t]}
                       for t in sorted(names, key=lambda t: (-occ["train"][t], t))}
    for part, items in out.items():
        with open(data / f"{part}.jsonl", "w") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r, _ in items))
        report[part] = {"segments": len(items), "hours": hours([s for _, s in items]),
                        "days": len({s["date"] for _, s in items})}
        print(f"{part:12s} {len(items):6d} segments  {report[part]['hours']:6.2f} h  {report[part]['days']} days",
              file=sys.stderr)
    with open(data / "decisions.jsonl", "w") as f:
        f.write("".join(json.dumps({"id": i, "decision": d, **{k: audit[i][k] for k in ("jev", "second", "relabel", "repair")
                                                                 if k in audit.get(i, {})}},
                                   ensure_ascii=False) + "\n" for i, d in decisions.items()))
    report["inputs"] = {"corrections": a.corrections if rules else None, "vocab": vocab_files, "terms": len(terms),
                        "max_mismatch": a.max_mismatch, "min_p": a.min_p, "valid": a.valid, "speaker": a.speaker,
                        "second": a.second, "keep_p": a.keep_p, "drop_ids": a.drop_ids, "relabel": a.relabel,
                        "relabel_min_latin": a.relabel_min_latin, "repair": a.repair, "label_fixes": a.label_fixes, "terms_file": a.terms,
                        "speakers": a.speakers, "speaker_class": a.speaker_class if a.speakers else None,
                        "runtime_hotwords": a.runtime_hotwords, "runtime_share": a.runtime_share if a.runtime_hotwords
                        else None, "term_floor": a.term_floor, "term_repeat_max": a.term_repeat_max,
                        "valid_clips": a.valid_clips, "tokenizer": a.tokenizer}
    (data / "clean-report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
