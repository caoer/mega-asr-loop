#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# ///
"""Your term list, derived from your own labels: DATA/terms.tsv.

  uv run recipes/funasr-nano/terms.py DATA [--vocab F]... [--corrections F] [--label-fixes F] [--min-count 8]

clean.py uses the list to protect your names when another recognizer's text
replaces a label, to build Jev's question, and as the hotword pool of the
training prompts. A hand-typed list misses most of what you actually say, so
the candidates come from the labels in DATA/segments.jsonl, read after
--label-fixes (below) is applied the way clean.py applies it:

  - Latin runs of 1-3 words inside a sentence that holds Chinese ("我用 Nimbus
    Deploy 跑"), --min-count times or more;
  - capitalised words or runs in English sentences, not first in the sentence
    ("ask Orbitly to"), --min-count times or more;
  - every term of --vocab (megavoice's vocabulary.tsv and hotwords.txt), every
    target of --corrections and of --label-fixes, whatever their count.

Spellings that differ only in case, spaces or hyphens are one term ("Nimbus Deploy",
"nimbus deploy"); its spelling is the vocabulary's or a table's target when one
exists, else the most frequent one. --label-fixes (mishearing TAB intended, the
labels' own wrong spellings, as clean.py applies them) adds its mishearings to
the term's variants. Jev (TypeSafe; TYPESAFE_API_KEY) then says, from up to
three sentences that use the term, whether it is a name you need spelled
exactly (kind "name": a product, project, tool, company, model, person or an
acronym for one) or an ordinary word ("word"). Answers are cached in
DATA/terms-jev.jsonl. Without the key every term stays "word" except the
vocabulary's, which are "name".

A mishearing in either table is never a term of its own. Columns: term, kind,
p_name, count (label rows that say it once the label fixes apply), variants (the spellings
seen, then the tables' mishearings), description.
"""
import argparse, json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean import JEV_MODEL, SPEAKER, apply_fixes, fix_rules, jev_post, read_corrections, read_vocab, term_re  # noqa: E402

HAN = re.compile(r"[㐀-鿿]")
WORD = r"[A-Za-z][A-Za-z0-9'.]*[A-Za-z0-9]|[A-Za-z]"
RUN = re.compile(rf"(?<![A-Za-z0-9'\-])((?:{WORD})(?:[ \-](?:{WORD})){{0,2}})(?![A-Za-z0-9'\-])")
CAP = re.compile(rf"(?<=[a-z,;:] )((?:[A-Z][A-Za-z0-9'.]*[A-Za-z0-9]|[A-Z]{{2,}})(?:[ \-](?:[A-Z][A-Za-z0-9]*)){{0,2}})(?![A-Za-z0-9'\-])")


def key(s):
    return re.sub(r"[^a-z0-9㐀-鿿]", "", s.lower())


def ask_kind(api_key, term, examples, description, speaker):
    q = {"n": {"type": "noul", "instructions": {
        "term": term, "examples": examples, **({"description": description} if description else {}),
        "question": "The speaker says `term` in the `examples` sentences. Is `term` a name the speaker needs spelled "
                    "exactly - a product, project, tool, company, model, command or person, or an acronym for one - "
                    "rather than an ordinary English word or a common technical word that every dictionary spells "
                    "the same way?"},
        "criteria": {"true": "A name or acronym with one right spelling (e.g. EasyTier, Cloudflare, SSH, Codex).",
                     "false": "An ordinary word or common technical word (e.g. agent, session, token, review)."}}}
    return jev_post(api_key, {"term": term, "source": speaker}, q)["n"]["noul"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--vocab", action="append", help="default ~/.config/megavoice/vocabulary.tsv and hotwords.txt")
    ap.add_argument("--corrections", default="~/.config/megavoice/corrections.tsv")
    ap.add_argument("--label-fixes", help="the labels' mishearings, TSV mishearing TAB intended")
    ap.add_argument("--min-count", type=int, default=8)
    ap.add_argument("--speaker", default=SPEAKER)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    data = a.data.expanduser().resolve()
    vocab_files = a.vocab or [p for p in ("~/.config/megavoice/vocabulary.tsv", "~/.config/megavoice/hotwords.txt")
                              if Path(p).expanduser().exists()]
    vocab = read_vocab(vocab_files)
    corr = read_corrections(a.corrections) if Path(a.corrections).expanduser().exists() else []
    fixes = read_corrections(a.label_fixes) if a.label_fixes else []

    rules = fix_rules(fixes)
    rows = Counter(); surf = defaultdict(Counter); ex = defaultdict(list); texts = []
    for l in open(data / "segments.jsonl"):
        t = apply_fixes(json.loads(l)["text"], rules)
        texts.append(t)
        found = set()
        if HAN.search(t):
            found |= {m.group(1) for m in RUN.finditer(t)}
        else:
            found |= {m.group(1) for m in CAP.finditer(t)}
        for w in found:
            k = key(w)
            if not k or k == "i":
                continue
            rows[k] += 1; surf[k][w] += 1
            if len(ex[k]) < 3:
                ex[k].append(t[:200])
    fixed = {}  # key -> spelling a table or the vocabulary gives
    for term in list(vocab) + [d for _, d in corr] + [d for _, d in fixes]:
        fixed.setdefault(key(term), term)
    mishear = defaultdict(list)
    for src, dst in corr + fixes:
        if key(src) != key(dst):
            mishear[key(dst)].append(src)
    wrong = {key(s) for v in mishear.values() for s in v} - set(fixed)
    cands = ({k for k, n in rows.items() if n >= a.min_count} - wrong) | set(fixed)
    terms = []
    for k in cands:
        spelling = fixed.get(k) or surf[k].most_common(1)[0][0]
        variants = list(dict.fromkeys([w for w, _ in surf[k].most_common() if w != spelling] + mishear.get(k, [])))
        hits = [t for t in texts if term_re(spelling).search(t)]  # any case, spaces or hyphens
        terms.append({"term": spelling, "count": len(hits), "variants": variants, "examples": ex.get(k) or hits[:3],
                      "description": vocab.get(spelling)})

    api_key = os.environ.get("TYPESAFE_API_KEY")
    cache_p = data / "terms-jev.jsonl"
    cache = {}
    if cache_p.exists():
        for l in open(cache_p):
            c = json.loads(l); cache[c["term"]] = c["p_name"]
    if api_key:
        todo = [t for t in terms if t["term"] not in cache]
        print(f"terms: {len(todo)} to ask Jev, {len(terms) - len(todo)} cached", file=sys.stderr)
        with open(cache_p, "a") as f, ThreadPoolExecutor(a.workers) as pool:
            for t, p in zip(todo, pool.map(lambda t: ask_kind(api_key, t["term"], t["examples"], t["description"],
                                                               a.speaker), todo)):
                cache[t["term"]] = p
                f.write(json.dumps({"term": t["term"], "p_name": p, "model": JEV_MODEL}, ensure_ascii=False) + "\n")
    for t in terms:
        p = cache.get(t["term"])
        t["p_name"] = p
        t["kind"] = ("name" if p >= 0.5 else "word") if p is not None else ("name" if t["term"] in vocab else "word")
    terms.sort(key=lambda t: (t["kind"] != "name", -t["count"], t["term"].lower()))
    with open(data / "terms.tsv", "w") as f:
        f.write("# term\tkind\tp_name\tcount\tvariants\tdescription\n")
        for t in terms:
            f.write("\t".join([t["term"], t["kind"], "" if t["p_name"] is None else f"{t['p_name']:.2f}",
                               str(t["count"]), ", ".join(t["variants"]), t["description"] or ""]) + "\n")
    kinds = Counter(t["kind"] for t in terms)
    print(f"terms: {len(terms)} ({kinds['name']} names, {kinds['word']} words) -> {data / 'terms.tsv'}", file=sys.stderr)


if __name__ == "__main__":
    main()
