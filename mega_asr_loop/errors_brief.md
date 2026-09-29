# Classification brief: what kind of error is each span

Each span is one place where a recognizer's output differs from the reference (what the speaker said), on
normalized text: lower case, no punctuation, no fillers (呃 嗯 um uh), Chinese numerals already turned into digits.
A token is one Chinese character or one whole Latin word. A span shows 【reference ‖ output】 with a few tokens of
context on each side; ∅ means nothing on that side. `auto:` is a mechanical hint: check it, it may be wrong.

Give every span exactly one **class** and one or more **fix routes**.

## Classes

| class | use when |
|---|---|
| `term-known` | a name or term the speaker's lists already hold (the known terms below) and the recognizer still got wrong: `Zephyr` → `zephr`, `Quillbase` → `quill base` |
| `term-unknown` | a name or term not on those lists: a product, person, host, model, file, command, acronym or identifier |
| `en-in-zh` | an ordinary English word or phrase inside Chinese, misrecognized, transliterated (`wiki` → 维基) or turned into another English word; not a named term |
| `homophone` | the same or nearly the same sound, the wrong characters or word: 链接/连接, 在/再, English their/there |
| `mishear` | a substitution that does not sound alike and is not a term: an acoustic confusion, or a different split into other words |
| `dropped-content` | the recognizer left out words that carry meaning: a verb, a noun, a negation, a number, a clause |
| `dropped-disfluency` | the recognizer left out hesitation words, repeats or false starts that were said: 这个 那个 就是 然后, a repeated word, a self-correction's first attempt |
| `extra-repeat` | the recognizer doubled something said once |
| `extra-other` | the recognizer added words that were not said and are not a repeat |
| `number-format` | the same content in another written form: spelled letters (`a b c` vs `abc`), a version or unit written another way, a Latin word split or joined |
| `ref-uncertain` | the reference is marked uncertain at this span (the take's `uncertain:` list), or no voting engine family heard the reference's tokens here (the line's `unconfirmed:`): the recognizer may be right, so the span is not charged to it. An `unconfirmed` span you leave unlabelled is classed `ref-uncertain`; label it when the audio or context says otherwise |
| `other` | none of the above; say why in the note |

Decide by what the span *is*, not by the kind of edit. A term dropped entirely is a term class, because its fix is
the same. A term replaced by Chinese characters that sound like it is a term class, not `homophone`.

## Fix routes

Which kind of change could reach the error. Name one or more, the most promising first.

| route | means |
|---|---|
| `correction` | a rule in the corrections table: the wrong output is a stable string that never means anything else (`quill base` → Quillbase). Not for a mishearing that is also an ordinary phrase the speaker might say |
| `hotword` | biasing the recognizer toward the term with a hotword list or prompt. For real terms and names |
| `context` | giving the recognizer the conversation as context: terms the conversation names, and a homophone chosen by topic |
| `setting` | a recognizer setting: disfluency removal, number conversion, punctuation, the decode window. For dropped disfluencies, repeats and number formats |
| `training` | only training on the speaker's voice could reach it: acoustic mishearings, accent, a systematic homophone with no stable string to correct |
| `none` | reference uncertainty, or nothing plausible reaches it |

## Known terms

$terms

## Output

JSONL, one line per span, in order, exactly the span numbers in the packet, and nothing else:

```
{"n": 3, "class": "term-known", "fix": "correction,hotword", "note": "quill base next to Chinese"}
```

`note` may be empty. Do not skip a span, and do not renumber.
