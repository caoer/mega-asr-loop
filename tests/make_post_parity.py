"""Regenerate tests/fixtures/post/parity.jsonl with megavoice's own corrections matcher.

  python tests/make_post_parity.py /path/to/mega-asr        (needs Go)

It copies mega-asr's internal/post/corrections.go and post.go into a scratch Go module, applies
tests/fixtures/post/corrections.tsv to every input below, and writes one {"text", "want"} line per input. The
table's terms and names are fictional.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures" / "post"
INPUTS = [
    "orbit lee 的延迟很低", "Orbit Lee is fast", "ORBIT LEE", "xorbit lee", "orbit leex", "orbit lee_2", "用orbit lee的",
    "nimble us pro 发布了", "nimble us", "Nimble Us", "the nimble usher",
    "QUASAR ready", "quasar ready", "Quasar",
    "the feather is wrong", "这个feather很好", "feather 很好", "很好 feather", "feather", "你好　feather", "feather 你好",
    "我们的 fair agent 上线", "fair agent works", "陈雅丽说", "陈雅丽",
    "k nine board", "the k nine", "canine", "k nineteen",
    "v2 版本", "v22", "av2", "v2的", "用v2",
    "Quill Base", "quill base", "QUILL BASE", "Quill base",
    "c++ code", "c++20", "xc++", ".net core", "dotnet", "a.net", "it's fine", "It's fine", "its",
    "lumen s 很亮", "lumen show", "mishearing here", "Mishearing",
    "", "   ", "orbit lee orbit lee", "orbit\tlee", "zh:feather",
]
MAIN = """package main

import (
\t"bufio"
\t"encoding/json"
\t"fmt"
\t"os"

\t"postparity/post"
)

func main() {
\tf, err := os.Open(os.Args[1])
\tif err != nil {
\t\tpanic(err)
\t}
\tc, err := post.ParseCorrections(f)
\tif err != nil {
\t\tpanic(err)
\t}
\tsc := bufio.NewScanner(os.Stdin)
\tfor sc.Scan() {
\t\tvar s string
\t\tif err := json.Unmarshal(sc.Bytes(), &s); err != nil {
\t\t\tpanic(err)
\t\t}
\t\tb, _ := json.Marshal(map[string]string{"text": s, "want": c.Apply(s)})
\t\tfmt.Println(string(b))
\t}
}
"""


def main():
    mega = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "post").mkdir()
        for f in ("corrections.go", "post.go"):
            shutil.copy(mega / "internal" / "post" / f, d / "post" / f)
        (d / "go.mod").write_text("module postparity\n\ngo 1.22\n")
        (d / "main.go").write_text(MAIN)
        stdin = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in INPUTS)
        out = subprocess.run(["go", "run", ".", str(FIX / "corrections.tsv")], cwd=d, input=stdin, text=True,
                             capture_output=True, check=True).stdout
    rows = [json.loads(x) for x in out.splitlines()]
    assert [r["text"] for r in rows] == INPUTS
    (FIX / "parity.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"wrote {FIX / 'parity.jsonl'}: {len(rows)} rows, {sum(r['text'] != r['want'] for r in rows)} changed")


if __name__ == "__main__":
    main()
