"""Regenerate tests/fixtures/join/joins.jsonl from mega-asr's own `session.Join` and `asr.CJK`.

    python tests/make_join_fixture.py <mega-asr checkout>

Writes a throwaway Go program into the checkout (cmd/joinfixture-tmp, removed afterwards) that reads the cases below
and prints, per case, the parts and megavoice's join, then one row with every code point range asr.CJK accepts and
one with every rune unicode.IsSpace accepts. tests/test_segment.py pins mega_asr_loop/join.py to the file.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "join" / "joins.jsonl"
CASES = [
    ["你好", "世界"],
    ["hello", "world"],
    ["你好", "world"],
    ["hello", "世界"],
    ["开会时间 3", "点半"],
    ["version 3", "2 builds"],
    ["  spaced  ", "\tout\n"],
    ["", "a", "   ", "b", ""],
    [],
    ["\u3000全角空格\u3000", "x"],
    ["句号。", "next"],
    ["end,", "start"],
    ["ＡＢＣ", "abc"],
    ["カタカナ", "ひらがな", "한국어"],
    ["ラーメン・", "x"],
    ["x", "・y"],
    ["ー", "a"],
    ["々", "a"],
    ["𠀀", "b"],
    ["⺀", "c"],
    ["emoji 🙂", "ok"],
    ["Nimbus", "上线了", "OK"],
    ["a\u00a0", "\u2003b"],
    ["a\u200b", "b"],
    ["a\x1c", "b"],
]
GO = r'''package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"unicode"

	"MODULE/internal/asr"
	"MODULE/internal/session"
)

func ranges(ok func(rune) bool) [][2]int {
	var out [][2]int
	for r := rune(0); r <= unicode.MaxRune; r++ {
		if !ok(r) {
			continue
		}
		if n := len(out); n > 0 && out[n-1][1] == int(r)-1 {
			out[n-1][1] = int(r)
		} else {
			out = append(out, [2]int{int(r), int(r)})
		}
	}
	return out
}

func main() {
	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	for sc.Scan() {
		var parts []string
		if err := json.Unmarshal(sc.Bytes(), &parts); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		enc.Encode(map[string]any{"parts": parts, "join": session.Join(parts)})
	}
	enc.Encode(map[string]any{"cjk_ranges": ranges(asr.CJK)})
	enc.Encode(map[string]any{"space_ranges": ranges(unicode.IsSpace)})
}
'''


def main(repo):
    repo = Path(repo).resolve()
    d = repo / "cmd" / "joinfixture-tmp"
    d.mkdir()
    try:
        module = re.search(r"^module\s+(\S+)", (repo / "go.mod").read_text(), re.M).group(1)
        (d / "main.go").write_text(GO.replace("MODULE", module))
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                             check=True).stdout.strip()
        stdin = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in CASES)
        out = subprocess.run(["go", "run", "./cmd/joinfixture-tmp"], cwd=repo, input=stdin, capture_output=True,
                             text=True, check=True).stdout
    finally:
        shutil.rmtree(d)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps({"generated_by": "tests/make_join_fixture.py", "mega_asr": sha}) + "\n" + out,
                       encoding="utf-8")
    print(f"{FIXTURE}: {len(CASES)} joins from mega-asr {sha}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
