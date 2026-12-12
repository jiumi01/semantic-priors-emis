r"""Word budget for the manuscript, and a guard that compression may not delete numbers.

Why this exists
---------------
A review asked for a 5--8% cut of the prose.  That request has no meaning until
the denominator is fixed: the earlier round quoted "10,008 words" from an
undocumented count, while a count over prose only gives a different number.
Two rounds of compression were then argued against a denominator nobody could
reproduce.  This script fixes one protocol, prints it, and stores a baseline.

The second job is the one that matters after a cut.  Compression is allowed to
*move* a number -- into the supplementary material, into a table note -- but the
guard fails if any token loses an occurrence.  Removing a duplicate is therefore
a deliberate act rather than a side effect: it happens only under `--write`, and
every rebuild records what it removed, with the reason, in DROPS.  A cut that
removes a number without such an entry cannot pass.

Protocol (word count)
---------------------
  sources      sections/*.tex except 11_bib.tex, plus supplementary.tex
  removed      table / figure / equation / align environments, \caption{...},
               \begin{...}\end{...} scaffolding, macro names and their braced
               arguments, comments, and every $...$ group (one token)
  counted      runs of [A-Za-z][A-Za-z'-]*
  reported     per file, main total, supplementary total, and their sum

Usage
-----
  python code/eval/word_budget.py                 # measure, print, write current
  python code/eval/word_budget.py --write         # rebuild the baseline, recording
                                                  # every number that loses an
                                                  # occurrence (append-only log)
  python code/eval/word_budget.py --check         # strict: any lost occurrence fails
  python code/eval/word_budget.py --target 5      # also report the target band

Exit codes: 0 = within protocol, 1 = a number the paper reports now survives
nowhere, 2 = no baseline to compare against.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(CODE)
PAPER = os.environ.get("SPEMIS_PAPER") or os.path.join(ROOT, "paper", "LongPaper")
BASE = os.path.join(ROOT, "results", "word_budget_baseline.json")
CUR = os.path.join(ROOT, "results", "word_budget.json")
DROPS = os.path.join(ROOT, "results", "word_budget_drops.json")

NUM = re.compile(r"\d+(?:\.\d+)?")


def sources():
    secs = sorted(glob.glob(os.path.join(PAPER, "sections", "*.tex")))
    main = [p for p in secs if not os.path.basename(p).startswith("11_")]
    supp = [os.path.join(PAPER, "supplementary.tex")]
    supp = [p for p in supp if os.path.exists(p)]
    return main, supp


def strip_environments(t):
    for env in ("table", "figure", "equation", "align", "eqnarray"):
        t = re.sub(r"\\begin\{%s\*?\}.*?\\end\{%s\*?\}" % (env, env), " ", t,
                   flags=re.S)
    t = re.sub(r"\\caption\{.*?\}\s*\n", " ", t, flags=re.S)
    t = re.sub(r"(?<!\\)%[^\n]*", "", t)
    return t


def prose_words(t):
    t = strip_environments(t)
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", t)
    return len(re.findall(r"[A-Za-z][A-Za-z'\-]*", t))


def numbers(t):
    """Normalised numeric literals over the full source, tables included."""
    t = re.sub(r"(?<!\\)%[^\n]*", "", t)
    t = t.replace("\\%", "%").replace("{,}", ",").replace("\\,", "")
    return Counter(NUM.findall(t))


def measure():
    main, supp = sources()
    per, tot_main = {}, 0
    for p in main:
        n = prose_words(open(p, encoding="utf-8").read())
        per[os.path.basename(p)] = n
        tot_main += n
    tot_supp = sum(prose_words(open(p, encoding="utf-8").read()) for p in supp)
    nums = Counter()
    for p in main + supp:
        nums.update(numbers(open(p, encoding="utf-8").read()))
    return dict(protocol="prose in sections/*.tex (no 11_bib) + supplementary; "
                         "tables, figures, equations, captions and $...$ excluded",
                per_file=per, main=tot_main, supp=tot_supp,
                total=tot_main + tot_supp, numbers=dict(sorted(nums.items())))


def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="store as the baseline")
    ap.add_argument("--check", action="store_true", help="compare with the baseline")
    ap.add_argument("--target", type=float, default=None,
                    help="report the word band for this percentage cut")
    ap.add_argument("--reason", default="",
                    help="why this rebuild removes numbers; stored in the record")
    a = ap.parse_args()

    if not os.path.isdir(os.path.join(PAPER, "sections")):
        print("SKIPPED: no manuscript sources at %s (set SPEMIS_PAPER)" % PAPER)
        return 2
    m = measure()
    print(m["protocol"])
    for k, v in m["per_file"].items():
        print("  %-24s %5d" % (k, v))
    print("  %-24s %5d" % ("MAIN prose", m["main"]))
    print("  %-24s %5d" % ("SUPP prose", m["supp"]))
    print("  %-24s %5d  (%d distinct numeric tokens)"
          % ("TOTAL", m["total"], len(m["numbers"])))
    if a.target:
        lo, hi = a.target, a.target * 1.6
        print("  a %.1f%% cut means %d--%d words: target %d--%d for MAIN"
              % (a.target, round(m["main"] * lo / 100), round(m["main"] * hi / 100),
                 m["main"] - round(m["main"] * hi / 100),
                 m["main"] - round(m["main"] * lo / 100)))
    with open(CUR, "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=2)

    if a.write:
        # A rebuild is the only route by which a token may lose an occurrence,
        # so the rebuild has to say what it removed.  The record is append-only:
        # DROPS keeps every rebuild, not only the last, so a later reader can
        # see the whole history of prose cuts rather than the current state.
        if os.path.exists(BASE):
            old = json.load(open(BASE, encoding="utf-8"))
            lost = {k: v for k, v in old["numbers"].items()
                    if m["numbers"].get(k, 0) < v}
            if lost:
                hist = []
                if os.path.exists(DROPS):
                    hist = json.load(open(DROPS, encoding="utf-8"))
                hist.append(dict(
                    when=datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                    reason=a.reason,
                    main_before=old["main"], main_after=m["main"],
                    removed={k: [was, m["numbers"].get(k, 0)]
                             for k, was in sorted(lost.items())}))
                with open(DROPS, "w", encoding="utf-8") as fh:
                    json.dump(hist, fh, indent=2)
                print("%d token(s) lost occurrences in this rebuild; recorded in %s"
                      % (len(lost), os.path.basename(DROPS)))
                for k, was in sorted(lost.items()):
                    print("  %-10s %d -> %d" % (k, was, m["numbers"].get(k, 0)))
        with open(BASE, "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=2)
        print("baseline written ->", BASE)
        return 0

    if a.check:
        if not os.path.exists(BASE):
            print("no baseline at", BASE)
            return 2
        b = json.load(open(BASE, encoding="utf-8"))
        lost = {k: (b["numbers"][k], m["numbers"].get(k, 0))
                for k in b["numbers"] if m["numbers"].get(k, 0) < b["numbers"][k]}
        dm = m["main"] - b["main"]
        print("\nword delta, main prose: %+d (%+.1f%%)"
              % (dm, 100.0 * dm / b["main"]))
        if lost:
            gone = {k: v for k, v in lost.items() if v[1] == 0}
            print("%d numeric tokens lost occurrences (%d vanished, %d thinned):"
                  % (len(lost), len(gone), len(lost) - len(gone)))
            for k, (was, now) in sorted(lost.items())[:40]:
                print("  %-10s was %d now %d" % (k, was, now))
            print("FAIL: a number may lose an occurrence only through --write,"
                  " which records it; relocate the number or defer the cut")
            return 1
        print("PASS: every numeric token present in the baseline survives")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
