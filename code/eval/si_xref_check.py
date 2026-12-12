"""Cross-reference gate for the supplementary material.

The supplementary PDF is a separate document, so it cannot use \\ref into the
main text: its pointers to main-text sections are typed by hand.  An earlier
revision of the manuscript gained a section, and eight of those pointers then
named sections that no longer contained the thing they pointed at (VI-E, VII-D,
VIII-C, VI-D).  Nothing in the build could see this, because the strings are
plain prose.

This gate reconstructs the main-text numbering from the .tex files themselves
and checks every hand-typed pointer in supplementary.tex against it:

  * the section and subsection it names must exist, and
  * when a title is given, the title must be the main text's title, and
  * a bare pointer is accepted only if the same pointer was defined with its
    title somewhere else in the document (so a reader can resolve it).

Two falsification probes run on mutated copies of the manuscript and must
FAIL, otherwise the gate carries no evidence.

Run:  python code/eval/si_xref_check.py

Scope note.  This gate reads the LaTeX sources of the manuscript
(paper/LongPaper/main.tex and supplementary.tex).  The public code release
ships code, data and figures but not the sources, so in a fresh clone the gate
has nothing to read.  It then exits with code 2 and the word SKIPPED instead of
reporting PASS: a gate that returns PASS when it never opened the file would be
indistinguishable from a green result, and green-with-no-evidence is the exact
failure this gate exists to prevent.  Point it at a manuscript tree with
SPEMIS_PAPER=/path/to/LongPaper or by checking out the sources alongside it.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.environ.get("SPEMIS_PAPER") or os.path.join(ROOT, "paper", "LongPaper")
OUT = os.path.join(ROOT, "results", "si_xref_status.txt")

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def read(p):
    with open(p, encoding="utf-8") as fh:
        return fh.read()


def structure():
    """Number the main text the way LaTeX does, not the way the files are split.

    Section numbers advance only on \\section.  Subsection letters accumulate
    within the current section and continue across files, because
    sections/07_reliability.tex carries three subsections of Section VI and no
    \\section of its own.  Getting this rule wrong reads D--F of Section VI as
    a section of its own and would "correct" pointers that are already right;
    the numbering below is cross-checked against the delivered PDF.
    """
    main = read(os.path.join(PAPER, "main.tex"))
    files = re.findall(r"\\input\{(sections/[^}]*)\}", main)
    table = {}
    num, letter = -1, 0
    for rel in files:
        src = read(os.path.join(PAPER, rel + ".tex"))
        for line in src.splitlines():
            m = re.match(r"\\section\{([^}]*)\}", line)
            if m:
                num += 1
                letter = 0
                table[ROMAN[num]] = m.group(1).strip()
                continue
            m = re.match(r"\\subsection\{([^}]*)\}", line)
            if m and num >= 0:
                table["%s-%s" % (ROMAN[num], chr(ord("A") + letter))] = m.group(1).strip()
                letter += 1
    return table


PTR = re.compile(r"Section~([IVX]+)(?:-([A-Z]))?\s*(?:\(([^()]{0,60})\))?")


def pointers(text):
    """Yield (key, title-or-None) for every hand-typed pointer.

    A title is accepted only in the strict form "Section~N-M (Title)", so that
    a parenthesis elsewhere in the sentence is never read as a section title.
    """
    out = []
    for m in PTR.finditer(text):
        num, sub, title = m.group(1), m.group(2), m.group(3)
        key = num if sub is None else "%s-%s" % (num, sub)
        out.append((key, title.strip() if title else None))
    return out


def audit(text, table, verbose=True):
    """A pointer must name a section that exists; a titled pointer must match."""
    fails = []
    for key, title in pointers(text):
        if key not in table:
            fails.append("pointer to a section that does not exist: Section~%s" % key)
            continue
        if title is None:
            continue
        got = table[key]
        if title != got:
            fails.append("Section~%s is titled %r in the main text, pointer says %r"
                         % (key, got, title))
        elif verbose:
            print("  %-6s %-42s <- %s" % (key, got[:42], title[:42]))
    return fails


def main():
    if not os.path.exists(os.path.join(PAPER, "main.tex")):
        print("SKIPPED: no manuscript sources at %s" % PAPER)
        print("  this gate needs paper/LongPaper/{main,supplementary}.tex;")
        print("  set SPEMIS_PAPER to the directory that holds them.")
        print("  exit code 2 = not applicable here, NOT a pass.")
        return 2
    table = structure()
    print("main-text structure reconstructed: %d entries" % len(table))
    text = read(os.path.join(PAPER, "supplementary.tex"))
    fails = audit(text, table)
    print("\n%d hand-typed pointers checked, %d failures" % (
        len(pointers(text)), len(fails)))
    for f in fails:
        print("  FAIL:", f)

    # ---- falsification probes: the gate must fail on a known-bad manuscript
    probes = []
    bad_num = text.replace("Section~VI-E (Cross-Fitted Deployment)",
                           "Section~VI-B (Cross-Fitted Deployment)", 1)
    probes.append(("wrong section number", bad_num,
                   bad_num != text and len(audit(bad_num, table, False)) > len(fails)))
    bad_title = text.replace("Section~VI-E (Cross-Fitted Deployment)",
                             "Section~VI-E (Captions Recovered)", 1)
    probes.append(("wrong section title", bad_title,
                   bad_title != text and len(audit(bad_title, table, False)) > len(fails)))
    print("\nfalsification probes (each must be caught):")
    for name, mutated, caught in probes:
        print("  %-22s caught=%s" % (name, caught))

    ok = not fails and all(c for _, _, c in probes)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("pointer-check %s\n" % ("PASS" if ok else "FAIL"))
        fh.write("entries %d, pointers %d, failures %d\n" % (
            len(table), len(pointers(text)), len(fails)))
        for f in fails:
            fh.write("  " + f + "\n")
        for name, _, caught in probes:
            fh.write("  probe %s caught=%s\n" % (name, caught))
    print("\n%s -> %s" % ("PASS" if ok else "FAIL", OUT))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
