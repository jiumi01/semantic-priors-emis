"""Final submission audit: the claim and structure layer.

The numeric layer is covered by presubmission_audit.py, which recomputes every
value from the run records. This script checks the layer above it: whether the
abstract, the discussion and the conclusion repeat the body without drift,
whether every float is wired to a label and a reference, whether any banned
claim shape survives in the text, and how much of the discussion is a verbatim
restatement of the results.

Three outcomes: PASS, REVIEW (a hit that needs a human reading, e.g. the word
"equivalent" inside a denial) and FAIL (a structural or numeric defect).
"""

import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.path.join(ROOT, "paper", "LongPaper")
SECT = os.path.join(PAPER, "sections")

rows = []


def check(name, ok, detail=""):
    rows.append(("PASS" if ok else "FAIL", name, detail))


def review(name, hits):
    rows.append(("REVIEW" if hits else "PASS", name, "; ".join(hits)))


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


main = read(os.path.join(PAPER, "main.tex"))
secs = {n: read(os.path.join(SECT, n)) for n in sorted(os.listdir(SECT)) if n.endswith(".tex")}
body = "\n".join(secs.values())
si = read(os.path.join(PAPER, "supplementary.tex"))
alltex = main + "\n" + body

abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main, re.S).group(1)
concl = secs["10_conclusion.tex"]
disc = secs["09_discussion.tex"]

# ---------- A. abstract against body ----------
# The abstract is organised as three findings: source, deployment, boundary.
# The cross-decoder replication stays; the jump-free numbers are SI-only and
# must not creep back into the abstract.
for token in ["0.0666", "0.0623", "6.4\\%", "16\\%", "10.5\\%", "7.0\\%", "7.2\\%"]:
    check("abstract carries %s" % token, token in abstract)
check("abstract does not claim the independence-based 30% bound", "30\\%" not in abstract)
check("abstract carries the fixed-checkpoint recovery range",
      "76--79\\% of the sentence penalty" in abstract)
check("abstract carries the retraining share", "68\\% of the oracle gain" in abstract)
check("abstract bounds the contrast by the band",
      "a contrast beyond the training band" in abstract)
check("abstract says every run", "every run" in abstract)
check("abstract says half", "half" in abstract)
check("abstract says indistinguishable", "indistinguishable" in abstract)
check("abstract drops the seed-0 read", "1.3\\%" not in abstract)
check("abstract avoids math", "lambda" not in abstract and "sixteenth of a wavelength" in abstract)
for token in ["9.4\\%", "12.0\\%", "44\\%"]:
    check("abstract leaves %s to the SI" % token, token not in abstract)

words = len(re.sub(r"\\[a-zA-Z]+|[{}$\\]", " ", abstract).split())
check("abstract <= 250 words", words <= 250, "%d words" % words)

# ---------- B. conclusion against body ----------
for token in ["0.0666", "0.0623", "7.0\\%", "7.2\\%", "6.4\\%", "6.9\\%", "2.6 points"]:
    check("conclusion carries %s" % token, token in concl)
check("conclusion says indistinguishable", "indistinguishable" in concl)
check("conclusion says predictor-clustered retention bound",
      "predictor-clustered bound limits any retention to about 13\\%" in concl)
check("conclusion does not claim the independence-based 30% bound", "30\\%" not in concl)
# the support factor is derived from the ladder, not asserted as a phrase
_r16 = 0.0675 / 0.0199
check("conclusion support factor matches the ladder",
      ("%.1f-fold" % _r16) in concl and "factor of four" not in concl,
      "%.2f" % _r16)
check("conclusion says half", "half" in concl)

cnums = set(re.findall(r"0\.\d{3,4}", concl))
missing = sorted(v for v in cnums if v not in body)
check("conclusion numbers all appear in body", not missing, ",".join(missing))

# ---------- B2. shape-fidelity arm, recomputed from the per-seed record ----------
_rep_path = os.path.join(ROOT, "results", "repair_r6_summary.json")
_rep_rows = json.load(open(_rep_path, encoding="utf-8")) if os.path.exists(_rep_path) else []
_repv = [r["rep"] for r in _rep_rows]
_conv = [r["con"] for r in _rep_rows]
_txtv = [r["txt"] for r in _rep_rows]
if _rep_rows:
    _rep_mean = statistics.mean(_repv)
    _rep_pop = statistics.pstdev(_repv)
    _rep_sd = statistics.stdev(_repv)
    _gain = statistics.mean([(1 - a / b) * 100 for a, b in zip(_repv, _conv)])
    _oracle = statistics.mean([(1 - a / b) * 100 for a, b in zip(_txtv, _conv)])
    _share = _gain / _oracle * 100
    check("repair arm: printed mean is the archive mean",
          abs(round(_rep_mean, 4) - 0.0637) < 5e-5, "%.6f" % _rep_mean)
    check("repair arm: printed +- is the population sd, not the sample sd",
          "0.0637 $\\pm$ 0.0013" in body and
          abs(round(_rep_pop, 4) - 0.0013) < 5e-5 and
          abs(round(_rep_sd, 4) - 0.0013) > 5e-5,
          "pop %.6f, sample %.6f" % (_rep_pop, _rep_sd))
    check("repair arm: gain 4.3% is the archive gain",
          abs(round(_gain, 1) - 4.3) < 0.05 and "4.3\\%" in body,
          "%.3f" % _gain)
    check("repair arm: oracle share 68%",
          abs(round(_share) - 68) < 1 and "68\\%" in body, "%.2f" % _share)
    check("repair arm: five primary contrasts declared in the rule and the report",
          "five primary contrasts" in body and "five-contrast" in body)
    check("repair arm: SI repeats the mean and the gain",
          "0.0637" in si and "4.3\\%" in si)
    check("repair arm: scene counts 797 and 3490 in the body",
          "797" in body and "3490" in body)
else:
    check("repair arm: per-seed record present", False, _rep_path)

# ---------- B3. wording fixes from the pre-submission review ----------
_fig4 = read(os.path.join(ROOT, "code", "figs", "make_fig4_v2.py"))
check("abstract quotes the one-sided 13% bound with the two-sided 16%",
      "13\\% (one-sided 95\\% bound; two-sided 16\\%)" in abstract)
check("Section VI-E gives 13% one-sided and 16% two-sided",
      "bound any retention at about 13\\% on the one-sided 95\\% bound" in secs["07_reliability.tex"])
check("discussion and conclusion repeat the 13% bound",
      "about 13\\% on the one-sided 95\\% bound" in disc and
      "limits any retention to about 13\\%" in concl)
check("Section VII-D compares the vocabulary with lambda/16",
      "more than ten times coarser than the $\\lambda/16$ cell" in secs["08_generalization.tex"])
check("residual is attributed to count, contrast and location",
      "count, contrast-band and location slots" in body and
      "count on the 102 scenes" in secs["07_reliability.tex"])
check("data availability scopes the checkpoints to the primary runs",
      "twenty-four checkpoints of the primary runs" in main)
check("environment is stated with the cost measurement",
      "RTX 3080 Ti" in body and "CUDA 12.6" in body)
check("Figure 6 source labels the axis and the colour bar",
      "Test complex" in _fig4 and 'set_ylabel(r"$|\\chi|$"' in _fig4)
check("secondary contrasts are declared exploratory",
      "are exploratory and carry no family correction" in disc)

# ---------- B4. fixes from the full-dimensional pre-submission audit ----------
# P1-01: the reference arm of every comparison has to be defined, and the
# definition has to say that it is a per-run constant, not a free parameter.
check("Section III-B defines the constant condition",
      "called the constant condition throughout" in secs["03_framework.tex"] and
      "per-run constant computed by the adapters from zero input" in secs["03_framework.tex"])
check("Table III note says the constant condition is the zero embedding",
      "zero embedding passed through the adapters" in secs["05_attribution.tex"])
check("the first mention of the reference points at its definition",
      "the zero-input reference defined in Section~\\ref{sec:framework}" in secs["01_intro.tex"])
# P2: an absolute blank claim is weakened to the claim the study supports.
check("abstract does not claim the question is untouched",
      "have not been examined separately" in abstract and "remain unexamined" not in abstract)
check("abstract names the unit of the clustered bound",
      "three-predictor clustered resampling" in abstract)
# P2: the Kramers-Kronig sentence may not claim that n<1 needs an active medium.
check("discussion states the low-index condition as dispersive",
      "realisable only if it is dispersive" in disc and
      "active or resonant" not in body + si)
# P2: the closing pointer has to name the extensions it points at.
check("conclusion lists the three extensions it points to",
      "lists the extensions that would change that assessment" in concl and
      "names the three tests" not in body)
# P2: the pairing of a seed-level pair has to be stated.
check("Section IV-C states what a seed-level pair shares",
      "share the initial weights and the data order" in secs["04_protocol.tex"])
# P2: no undated pre-registration claim survives in the manuscript.
check("the pre-analysis wording is the design wording",
      "declared before the attribution" not in body + si and
      "fixed when the attribution design was set" in body)
# P2: the adjustment file is named with the path it is shipped under.
check("the Holm file is named with its released path",
      "results/holm\\_adjusted\\_results.csv" in secs["04_protocol.tex"])
# P2: one word, one meaning: a single checkpoint is a seed-0 checkpoint.
check("a single checkpoint is not called a backbone",
      "the backbone row" not in body and "its own backbone" not in body and
      "seed-0 checkpoint" in body)
# P3: the figure that quotes its start value has to show it.
check("the adaptation curve axis includes its start value",
      "set_ylim(bottom=0.065" in read(os.path.join(ROOT, "code", "figs", "make_fig5_training.py")))
# P3: pointer, rounding, descriptive label and SI list.
check("SI S-XX points at the predicted-sentence subsection",
      "predicted-sentence error of Section~VI-D" in si)
check("SI table rounds the gain spread like the main text",
      "6.36\\%\\pm2.16" in si and "6.36\\%\\pm2.15" not in si)
check("SI marks the multiset contrast descriptive",
      "that contrast is descriptive and lies outside the five-contrast primary family" in si)
check("SI front list covers the later analyses",
      "sign, closed-form, Fresnel, multiset and shape-fidelity analyses" in si)
check("no section number is hardcoded in the main text",
      "Section~IV-C" not in body and "Section~IV-C" not in main)
check("the back-projection scale is fixed on the training pool",
      "fixed once on the training pool" in body)
check("the half-cell offset is stated for what it does",
      "keeps no receiver coincident with a source" in body)
check("AI use is disclosed",
      "Use of AI Tools" in main)

# ---------- C. labels, refs, floats, citations ----------
labels = set(re.findall(r"\\label\{([^}]+)\}", alltex))
refs = set(re.findall(r"\\ref\{([^}]+)\}", alltex))
check("every ref has a label", refs <= labels, ",".join(sorted(refs - labels)))
fl = {l for l in labels if l.startswith(("fig:", "tab:"))}
check("every float is referenced", fl <= refs, ",".join(sorted(fl - refs)))

check("figure count 6", len(re.findall(r"\\begin\{figure\*?\}", body)) == 6,
      str(len(re.findall(r"\\begin\{figure\*?\}", body))))
# The sign of Im(chi) is a measured fact, not a stated convention.  Two readings
# were retracted: the mean-field-magnitude probe (a smaller mean field is not
# absorption) and the power-probe flag that named a positive reading inward.  The
# implemented kernel satisfies (lap + k0^2)G = +delta, so the solved equation is
# (lap + k0^2)E = k0^2 chi E, the medium has permittivity 1 - chi, and the
# released negative imaginary contrast absorbs.  These guards keep that reading.
for bad in ["negative imaginary contrast is the loss term",
            "carries the loss and a real-only metric",
            "interior field from 0.0554",
            "loss_is_positive_im",
            "weakly active",
            "loss-tangent slot",
            "Positive imaginary contrast absorbs"]:
    check("the retracted sign claim is absent: %s" % bad[:28], bad not in body + si)
for good in ["+0.329", "0.171", "1-\\chi", "8.1\\%", "6.4\\%"]:
    check("the sign probe reports %s" % good, good in body)
check("table count 7", len(re.findall(r"\\begin\{table\*?\}", body)) == 7,
      str(len(re.findall(r"\\begin\{table\*?\}", body))))

cite_keys = set()
for m in re.finditer(r"\\cite\{([^}]+)\}", alltex):
    cite_keys |= {k.strip() for k in m.group(1).split(",")}
bib = read(os.path.join(SECT, "11_bib.tex"))
bib_keys = set(re.findall(r"\\bibitem\{([^}]+)\}", bib))
check("all cites defined", cite_keys <= bib_keys, ",".join(sorted(cite_keys - bib_keys)))
check("no unused bibitem", bib_keys <= cite_keys, ",".join(sorted(bib_keys - cite_keys)))
# Structural form of the count assertion: the declared thebibliography width
# must match the number of bibitems, and the list must not silently shrink.
# A hard-coded "29" would go stale on the first added reference (class-level
# gate rather than instance-level).
_declared = re.search(r"\\begin\{thebibliography\}\{(\d+)\}", bib)
check("thebibliography declares its width", _declared is not None,
      "no thebibliography width argument")
check("reference count matches declared width",
      _declared is not None and len(bib_keys) == int(_declared.group(1)),
      "%d items, %s declared" % (len(bib_keys), _declared.group(1) if _declared else "?"))
check("reference count >= 29", len(bib_keys) >= 29, str(len(bib_keys)))

# ---------- D. banned claim shapes (human reading required) ----------
banned = [
    (r"\bequivalent\b", "equivalent"),
    (r"\buniversal(ly)?\b", "universal"),
    (r"\bprove[sd]?\b|\bproof that\b", "prove"),
    (r"\bcausal(ly)?\b", "causal"),
    (r"\balways\b", "always"),
    (r"\bnever\b", "never"),
    (r"architecture[- ]independent", "architecture-independent"),
    (r"catastrophic forgetting", "catastrophic forgetting"),
    (r"\bguarantee[sd]?\b", "guarantee"),
    (r"\bstate[- ]of[- ]the[- ]art\b", "state-of-the-art"),
]
for pat, name in banned:
    hits = []
    for m in re.finditer(pat, alltex, re.I):
        s = max(0, m.start() - 60)
        hits.append(alltex[s:m.end() + 60].replace("\n", " "))
    review("claim word: %s" % name, hits)

# ---------- E. discussion vs results overlap ----------
def sentences(t):
    t = re.sub(r"\\(cite|ref|label)\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", t)
    t = re.sub(r"[{}$\\]", " ", t)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.split()) >= 8]


ds = sentences(disc)
rs = sentences("\n".join(secs[k] for k in secs if k[:2] in ("05", "06", "07", "08")))
dup = [s for s in ds if s in set(rs)]
check("discussion verbatim overlap", len(dup) <= 1, "%d of %d sentences" % (len(dup), len(ds)))

# ---------- F. supplementary wiring ----------
for s in ["S-VI", "S-VII", "S-VIII", "S-IX", "S-X", "S-XII", "S-XIII", "S-XIV", "S-XV", "S-XVI", "S-XVII"]:
    check("SI has %s" % s, ("\\section*{%s." % s) in si)
check("SI section token is macroized",
      r"\newcommand{\suppref}{S-X}" in main)
check("main points to SI S-X through the macro",
      alltex.count(r"Section~\suppref{}") >= 2)
check("no hard-coded SI section number", "Section~S-X" not in alltex)

# ---------- G. retired wording that must not return ----------
for bad in ["fifth of the gap", "0.1312", "0.0309",
            "fragile in exactly one dimension", "more than five times finer",
            "about a fifth", "preserved the pretrained solution",
            "retains about 18\\%"]:
    check("retired: %s" % bad, bad not in alltex)

# ---------- H. figure-table provenance and comparison referents ----------
# C2 class: a figure and a table may not be drawn from different run families.
import glob
import json

RES = os.path.join(ROOT, "results")


def tier_mean(cond, n):
    if n == 50:
        pat = os.path.join(RES, "R6fc_%s_%s_50_[0-9].json" % (cond, cond))
    else:
        pat = os.path.join(RES, "R6sw%s_%d_[0-9]_[AB]_%d_[0-9].json" % (cond, n, n))
    vals = [json.load(open(f))["test30"]["nmse"] for f in sorted(glob.glob(pat))]
    return sum(vals) / len(vals), len(vals)


tab = secs["06_adaptation.tex"]
tabrows = [ln for ln in tab.splitlines()
           if re.match(r"^(50|100|250|500|1000) &", ln)]
check("Table VI lists five tiers", len(tabrows) == 5, str(len(tabrows)))
worst = 0.0
for ln in tabrows:
    n = int(ln.split("&")[0])
    cells = [c.strip().replace("$", "") for c in ln.split("&")]
    vals = [float(re.match(r"0\.\d{4}", c).group(0)) for c in cells
            if re.match(r"0\.\d{4}", c)]
    a, k = tier_mean("A", n)
    b, _ = tier_mean("B", n)
    check("tier %d has three seeds" % n, k == 3, str(k))
    check("tier %d has two NMSE cells" % n, len(vals) == 2, str(vals))
    if len(vals) == 2:
        worst = max(worst, abs(a - vals[0]), abs(b - vals[1]))
check("Table VI matches the run records", worst <= 5e-4, "max diff %.1e" % worst)

mc = read(os.path.join(ROOT, "code", "figs", "make_curves.py"))
lab = mc[mc.index("def label_curve"):mc.index("def ladder_curve")]
check("Fig. 2 not drawn from the retired sweep", "nsc_" not in lab)
check("Fig. 2 and Table VI share the 50-label run", "R6fc_%s_%s_50_" in lab)
check("Fig. 2 uses the sweep tiers", "R6sw%s_%d_" in lab)
check("Fig. 2 backbones are the table backbones",
      'back = {"A": 0.0675, "B": 0.0625}' in lab)

# C1 class: every "1.0 point" must name the difference it belongs to.
# The lookbehind keeps 91.0, 11.0 and version tags such as v1.0.0 out of the
# match: a bare "1.0" inside a larger number or a release tag is not a claim
# about a point, and matching it produced false failures.
bad_ref = []
for m in re.finditer(r"(?<![\d.vV])1\.0\b", alltex):
    win = alltex[max(0, m.start() - 170):m.end() + 90]
    if not ("4.8" in win and ("hand-coded" in win or "decoder" in win)):
        bad_ref.append(win[150:230].replace("\n", " "))
check("every 1.0 point names its referent", not bad_ref, "; ".join(bad_ref))

check("4.8 and 1.0 appear in the matched comparison",
      "from 4.8 points to 1.0" in si)
check("matched table carries 4.84 and 0.95", "+4.84" in si and "+0.95" in si)

# ---------- I. the cross-fitted arm is read from its own records ----------
# Same class as the figure-table check: a number in the prose has to be
# reproducible from the runs it names, and it has to name the arm it belongs to.
ap = lambda x, t, tol: abs(x - t) <= tol

caps = [json.load(open(os.path.join(RES, f)))
        for f in ("caption_oof.json", "caption_oofS1.json", "caption_oofS2.json")]
acc = {k: sum(c["oof_acc"][k] for c in caps) / len(caps)
       for k in ("count", "level", "shape", "cell")}
rel = secs["07_reliability.tex"]
for key, want in (("shape", 28.8), ("level", 91.0), ("count", 89.3), ("cell", 62.7)):
    check("cross-fitted %s %.1f%%" % (key, want),
          ap(acc[key] * 100, want, 0.06) and ("%.1f\\%%" % want) in rel,
          "%.2f%%" % (acc[key] * 100))
changed = sum(c["captions_changed"] for c in caps) / len(caps)
check("cross-fitted captions changed 3679",
      ap(changed, 3679, 1) and "3679" in rel, "%.0f" % changed)

st_oof = json.load(open(os.path.join(RES, "REVIEW3_oof.json")))
check("cross-fitted mean 0.0670",
      ap(st_oof["means"]["C"], 0.0670, 5e-5) and "0.0670" in rel,
      "%.5f" % st_oof["means"]["C"])
check("cross-fitted arm has five runs", st_oof["means"]["n"]["C"] == 5,
      str(st_oof["means"]["n"]["C"]))
check("cross-fitted vs in-sample is +0.6%",
      ap(st_oof["C_vs_B_paired"]["pct"], 0.55, 0.05) and "+0.6\\%" in rel,
      "%.2f%%" % st_oof["C_vs_B_paired"]["pct"])
wA = st_oof["C_vs_A_welch"]
check("cross-fitted vs constant excludes a 1.8% gain",
      ap(-wA["pct"], 0.59, 0.05) and ap(wA["pct_hi"], 1.84, 0.05)
      and "1.8\\%" in rel, "%.2f%% (gain hi %.2f)" % (-wA["pct"], wA["pct_hi"]))

# every 0.0670 has to sit next to the arm it names
bare = []
for m in re.finditer(r"0\.0670", alltex):
    win = alltex[max(0, m.start() - 230):m.end() + 130].lower()
    if "cross-fit" not in win and "deployment runs between" not in win:
        bare.append(win[160:250].replace("\n", " "))
check("every 0.0670 names the cross-fitted arm", not bare, "; ".join(bare))

# the two arms differ in the training captions alone: same projection basis
cfg_bad = []
for tag, want in (("R6oof", "est"), ("R6oofS1", "estS1"), ("R6oofS2", "estS2")):
    for seed in (0, 1, 2):
        p = os.path.join(RES, "%s_B_4500_%d_config.json" % (tag, seed))
        if os.path.exists(p):
            got = json.load(open(p)).get("pca_fit_tag")
            if got != want:
                cfg_bad.append("%s_%d:%s" % (tag, seed, got))
check("cross-fitted runs reuse the in-sample projection basis", not cfg_bad, str(cfg_bad))

# ---------- J. cross-document references and internal notes ----------
# The SI is compiled as a separate document, so its pointers into the main text
# are hard-coded strings. A wrong letter or a wrong table number raises no LaTeX
# warning: the reader is simply sent elsewhere. The gate therefore resolves every
# hard-coded pointer against the actual section tree of the main text, and refuses
# any pointer that is not in the verified map.
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]

sections = []
for _name in sorted(secs):
    for _m in re.finditer(r"\\(section|subsection)\{([^}]*)\}", secs[_name]):
        if _m.group(1) == "section":
            sections.append({"num": ROMAN[len(sections)], "title": _m.group(2), "subs": []})
        elif sections:
            sections[-1]["subs"].append(_m.group(2))

tables = {}
for _m in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", body, re.S):
    _cap = re.search(r"\\caption\{", _m.group(1))
    if _cap:
        _seg = _m.group(1)[_cap.end():]
        _depth, _out = 1, []
        for _ch in _seg:
            if _ch == "{":
                _depth += 1
            elif _ch == "}":
                _depth -= 1
                if _depth == 0:
                    break
            _out.append(_ch)
        tables[ROMAN[len(tables)]] = "".join(_out)

# Each entry says which subsection title a pointer must land on. The title is
# read from the source, not from this table, so reordering a section fails here.
EXPECT_SEC = {
    ("II", "A"): "Forward Model",
    ("II", "C"): "Numerical Checks",
    ("IV", "C"): "Statistical Treatment",
    ("V", "A"): "Run-Level Performance",
    ("V", "B"): "Content Versus Representation",
    ("V", "C"): "Caption Correspondence",
    ("V", "D"): "Cross-Architecture",
    ("VI", "A"): "Three Adaptation Protocols",
    ("VI", "D"): "Captions Recovered",
    ("VI", "E"): "Cross-Fitted",
    ("VI", "F"): "The Shape Slot",
    ("VII", "B"): "Withheld Shapes",
    ("VII", "D"): "Spatial-Resolution",
    ("VIII", "C"): "Limitations",
}
EXPECT_TAB = {("III",): "Six pretraining runs",
              ("IV",): "Test complex NMSE at fifty labels",
              ("V",): "Label sweep of the frozen conditioner"}


def bad_sec_refs(text):
    errs = []
    for m in re.finditer(r"Section~([IVX]+)(?:-([A-Z]))?", text):
        num, letter = m.group(1), m.group(2)
        s = next((x for x in sections if x["num"] == num), None)
        if s is None:
            errs.append(m.group(0) + " (no such section)")
            continue
        if not letter:
            continue
        i = ord(letter) - ord("A")
        if i >= len(s["subs"]):
            errs.append(m.group(0) + " (section %s has %d subsections)" % (num, len(s["subs"])))
            continue
        want = EXPECT_SEC.get((num, letter))
        if want is None:
            errs.append(m.group(0) + " -> %s (unverified pointer)" % s["subs"][i])
        elif want.lower() not in s["subs"][i].lower():
            errs.append(m.group(0) + " -> %s" % s["subs"][i])
    return errs


def bad_tab_refs(text):
    errs = []
    for m in re.finditer(r"Table~([IVX]+)\b", text):
        num = m.group(1)
        if num not in tables:
            errs.append(m.group(0) + " (no such table)")
            continue
        want = EXPECT_TAB.get((num,))
        if want is None:
            errs.append(m.group(0) + " -> %s (unverified pointer)" % tables[num][:48])
        elif want.lower() not in tables[num].lower():
            errs.append(m.group(0) + " -> %s" % tables[num][:48])
    return errs


# falsification probe: the validator has to reject a pointer known to be wrong,
# and accept one known to be right, before its verdict on the manuscript counts.
_probe_bad = bad_sec_refs("see Section~IX-C") + bad_tab_refs("see Table~I")
_probe_good = bad_sec_refs("see Section~VI-D") + bad_tab_refs("see Table~III")
check("cross-reference validator rejects a known-bad pointer", bool(_probe_bad), str(_probe_bad))
check("cross-reference validator accepts a known-good pointer", not _probe_good, str(_probe_good))
check("SI section pointers resolve to the intended subsections", not bad_sec_refs(si),
      "; ".join(bad_sec_refs(si)))
check("SI table pointers resolve to the intended tables", not bad_tab_refs(si),
      "; ".join(bad_tab_refs(si)))
check("main text section pointers resolve", not bad_sec_refs(body), "; ".join(bad_sec_refs(body)))
check("main text table pointers resolve", not bad_tab_refs(body), "; ".join(bad_tab_refs(body)))

# A LaTeX key-renaming note is a source comment, not a reference entry.
check("no internal key note in the bibliography", "citation key retained" not in alltex + si)
check("no compatibility note in the bibliography", "for compatibility" not in alltex + si)

# The archive log is the evidence that the statistical gate was actually run.
_log = os.path.join(ROOT, "results", "full_reaudit.log")
_log_txt = read(_log) if os.path.exists(_log) else ""
_anchor = "printed Holm 3.7e-3 anchored to archive"
check("full_reaudit.log records the printed-Holm anchor",
      _anchor in _log_txt,
      "" if _anchor in _log_txt else ("log not found" if not _log_txt else "anchor line absent"))
check("full_reaudit.log reports zero failures",
      "TOTAL FAILURES: 0" in _log_txt, _log_txt.strip().splitlines()[-1][:60] if _log_txt else "")

# ---------- report ----------
fails = [r for r in rows if r[0] == "FAIL"]
revs = [r for r in rows if r[0] == "REVIEW"]
for st, name, detail in rows:
    print("%-6s %-44s %s" % (st, name, detail))
print("\n%d checks: %d pass, %d review, %d fail" %
      (len(rows), len(rows) - len(fails) - len(revs), len(revs), len(fails)))
sys.exit(1 if fails else 0)
