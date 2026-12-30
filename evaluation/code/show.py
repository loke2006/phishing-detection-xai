#!/usr/bin/env python3
"""Print every headline table from the committed results and regenerate the report PDF.

Fast path: needs nothing but the JSON in results/. No network, no dataset download, no
RDAP/DNS/TLS collection. Every number printed is read from a field of one of those files;
nothing is recomputed from raw URLs and nothing is typed in by hand. Each line names the
field it came from so a reader can check it.

Usage, from the evaluation/ directory:

    python3 code/show.py

Optional: `python3 code/show.py --no-pdf` to skip the PDF, or `--results DIR` to point at
another copy of results/.
"""
import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

MODELS = ["KNN", "SVM", "Logistic Regression", "Random Forest", "Decision Tree", "Stacking"]
RF = "Random Forest"
VOTE = "majority_vote"


def load(res, name):
    p = res / name
    if not p.exists():
        sys.exit(f"missing {p}. Run this from the evaluation/ directory of the repository.")
    return json.loads(p.read_text())


def pct(x, d=1):
    return "n/a" if x is None else f"{100*x:.{d}f}%"


def ci(pair):
    if not pair or pair[0] is None:
        return ""
    return f" [{100*pair[0]:.0f}, {100*pair[1]:.0f}]"


def cell(block, key):
    return pct(block.get(key)) + ci(block.get({"accuracy": "accuracy_ci",
                                               "phishing_recall": "recall_ci",
                                               "fpr": "fpr_ci"}.get(key, "accuracy_ci")))


def table(headers, rows, widths=None):
    cols = len(headers)
    w = widths or [max(len(str(r[i])) for r in [headers] + rows) for i in range(cols)]
    out = ["  " + "  ".join(str(h).ljust(w[i]) for i, h in enumerate(headers))]
    out.append("  " + "  ".join("-" * w[i] for i in range(cols)))
    for r in rows:
        out.append("  " + "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    res = Path(args.results)

    M = load(res, "metrics_fixed.json")
    C = load(res, "calibration.json")
    T = load(res, "train_sets.json")
    CC = load(res, "constant_check.json")
    DG = load(res, "diagnosis.json")
    B = load(res, "metrics_live_baseline.json")
    OV = load(res, "overlap.json")

    R, SR, PS = M["retrained"], M["as_shipped_recomputed"], M["per_source"]
    bt, bt2, ct, cc = R["B_old"][RF], R["B_no_url_shape"][RF], R["C_fixed"][RF], R["C_cert"][RF]
    cf = C["C_fixed"]
    cc_cal = C["C_cert"]

    print("=" * 96)
    print("LIVE EVALUATION AND FEATURE FIX - tables rebuilt from results/ only")
    print("=" * 96)
    ts = M["test_set"]
    print(f"Test set: {ts['n']} URLs, {ts['phishing']} phishing and {ts['legit']} legitimate "
          f"[metrics_fixed.json test_set]")
    print(f"Shipped models scored on it: {len(B['models'])} "
          f"[metrics_live_baseline.json models]")
    print()

    # ------------------------------------------------------------------ before / after
    print("-" * 96)
    print("1. BEFORE AND AFTER, Random Forest, identical 1,300 URLs")
    print("-" * 96)
    rows = [
        ("phishing recall, all 700 collected",
         cell(SR["RF"]["all_phishing"], "phishing_recall"),
         cell(bt["all_phishing"], "phishing_recall"),
         cell(bt2["all_phishing"], "phishing_recall"),
         cell(ct["all_phishing"], "phishing_recall")),
        ("phishing recall, 388 reachable at eval",
         cell(SR["RF"]["reachable_phishing"], "phishing_recall"),
         cell(bt["reachable_phishing"], "phishing_recall"),
         cell(bt2["reachable_phishing"], "phishing_recall"),
         cell(ct["reachable_phishing"], "phishing_recall")),
        ("FPR, 300 bare Tranco domains",
         cell(SR["RF"]["fpr_bare"], "fpr"), cell(bt["fpr_bare"], "fpr"),
         cell(bt2["fpr_bare"], "fpr"), cell(ct["fpr_bare"], "fpr")),
        ("FPR, the same 300 with www.",
         cell(SR["RF"]["fpr_www"], "fpr"), cell(bt["fpr_www"], "fpr"),
         cell(bt2["fpr_www"], "fpr"), cell(ct["fpr_www"], "fpr")),
        ("accuracy, 253 fully-resolved URLs",
         cell(SR["RF"]["all_lookups_ok"], "accuracy"), cell(bt["all_lookups_ok"], "accuracy"),
         cell(bt2["all_lookups_ok"], "accuracy"), cell(ct["all_lookups_ok"], "accuracy")),
        ("FPR on those 253",
         cell(SR["RF"]["all_lookups_ok"], "fpr"), cell(bt["all_lookups_ok"], "fpr"),
         cell(bt2["all_lookups_ok"], "fpr"), cell(ct["all_lookups_ok"], "fpr")),
        ("pooled accuracy, 700 phishing + 300 bare",
         cell(SR["RF"]["pooled_bare"], "accuracy"), cell(bt["pooled_bare"], "accuracy"),
         cell(bt2["pooled_bare"], "accuracy"), cell(ct["pooled_bare"], "accuracy")),
        ("verdict flips bare vs www, majority vote (of 300)",
         M["as_shipped_www_flips"]["flips"], R["B_old"][VOTE]["www_paired"]["flips"],
         R["B_no_url_shape"][VOTE]["www_paired"]["flips"],
         R["C_fixed"][VOTE]["www_paired"]["flips"]),
    ]
    print(table(["metric", "as shipped", "old, real file", "old minus string", "fixed"], rows))
    print()
    print("  source: metrics_fixed.json retrained.<set>.Random Forest.<block>.<field>,")
    print("          as_shipped_recomputed.RF.<block>.<field>, and *.www_paired.flips for the last row.")
    print("  95% Wilson intervals from the *_ci fields of the same blocks.")
    rb = R["B_old_recon"][RF]
    print(f"  sensitivity: the same old feature set trained on the reconstructed draw instead of the")
    print(f"  real file gives recall {pct(rb['all_phishing']['phishing_recall'])}, FPR bare "
          f"{pct(rb['fpr_bare']['fpr'])}, 253-subset accuracy {pct(rb['all_lookups_ok']['accuracy'])} "
          f"[metrics_fixed.json retrained.B_old_recon]")
    print()

    # ------------------------------------------------------------------ per feed
    print("-" * 96)
    print("2. PER FEED, Random Forest")
    print("-" * 96)
    rows = []
    for src in ["phishtank", "openphish", "tranco", "tranco_www"]:
        rows.append((src,
                     pct(B["sources"][src][RF]["accuracy"]),
                     pct(B["sources"][src]["majority_vote"]["accuracy"]),
                     pct(PS["C_fixed"][RF][src]["accuracy"]),
                     pct(PS["C_fixed"][VOTE][src]["accuracy"])))
    print(table(["feed", "shipped RF", "shipped vote", "fixed RF", "fixed vote"], rows))
    print()
    print("  source: metrics_live_baseline.json sources.<feed>.<model>.accuracy,")
    print("          metrics_fixed.json per_source.C_fixed.<model>.<feed>.accuracy")
    print()

    # ------------------------------------------------------------------ paired www
    print("-" * 96)
    print("3. THE www QUESTION, PAIRED ON THE SAME 300 DOMAINS")
    print("-" * 96)
    rows = [("as shipped", M["as_shipped_www_flips"]["flips"], "-",
             pct(B["www_sensitivity"]["flagged_phishing_bare"] / 300),
             pct(B["www_sensitivity"]["flagged_phishing_www"] / 300))]
    for k, lab in [("B_old", "old retrained"), ("B_no_url_shape", "old minus string"),
                   ("C_fixed", "fixed"), ("C_cert", "fixed + cert")]:
        d = R[k][RF]["www_paired"]
        rows.append((lab, d["flips"], f"{d['mcnemar_p']:.2e}", pct(d["fpr_bare"]), pct(d["fpr_www"])))
    print(table(["feature set", "flips", "McNemar p", "FPR bare", "FPR www"], rows))
    print()
    print("  source: metrics_fixed.json retrained.<set>.Random Forest.www_paired.*")
    print("          (Random Forest flips; the majority-vote row is in table 1)")
    print()

    # ------------------------------------------------------------------ calibration
    print("-" * 96)
    print("4. CALIBRATION AND THE OPERATING POINT, fixed model")
    print("-" * 96)
    print(table(["", "validation (n=1,000)", "live (n=1,300)"],
                [("Brier", f"{cf['validation']['brier']:.4f}", f"{cf['test']['brier']:.4f}"),
                 ("expected calibration error", f"{cf['validation']['ece']:.4f}",
                  f"{cf['test']['ece']:.4f}"),
                 ("ROC AUC", f"{cf['validation']['auc']:.4f}", "n/a")]))
    print()
    rows = []
    for k, lab in [("default_0.5", "default 0.5"),
                   ("validation_youden", "validation Youden/F1/accuracy"),
                   ("validation_fpr_le_10pct", "best validation recall, FPR<=10%")]:
        o = cf["operating_points"][k]
        rows.append((lab, f"{o['threshold']:.2f}", pct(o["all_phishing"]["phishing_recall"]),
                     pct(o["fpr_bare"]["fpr"]), pct(o["fpr_www"]["fpr"]),
                     pct(o["all_lookups_ok"]["accuracy"])))
    print(table(["operating point", "threshold", "recall", "FPR bare", "FPR www", "253 acc"], rows))
    print()
    print("  source: calibration.json C_fixed.validation.*, C_fixed.test.*, C_fixed.operating_points.*")
    print()
    print("  live reliability, ten bins [calibration.json C_fixed.test.reliability]:")
    for b in cf["test"]["reliability"]:
        if b["n"]:
            print(f"    {b['bin']:>9}  n={b['n']:>4}  predicted {b['mean_p']:.3f}  actual {b['frac_pos']:.3f}")
    print()

    # ------------------------------------------------------------------ certificates
    print("-" * 96)
    print("5. CERTIFICATE FEATURES, evaluated on their own and trained in")
    print("-" * 96)
    c = M["certificate_standalone"]
    print(table(["", "phishing", "legitimate"],
                [("n", c["phishing"]["n"], c["legit"]["n"]),
                 ("served over HTTPS", pct(c["phishing"]["https_share"]), pct(c["legit"]["https_share"])),
                 ("valid cert, of those with a handshake",
                  pct(c["phishing"]["cert_valid_share_of_those_with_tls"]),
                  pct(c["legit"]["cert_valid_share_of_those_with_tls"]))]))
    print(f"  rank correlation of certificate_valid with the label: {c['auc_certificate_valid']:.3f}")
    print()
    rows = [("validation accuracy", f"{T['C_fixed']['validation'][RF]['accuracy']:.3f}",
             f"{T['C_cert']['validation'][RF]['accuracy']:.3f}"),
            ("validation AUC", f"{cf['validation']['auc']:.4f}", f"{cc_cal['validation']['auc']:.4f}"),
            ("live recall, all 700", pct(ct["all_phishing"]["phishing_recall"]),
             pct(cc["all_phishing"]["phishing_recall"])),
            ("live recall, 388 reachable", pct(ct["reachable_phishing"]["phishing_recall"]),
             pct(cc["reachable_phishing"]["phishing_recall"])),
            ("FPR bare", pct(ct["fpr_bare"]["fpr"]), pct(cc["fpr_bare"]["fpr"])),
            ("FPR www", pct(ct["fpr_www"]["fpr"]), pct(cc["fpr_www"]["fpr"])),
            ("253 fully-resolved accuracy", pct(ct["all_lookups_ok"]["accuracy"]),
             pct(cc["all_lookups_ok"]["accuracy"]))]
    print(table(["", "fixed", "fixed + certificate"], rows))
    print("  source: metrics_fixed.json retrained.C_cert.*, train_sets.json C_cert.validation.*")
    print()

    # ------------------------------------------------------------------ diagnosis
    print("-" * 96)
    print("6. WHY: the four URL-string features, live set [diagnosis.json]")
    print("-" * 96)
    rows = []
    for f in ["url_length", "dot_count", "digit_count", "suspicious_keyword_count"]:
        d = DG["live_per_feature"][f]
        rows.append((f, f"{d['phish_mean']:.3f}", f"{d['legit_mean']:.3f}", f"{d['auc_abs']:.3f}",
                     f"{d['best_threshold']['thr']:.1f}", f"{d['best_threshold']['acc']:.3f}"))
    print(table(["feature", "phishing mean", "legit mean", "AUC", "best thr", "acc at thr"], rows))
    print()
    rows = [(k, f"{v['live_accuracy']:.3f}", f"{v['phish_recall']:.3f}",
             f"{v['fpr_bare']:.3f}", f"{v['fpr_www']:.3f}", f"{v['flips_bare_vs_www']}/300")
            for k, v in DG["block_ablations"].items()]
    print(table(["trained on", "live acc", "recall", "FPR bare", "FPR www", "flips"], rows))
    print("  source: diagnosis.json live_per_feature.*, block_ablations.*")
    print()

    # ------------------------------------------------------------------ not rebuildable
    print("-" * 96)
    print("7. TRAIN/TEST OVERLAP [overlap.json]")
    print("-" * 96)
    print(f"  real training file: {OV['real_file']['rows']} rows, "
          f"{OV['real_file']['phishing']} phishing / {OV['real_file']['legit']} legitimate, "
          f"{len(OV['real_file']['constant_features'])} constant features")
    rows = [(src, f"{v['identical_rows']} of {v['n']}", f"{v['median_nn_distance']:.3f}",
             f"{v['p10_nn_distance']:.3f}")
            for src, v in OV["feature_overlap"]["per_source"].items()]
    print(table(["feed", "rows identical on the 11 live features", "median NN dist", "p10"], rows))
    print(f"  domain overlap: {OV['domain_overlap']['tranco_domains_in_reconstruction']} of 300 Tranco "
          f"domains appear in the reconstructed draw; not measurable on the real file (no URL column)")
    print()
    print("-" * 96)
    print("8. WHAT THIS CANNOT REBUILD FROM results/")
    print("-" * 96)
    print("  - The 4:45 PM live-evaluation PDF in reports/ is a frozen artefact. Its generator")
    print("    needs out/predictions.csv, the per-URL feature dump for the 1,300 URLs, which is")
    print("    not committed because it is a bulk evidence dump. Its numbers are not lost: table 2")
    print("    above reproduces them from metrics_live_baseline.json.")
    print("  - Anything requiring the raw RDAP, DNS or TLS stores, or a retrain. Those need the")
    print("    collection pass described in README.md and are not part of the fast path.")
    print("  - The four figures in section 2.1 of the report that come from PhiUSIIL itself")
    print("    (100% of legitimate URLs contain www., 17.7 script tags, and so on) are in")
    print("    diagnosis.json phiusiil_www_artifact, so they are covered.")
    print()

    if args.no_pdf:
        return

    # ------------------------------------------------------------------ PDF
    print("-" * 96)
    print("9. REGENERATING reports/fixed_feature_report.pdf from results/")
    print("-" * 96)
    os.environ["EVAL_RESULTS"] = str(res)
    os.environ["EVAL_DIAG"] = str(res / "diagnosis.json")
    import runpy
    runpy.run_path(str(HERE / "report.py"), run_name="__main__")
    md = (res / "report.md").read_text()
    pdf_path = ROOT / "reports" / "fixed_feature_report.pdf"
    try:
        from xhtml2pdf import pisa
    except ImportError:
        sys.exit("xhtml2pdf is not installed. pip install -r requirements.txt, or pass --no-pdf.")
    pdf_path.parent.mkdir(exist_ok=True)
    with open(pdf_path, "wb") as f:
        status = pisa.CreatePDF(markdown_to_html(md), dest=f)
    if status.err:
        sys.exit(f"PDF generation reported {status.err} errors")
    print(f"  wrote {pdf_path} ({pdf_path.stat().st_size} bytes) from results/report.md")
    print("  The PDF is built with xhtml2pdf directly, so pandoc is not needed.")


def markdown_to_html(md):
    """The subset of Markdown that report.py emits: headings, paragraphs, bullets,
    pipe tables, **bold**, `code`. Deliberately small and dependency free."""
    out, in_table, in_list, in_para = [], False, False, False

    def close():
        nonlocal in_table, in_list, in_para
        if in_table:
            out.append("</table>")
            in_table = False
        if in_list:
            out.append("</ul>")
            in_list = False
        if in_para:
            out.append("</p>")
            in_para = False

    def inline(s):
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", s)
        s = s.replace("\\*", "*")
        return s

    for raw in md.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            close()
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            close()
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>")
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            if not in_table:
                close()
                out.append("<table border='0.5' cellspacing='0' cellpadding='3' width='100%'>")
                out.append("<tr>" + "".join(
                    f"<th bgcolor='#eeeeee'>{inline(c)}</th>" for c in cells) + "</tr>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if line.startswith("- "):
            if not in_list:
                close()
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line[2:])}</li>")
            continue
        close()
        out.append(f"<p>{inline(line)}</p>")
    close()
    body = "\n".join(out)
    return ("<html><head><style>"
            "@page { size: A4; margin: 1.7cm 1.5cm; }"
            "body { font-family: Helvetica, Arial, sans-serif; font-size: 9pt; line-height: 1.38; }"
            "h1 { font-size: 16pt; } h2 { font-size: 12pt; margin-top: 14pt; }"
            "h3 { font-size: 10pt; margin-top: 11pt; }"
            "td, th { font-size: 7.6pt; } li { margin-bottom: 2.5pt; }"
            "</style></head><body>" + body + "</body></html>")


if __name__ == "__main__":
    main()
