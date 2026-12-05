"""Second, independent label review (the proposal asks for two members to check every label).

Step 1, make the blind review page (reviewer 1's labels are hidden):
  python -I src/second_review.py make                 # all 802 benchmark images (660 RealWaste + 142 proxy)
  python -I src/second_review.py make --sets test     # quicker: only the 242 test images (RealWaste test + proxy)

  Reviewer 2 opens data/review2/review.html in a browser (from inside the repo folder), picks a bin for
  every photo, and clicks "Download CSV". Progress is kept in the browser if the page is closed.

Step 2, compare the two reviewers:
  python -I src/second_review.py compare --labels path/to/review2_labels.csv

  Prints agreement and Cohen's kappa and writes data/review2/disagreements.csv. The two reviewers fill in
  its final_bin column together. Apply the final labels by hand to data/reviewed/splits.csv, rerun any
  affected evaluation, and report the agreement numbers in REPORT.md Section 3.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import BINS, REVIEWED, ROOT

OUT = ROOT / "data" / "review2"
CHOICES = [*BINS, "exclude"]
SETS = {
    "all": {"train", "val", "test", "ood_test"},
    "test": {"test", "ood_test"},
}

RULES = [
    ("recycling", "paper, cardboard, cartons, metal cans/tins, rigid plastics #1-2 and #4-7"),
    ("compost", "food scraps incl. meat, coffee grounds/filters, napkins, paper towels, BPI-certified ware, plant material"),
    ("landfill", "glass (not accepted on campus), plastic film/bags/foam, wrappers, snack bags, textiles, mixed items"),
    ("exclude", "not one clear bin item, material cannot be judged, or not a bin item (batteries, e-waste, aerosols)"),
]


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_reference(sets: set[str]) -> list[dict]:
    return [r for r in read_rows(REVIEWED / "splits.csv") if r["split"] in sets]


def make(args) -> None:
    rows = load_reference(SETS[args.sets])
    missing = [r["file"] for r in rows if not (ROOT / r["file"]).is_file()]
    if missing:
        print(f"warning: {len(missing)} image files are missing, e.g. {missing[0]}")
    items = [{"cid": r["cid"], "src": "../../" + r["file"]} for r in rows]
    random.Random(args.seed).shuffle(items)  # mixed order so neighbouring photos do not hint the bin
    OUT.mkdir(parents=True, exist_ok=True)
    html = PAGE.replace("__ITEMS__", json.dumps(items)).replace("__RULES__", json.dumps(RULES)) \
               .replace("__CHOICES__", json.dumps(CHOICES)).replace("__KEY__", f"review2_{args.sets}")
    (OUT / "review.html").write_text(html, encoding="utf-8")
    print(f"wrote {OUT / 'review.html'} with {len(items)} photos; reviewer 1's labels are not in the page")


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def compare(args) -> None:
    ref = {r["cid"]: r for r in load_reference(SETS["all"])}
    labels = read_rows(args.labels)
    if not labels or not {"cid", "bin"}.issubset(labels[0]):
        raise SystemExit(f"{args.labels} needs columns cid,bin (the CSV downloaded from review.html)")
    bad = [r for r in labels if r["bin"] not in CHOICES]
    if bad:
        raise SystemExit(f"{len(bad)} rows have no valid bin, e.g. {bad[0]['cid']}: {bad[0]['bin']!r}")
    unknown = [r["cid"] for r in labels if r["cid"] not in ref]
    if unknown:
        raise SystemExit(f"unknown image ids, e.g. {unknown[0]}")

    pairs = [(ref[r["cid"]], r) for r in labels]
    b1 = [p[0]["bin"] for p in pairs]
    b2 = [p[1]["bin"] for p in pairs]
    n = len(pairs)
    agree = sum(x == y for x, y in zip(b1, b2))
    print(f"photos compared: {n}")
    print(f"agreement: {agree} of {n} ({agree / n:.1%}); Cohen's kappa {cohen_kappa(b1, b2):.3f}")
    print(f"reviewer 2 chose 'exclude' for {b2.count('exclude')} photos (reviewer 1 kept all of them)")
    for group, name in (({"train", "val", "test"}, "RealWaste"), ({"ood_test"}, "proxy")):
        sel = [x == y for (r1, _), x, y in zip(pairs, b1, b2) if r1["split"] in group]
        if sel:
            print(f"  {name:9s} {sum(sel)} of {len(sel)} ({sum(sel) / len(sel):.1%})")
    print("\nrows = reviewer 1, columns = reviewer 2")
    print(" " * 11 + "".join(f"{c:>11s}" for c in CHOICES))
    conf = Counter(zip(b1, b2))
    for x in BINS:
        print(f"{x:>11s}" + "".join(f"{conf[(x, y)]:>11d}" for y in CHOICES))

    dis = [{"cid": r1["cid"], "file": r1["file"], "split": r1["split"], "reviewer1_bin": r1["bin"],
            "reviewer2_bin": r2["bin"], "reviewer2_note": (r2.get("note") or "").strip(), "final_bin": ""}
           for r1, r2 in pairs if r1["bin"] != r2["bin"]]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "disagreements.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=["cid", "file", "split", "reviewer1_bin", "reviewer2_bin",
                                               "reviewer2_note", "final_bin"])
        w.writeheader()
        w.writerows(dis)
    print(f"\n{len(dis)} disagreements written to {path}; decide final_bin for each together")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Second label review</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f6f4ee;color:#1d2b28}
header{position:sticky;top:0;background:#14332c;color:#fff;padding:10px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:2}
header button{font-size:14px;padding:6px 12px;border:0;border-radius:6px;cursor:pointer}
#dl{background:#e2a93b;color:#14332c;font-weight:600}
.rules{padding:10px 16px;font-size:13px;line-height:1.5;background:#fff;border-bottom:1px solid #ddd}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px;padding:16px}
.card{background:#fff;border:2px solid #ddd;border-radius:8px;padding:8px}
.card.done{border-color:#2f7a35}
.card img{width:100%;height:220px;object-fit:contain;background:#eee;border-radius:4px}
.id{font-size:12px;color:#666;margin:4px 0}
.opts{display:flex;flex-wrap:wrap;gap:4px}
.opts button{flex:1;padding:6px 2px;font-size:12px;border:1px solid #bbb;border-radius:4px;background:#fafafa;cursor:pointer}
.opts button.on{color:#fff;border-color:transparent}
.on.recycling{background:#2563c4}.on.compost{background:#2f7a35}.on.landfill{background:#5b6066}.on.exclude{background:#a33}
.card input{width:100%;box-sizing:border-box;margin-top:6px;font-size:12px;padding:4px}
</style></head><body>
<header><strong>Second label review</strong><span id="prog"></span>
<button id="todo">Jump to next unlabeled</button><button id="dl">Download CSV</button></header>
<div class="rules"><b>Label each photo on your own, using the U-M campus rules below.</b> Do not look at the first reviewer's labels.
<div id="rules"></div></div>
<div class="grid" id="grid"></div>
<script>
const ITEMS=__ITEMS__, RULES=__RULES__, CHOICES=__CHOICES__, KEY="__KEY__";
let S={};
try{S=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){S={}}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
document.getElementById("rules").innerHTML=RULES.map(r=>"<div><b>"+r[0]+":</b> "+r[1]+"</div>").join("");
const grid=document.getElementById("grid");
function prog(){const n=ITEMS.filter(i=>S[i.cid]&&S[i.cid].bin).length;
 document.getElementById("prog").textContent=n+" of "+ITEMS.length+" labeled";}
ITEMS.forEach(it=>{
 const c=document.createElement("div");c.className="card";c.id="c_"+it.cid;
 c.innerHTML='<img loading="lazy" alt=""><div class="id"></div><div class="opts"></div><input placeholder="note (optional)">';
 c.querySelector("img").src=it.src;c.querySelector(".id").textContent=it.cid;
 const st=S[it.cid]||{};const opts=c.querySelector(".opts");
 CHOICES.forEach(ch=>{const b=document.createElement("button");b.textContent=ch;b.className=ch;
  if(st.bin===ch){b.classList.add("on");c.classList.add("done")}
  b.onclick=()=>{S[it.cid]=Object.assign(S[it.cid]||{},{bin:ch});save();
   opts.querySelectorAll("button").forEach(x=>x.classList.toggle("on",x===b));c.classList.add("done");prog();};
  opts.appendChild(b);});
 const inp=c.querySelector("input");inp.value=st.note||"";
 inp.oninput=()=>{S[it.cid]=Object.assign(S[it.cid]||{},{note:inp.value});save();};
 grid.appendChild(c);});
prog();
document.getElementById("todo").onclick=()=>{const it=ITEMS.find(i=>!(S[i.cid]&&S[i.cid].bin));
 if(it)document.getElementById("c_"+it.cid).scrollIntoView({behavior:"smooth",block:"center"});};
function q(s){s=String(s||"");return /[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;}
document.getElementById("dl").onclick=()=>{
 const rows=ITEMS.filter(i=>S[i.cid]&&S[i.cid].bin).map(i=>[i.cid,S[i.cid].bin,q(S[i.cid].note)].join(","));
 const left=ITEMS.length-rows.length;
 if(left&&!confirm(left+" photos are still unlabeled. Download anyway?"))return;
 const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob(["cid,bin,note\n"+rows.join("\n")+"\n"],{type:"text/csv"}));
 a.download="review2_labels.csv";a.click();};
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="write the blind review page")
    m.add_argument("--sets", choices=sorted(SETS), default="all")
    m.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare", help="compare reviewer 2's CSV with reviewer 1's labels")
    c.add_argument("--labels", type=Path, required=True)
    args = ap.parse_args()
    make(args) if args.cmd == "make" else compare(args)


if __name__ == "__main__":
    main()
