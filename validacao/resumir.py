"""Tabulate the operating points and plot the retention and recovery curves."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(directory, confirm):
    truth = read(directory/"injecoes.csv")
    sets = {name: read(directory/file) for name, file in
            [("turbo_dense", "candidatos_turbo.csv"), ("turbo_sparse", "candidatos_esparsos.csv"),
             ("three_slopes", "candidatos.csv")]}
    sets["turbo_holdout"] = read(confirm/"candidatos_turbo.csv")
    holdout_truth = read(confirm/"injecoes.csv")
    results, sensitivity = [], []
    for name, all_rows in sets.items():
        rows = [r for r in all_rows if r.get("rep") != "-1" and r.get("variant") != "original"]
        planted = holdout_truth if name == "turbo_holdout" else truth
        for day in ["all", *sorted({r["day"] for r in planted})]:
            subset = [r for r in rows if day == "all" or r["day"] == day]
            labels = [r for r in planted if day == "all" or r["day"] == day]
            for db in (None, 12., 6., 4., 3., 2., 1.5):
                for mode in (["review_all", "spatial"] if db is None else ["native", "union"]):
                    flagged = []
                    for r in subset:
                        off = r["off_match"]=="1" if "off_match" in r else float(r["off_z"])>=8
                        native = db is not None and float(r["native_second_db"])>=db
                        if (mode in ("spatial","union") and off) or (mode in ("native","union") and native):
                            flagged.append(r)
                    protected = {"target","leak10"}
                    rfi = {"shared","intermittent_off"}
                    def count(group, classes):
                        return sum(r["kind"] in classes for r in group)
                    tp, fp = count(flagged,rfi), count(flagged,protected)
                    det, pos = count(subset,protected), count(subset,rfi)
                    total_protected = count(labels,protected)
                    results.append(dict(pipeline=name,day=day,policy=mode,db=db,queue=len(subset),
                                        flagged=len(flagged),unlabeled_flag=count(flagged,{"unlabeled"}),
                                        tp=tp,fp=fp,fn=pos-tp,tn=det-fp,protected_total=total_protected,
                                        retained_cond=(det-fp)/det,recovery=(det-fp)/total_protected,
                                        review_reduction=len(flagged)/len(subset)))
                    if day=="all" and mode in ("review_all","spatial","union"):
                        for level in (4,8,12,24,64,160):
                            for kind in sorted(protected | rfi):
                                def n(group):
                                    return sum(r["kind"]==kind and int(r["nominal_snr"])==level for r in group)
                                sensitivity.append(dict(pipeline=name,policy=mode,db=db,snr=level,kind=kind,
                                                        injected=n(labels),detected=n(subset),kept=n(subset)-n(flagged)))
    for fname, table in [("politicas.csv", results), ("por_snr.csv", sensitivity)]:
        with (directory/fname).open("w") as f:
            w=csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    fig, (a,b) = plt.subplots(1,2,figsize=(10.7,4.0), layout="constrained")
    configs = [("turbo_dense","turboSETI · exploração", "#245790","o"),
               ("turbo_holdout","turboSETI · confirmação", "#ae4b21","s"),
               ("three_slopes","Três derivas · exploração", "#347c5b","^")]
    for name, label, color, marker in configs:
        pts=[r for r in results if r["pipeline"]==name and r["day"]=="all"
             and r["policy"] in ("spatial","union")]
        a.plot([100*r["review_reduction"] for r in pts], [100*r["retained_cond"] for r in pts],
               color=color,marker=marker,label=label,alpha=.9)
        point = next(r for r in pts if r["db"] == 3.)
        a.scatter(100*point["review_reduction"], 100*point["retained_cond"], s=95,
                  facecolors="none",edgecolors=color,linewidths=1.4,zorder=4)
        levels=(4,8,12,24,64,160)
        rec=[]
        for level in levels:
            rr=[r for r in sensitivity if r["pipeline"]==name and r["policy"]=="union" and r["db"]==3
                and r["snr"]==level and r["kind"] in ("target","leak10")]
            rec.append(100*sum(v["kept"] for v in rr)/sum(v["injected"] for v in rr))
        b.plot(levels,rec,color=color,marker=marker,label=label)
    a.set(xlabel="Redução da fila de candidatos (%)",ylabel="Retenção entre os protegidos detectados (%)")
    b.set(xlabel="SNR nominal da trilha injetada",ylabel="Recuperação final dos protegidos (%)",xscale="log")
    b.set_xticks(levels, labels=[str(v) for v in levels])
    a.set_title("Efeito do limiar de coincidência")
    b.set_title("Detecção e triagem a 3 dB")
    for ax in (a,b):
        ax.grid(alpha=.22)
        ax.spines[["right","top"]].set_visible(False)
    b.legend(title="Busca e conjunto",loc="lower right",fontsize=8)
    fig.savefig(directory/"retencao.pdf")
    fig.savefig(directory/"retencao.png",dpi=160)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("confirmation",type=Path)
    args=p.parse_args()
    summarize(args.results, args.confirmation)
