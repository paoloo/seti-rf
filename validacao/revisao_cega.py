"""Prepare two-beam plots and blank independent review sheets for natural candidates."""
import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def prepare(inputs, csv_file, destination):
    with csv_file.open() as f:
        rows = list(csv.DictReader(f))
    order = np.random.default_rng(33287).permutation(len(rows))
    destination.mkdir(exist_ok=True, parents=True)
    key = destination.parent / "chave_revisao.csv"
    with PdfPages(destination / "candidatos.pdf") as pdf, key.open("w") as k, (destination / "ficha.csv").open("w") as form:
        mapping, blanks = csv.writer(k), csv.writer(form)
        mapping.writerow(["id", "day", "channel", "bins_per_row", "spatial", "native_second_db", "flagged_at_3db"])
        blanks.writerow(["id", "classe", "confianca", "tempo_segundos", "evidencia"])
        for i, idx in enumerate(order):
            row = rows[idx]
            cid = f"ATA-{i+1:03}"
            center = int(row["chan"])
            drift = float(row["drift"])
            start, stop = max(0,center-96), min(65536,center+97)
            images = []
            for beam in (0, 1):
                with h5py.File(inputs / f"{row['day']}-b{beam}.h5") as f:
                    x = f["data"][:,0,start:stop].astype(float)
                    x[(f["mask"][:,0,start:stop]!=0) | (x<=0)] = np.nan
                    z = 10*np.log10(x/np.nanmedian(x,axis=1,keepdims=True))
                    images.append(z)
                    step = f["data"].attrs["foff"]*1e6
                    dt = f["data"].attrs["tsamp"]
                    freq = f["data"].attrs["fch1"] + center*step/1e6
            fig, axes = plt.subplots(2,2,figsize=(9.5,7),layout="constrained",height_ratios=[2,1])
            fig.suptitle(f"{cid}    ·    {freq:.6f} MHz", fontsize=16)
            limits = [min(-1,np.nanpercentile(images,2)), max(2,np.nanpercentile(images,99.5))]
            extent = [(start-center-.5)*step,(stop-center-.5)*step,-dt/2,(len(z)-.5)*dt]
            for col, (label, img) in enumerate(zip(("Alvo","Referência"),images)):
                ax = axes[0,col]
                artist = ax.imshow(img,extent=extent,aspect="auto",origin="lower",cmap="viridis",
                                   interpolation="nearest",vmin=limits[0],vmax=limits[1])
                ax.set_title(label)
                ax.set_xlabel("Deslocamento de frequência (Hz)")
                if not col:
                    ax.set_ylabel("Tempo desde a primeira integração (s)")
                # Indicate track endpoints at the margins, leaving all pixels visible.
                for y, xx in [(extent[2],0),(extent[3],(len(img)-1)*drift*step)]:
                    ax.plot(xx,y,"v" if y==extent[3] else "^",color="white",mec="black",clip_on=False)
                bx = axes[1,col]
                aligned = np.stack([np.roll(line,-round(j*drift)) for j,line in enumerate(img)])
                hz = (np.arange(start,stop)-center)*step
                subset = abs(hz) <= 65*step
                bx.plot(hz[subset],np.nanmean(aligned,axis=0)[subset],color="#245790",linewidth=1.1)
                bx.axvline(0,color=".5",linestyle=":",linewidth=1)
                bx.set_xlabel("Deslocamento após alinhar a deriva (Hz)")
                if not col:
                    bx.set_ylabel("Excesso médio (dB)")
            fig.colorbar(artist,ax=axes[0,:],label="Excesso sobre a mediana da linha (dB)",shrink=.8)
            pdf.savefig(fig)
            plt.close(fig)
            spatial = int(row["off_match"])
            native = float(row["native_second_db"])
            mapping.writerow([cid,row["day"],center,drift,spatial,native,int(spatial or native>=3)])
            blanks.writerow([cid,"","","",""])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","candidate_csv","destination"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    prepare(a.inputs,a.candidate_csv,a.destination)
