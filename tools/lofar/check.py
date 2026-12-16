from pathlib import Path
import json
import numpy as np
from sigint_rfi.sigproc import _read_header
from seti_rf.pulsar import screen, dedisperse, search, fold, delays

dt = 512 / 195312.5
dm = 19.6191
period = 0.739681922904
base = Path("analysis")


def load(site):
    files = sorted(base.glob("udp_"+site+"*.npy"))
    assert len(files)==4 and all(p.with_suffix(".json").exists() for p in files)
    x = np.concatenate([np.load(p) for p in files],axis=1)
    path = next(Path(site).glob("*.fil"))
    with path.open("rb") as handle:
        h = _read_header(handle)
        ref = np.memmap(path, "<f4", mode="r", offset=handle.tell(), shape=(695,4,412,64))
    f = h["fch1"] + (64*np.arange(411)+31.5)*h["foff"]
    band = ref[:,:2,:411].mean(axis=(1,3))
    offset = round((h["tstart"]-60951-348/1440)*86400/dt)
    step = round(h["tsamp"]/dt)
    res = {}
    for lag in range(-8,6):
        start = offset + lag*step
        actual = np.nanmean(x[start:start+step*680].reshape(680,step,411),axis=1)
        def standard(a):
            b = np.log(np.maximum(a,1))
            return np.nan_to_num((b-np.nanmean(b,axis=0))/(np.nanstd(b,axis=0)+1e-8))
        res[lag] = float(np.mean(standard(actual)*standard(band[:680])))
        if lag==0:
            corr = float(np.corrcoef(np.log(np.nanmean(actual,axis=0)), np.log(band[:680].mean(axis=0)))[0,1])
    return x,f,dict(band=corr,time=res)


def analyze(site):
    x,f,info = load(site)
    st = screen(x)
    info.update(mask=float(st.rejected.mean()),channels=np.where(st.channels)[0].tolist(),
                impulses=int(st.impulses.sum()),missing=float((~np.isfinite(x)).mean()))
    clean = st.cleaned.T.copy().T
    result = search(clean,f,dt,period+np.arange(-120,121,4)*1e-6,
                    np.r_[0,10,15,np.arange(18.6,20.71,.02),25,30],dm)
    p = result["period"]
    for name,values in [("raw",st.normalized),("clean",clean)]:
        for d in [0,dm,result["dm"]]:
            ts = dedisperse(values,f,dt,d)
            profile,score = fold(ts,dt,p)
            info[name+str(d)] = [score,int(profile.argmax()),*[fold(part,dt,p)[1] for part in np.array_split(ts,2)]]
    for name,values in [("raw",st.normalized),("clean",clean)]:
        ts = dedisperse(values,f,dt,dm)
        profile,score = fold(ts,dt,period)
        info[name+"_fixed"] = dict(profile=profile.tolist(),score=score,zero=fold(dedisperse(values,f,dt,0),dt,period)[1],
            halves=[fold(part,dt,period)[1] for part in np.array_split(ts,2)])
    print(site, {k:v for k,v in info.items() if not k.endswith("_fixed")},info["clean_fixed"]["score"],result["period"],result["dm"],flush=True)
    info.update(result)
    (base/(site+".json")).write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    for site in ["IE","SE"]:
        analyze(site)
