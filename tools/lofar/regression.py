"""Paired near-threshold dispersed pulses on the original, unaltered RFI background."""
from check import load, dt, dm, delays, dedisperse, screen, np, json, base
from previous import screen as old_screen

rng = np.random.default_rng(5362190)
report = {}
for site in ("IE","SE"):
    x,f,_ = load(site)
    scale = np.nanmedian(abs(x[::32]-np.nanmedian(x[::32],axis=0)),axis=0)*1.4826
    t = np.arange(2200,270000,220) + rng.integers(0,55,size=len(np.arange(2200,270000,220)))
    amp = rng.choice([.25,.35,.45,.55,.65],size=len(t))
    x[t[:,None]+delays(f,dt,dm),np.arange(len(f))] += amp[:,None]*scale
    def detect(fn):
        st = fn(x)
        y = dedisperse(st.cleaned,f,dt,dm)
        m = np.median(y)
        return (y-m) > 8*1.4826*np.median(abs(y-m))
    old,new = detect(old_screen),detect(screen)
    def compare(indices):
        a,b = old[indices],new[indices]
        return [len(a),int(a.sum()),int(b.sum()),int((a&~b).sum()),int((~a&b).sum())]
    report[site] = {str(v):compare(t[amp==v]) for v in np.unique(amp)}
    report[site].update(total=compare(t),offset=compare(t+80))
    print(site,report[site],flush=True)
(base/'regression.json').write_text(json.dumps(report,indent=2))
