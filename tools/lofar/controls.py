from check import *
from seti_rf.pulsar import compare_sites

import sys
if "baseline" in sys.argv:
    from previous import screen
holdout = "holdout" in sys.argv
rng = np.random.default_rng(732145 if holdout else 20251003)
events = rng.choice(np.arange(3000,270000), 1500, replace=False).reshape(3,5,100)
shared, local_ie, local_se = events
result = {}
series = []
flags = []
for site,local in [('IE',local_ie),('SE',local_se)]:
    x,f,_ = load(site)
    st = screen(x)
    flags.append(set(np.flatnonzero(st.channels)))
    series.append(dedisperse(st.cleaned,f,dt,dm))
    med = np.nanmedian(x[::32],axis=0)
    rms = np.nanmedian(abs(x[::32]-med),axis=0)*1.4826
    eligible = np.flatnonzero(~st.channels)
    carriers = rng.choice(eligible,12,replace=False)
    x[:,carriers] += 4*med[carriers]
    for amplitude,a,b in zip([0.5,1.5,2,3,5] if holdout else [2,3,4,6,10],shared,local):
        x[np.r_[a,b]] += amplitude*rms
    epochs = np.arange(2400 if holdout else 2000,270000,2600)
    tracks = epochs[:,None]+delays(f,dt,dm)
    coords = (tracks,np.arange(len(f)))
    x[coords] += (1 if holdout else 3)*rms
    after = screen(x)
    kept = ~after.rejected[coords]
    baseline = ~st.rejected[coords]
    ts = dedisperse(after.cleaned,f,dt,dm)
    noise = np.median(abs(ts-np.median(ts)))*1.4826
    other = local_se if site=='IE' else local_ie
    # Control windows have neither injected dispersed pulses nor nearby ones.
    off = epochs + 100
    result[site] = dict(off=int((ts[off]>np.median(ts)+8*noise).sum()),carriers=int(after.channels[carriers].sum()),
        shared=after.impulses[shared].sum(axis=1).tolist(),
        local=after.impulses[local].sum(axis=1).tolist(),
        other=after.impulses[other].sum(axis=1).tolist(),
        dispersed=len(epochs),recovered=int((ts[epochs]>np.median(ts)+8*noise).sum()),
        retained=float(kept.mean()),conditional=float((kept&baseline).sum()/baseline.sum()),
        fixed_before=fold(series[-1],dt,period)[1],fixed_after=fold(ts,dt,period)[1])
result['sites'] = compare_sites(*series,dt,period)
result['common_channels'] = len(flags[0]&flags[1])
print(result)
(base/('_'.join(['controls']+sys.argv[1:])+'.json')).write_text(json.dumps(result,indent=2))
