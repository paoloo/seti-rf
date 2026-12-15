"""Derive folded spectra and matched pulse energies from the two real observations."""
from check import load, dt, dm, period, base, dedisperse, screen, delays, np, json
from scipy.ndimage import uniform_filter1d

out = {}
phase = json.loads((base/'controls.json').read_text())['sites']['phase']
for s in ('IE','SE'):
    x,f,_ = load(s)
    st = screen(x)
    clean = st.cleaned
    y = dedisperse(clean,f,dt,dm)
    shifts = delays(f,dt,dm)
    turns = np.arange(len(y))*(dt/period)
    bins = (turns*128).astype(int)%128
    for name,offsets in [('observed',shifts*0),('aligned',shifts)]:
        image = []
        for i,k in enumerate(offsets):
            row = clean[k:k+len(y),i]
            image.append(np.bincount(bins,weights=row)/np.bincount(bins))
        out[s+name] = np.array(image,dtype='f4')
    turns -= phase
    idx = np.rint(turns).astype(int)
    gate = abs(turns-idx)<=.04
    g = idx[gate]+1
    energy = np.bincount(g,weights=y[gate])[2:-1]/np.bincount(g)[2:-1]
    energy -= uniform_filter1d(energy,31)
    out[s+'energy'] = energy/np.linalg.norm(energy)
    out[s+'mask'] = st.channels
    out['freq'] = f
a,b = out['IEenergy'],out['SEenergy']
out['corr'] = np.fft.ifft(np.fft.fft(a)*np.fft.fft(b).conj()).real
assert np.isclose(out['corr'][0],.8452047207) and len(a)==966
np.savez_compressed(base/'folded.npz',**out)
