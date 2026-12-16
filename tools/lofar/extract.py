"""Integrate dual-polarization 8-bit LOFAR CEP voltages on an absolute sample grid."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import subprocess
import numpy as np

START = 1759470480
RATE = 195312.5
PACKET = 7824
BIN = 512
ROWS = int(720 * RATE // BIN)


def integrate(path):
    dest = Path("analysis") / (path.name.split(".")[0]+".npy")
    nchan = 45 if path.name.split(".")[0].endswith("3") else 122
    out = np.lib.format.open_memmap(dest, mode="w+", dtype="f4", shape=(ROWS, nchan))
    counts = np.zeros(ROWS, dtype=int)
    previous = None
    gaps = duplicates = total = errors = 0
    first = None
    with subprocess.Popen(["zstd", "-dcq", str(path)], stdout=subprocess.PIPE) as proc:
        while raw := proc.stdout.read(PACKET*4096):
            packets = np.frombuffer(raw, "i1").reshape(-1, PACKET)
            if not np.all((packets[:,0]==3) & (packets[:,6]==122) & (packets[:,7]==16)):
                raise ValueError(f"unexpected CEP format in {path}")
            header = packets[:,8:16].copy().view("<u4").astype("i8")
            seconds, seq = header.T
            ticks = ((seconds-START)*390625+1)//2+seq
            starts = (ticks // 16)*16
            if first is None:
                first = int(ticks[0])
                previous = starts[0]-16
            delta = np.diff(starts,prepend=previous)
            previous = starts[-1]
            gaps += int(np.maximum(delta//16-1,0).sum())
            duplicates += int((delta<=0).sum())
            total += len(starts)
            bins = starts//BIN
            bad = (packets[:,1] & 64)!=0
            errors += int(bad.sum())
            valid = (bins>=0) & (bins<ROWS) & (delta>0) & ~bad
            if not valid.any():
                continue
            data = packets[:,16:].reshape(-1,122,64)[:,:nchan].astype("f4")
            sums = np.einsum("ijk,ijk->ij",data,data)
            indices = bins[valid]
            unique, pos, number = np.unique(indices,return_index=True,return_counts=True)
            if np.any(np.diff(indices)<0):
                raise ValueError("out-of-order integration")
            out[unique] += np.add.reduceat(sums[valid],pos,axis=0)
            counts[unique] += number
        if proc.wait():
            raise RuntimeError(path)
    out[counts!=BIN//16] = np.nan
    out.flush()
    info = dict(file=path.name,first_tick=first,last_tick=int(ticks[-1]),packets=total,
                missing=gaps,nonmonotonic=duplicates,error_bit=errors,incomplete=int(sum(counts!=32)))
    dest.with_suffix(".json").write_text(json.dumps(info,indent=2))
    print(info,flush=True)


if __name__=="__main__":
    paths = sorted(Path(".").glob("??/udp_*.zst"))
    assert len(paths)==8
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(integrate,paths))
