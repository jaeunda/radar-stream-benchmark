"""Performance input banks: independent noise, four isolated targets, frozen bytes."""
from pathlib import Path
import numpy as np
from plan import targets
from runner import sha, write_json


def quantize(power):
    raw=np.floor(128*power+.5)
    return np.minimum(raw,65535).astype('<u2'),int((raw>65535).sum())


def complex_noise(rng,shape):
    return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2)


def generate(path,size,seed,frames):
    path=Path(path);rng=np.random.Generator(np.random.PCG64(seed));clipped=0;truth=targets(size)
    with path.open('wb') as f:
        for _ in range(frames):
            z=complex_noise(rng,(size,size))
            for t in truth: z[t['y'],t['x']]+=np.sqrt(10**(t['snr_db']/10))
            q,count=quantize(np.abs(z)**2);clipped+=count;f.write(q.tobytes())
    meta=dict(file=path.name,sha256=sha(path),height=size,width=size,dtype='<u2',axes=['range_bin','doppler_bin'],frames=frames,
              bytes=path.stat().st_size,scale=128,seed=seed,generator='numpy PCG64 standard_normal',numpy=np.__version__,
              targets=truth,clipping_count=clipped,clipping_fraction=clipped/(frames*size*size))
    write_json(path.with_suffix('.json'),meta);return meta


def generate_all(folder,plan,seed):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    total=sum(int(k)**2*2*v for k,v in plan['bank_frames'].items())
    if total>256*2**20: raise ValueError('Input banks exceed the 256 MiB budget')
    return {size:generate(folder/f'bank-{size}.bin',int(size),seed+int(size),frames) for size,frames in plan['bank_frames'].items()}
