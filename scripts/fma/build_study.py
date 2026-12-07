"""Build both packed ResNet payloads from the actual model and the diagnostic Spike."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mxfp4"))
from mxfp4_codec import pack, bf16

root=Path(__file__).resolve().parents[2]
os.chdir(root)
env=dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])
work=Path('work/simulator-study')
work.mkdir(exist_ok=True)
flat=np.fromfile('work/build/weights.bin','<f4')
rows=list(csv.DictReader(open('results/mxfp4/layers.csv')))
for mode in ('bf_bf','first_last'):
    offset=0
    shapes=[]
    biases=[]
    with (work/(mode+'.bin')).open('wb') as f:
        for i,row in enumerate(rows):
            n=int(row['weights'])
            channels=int(row['bias_values'])
            weights=flat[offset:offset+n].reshape(channels,-1)
            wide=mode=='bf_bf' or i in (0,19)
            encoded=(bf16(weights).view('u4')>>16).astype('<u2') if wide else pack(weights)
            f.write(encoded.tobytes())
            shapes.extend((channels,weights.shape[1],int(wide)))
            biases.extend(flat[offset+n:offset+n+channels])
            offset+=n+channels
    assert offset==len(flat)
    np.array(shapes,dtype='<u4').tofile(work/(mode+'-shapes.bin'))
    np.array(biases,dtype='<f4').tofile(work/'bias.bin')
    assets=dict(images='work/build/images.bin',packed_weights=work/(mode+'.bin'),
                layer_biases=work/'bias.bin',layer_shapes=work/(mode+'-shapes.bin'))
    assembly=work/(mode+'.S')
    assembly.write_text(''.join(f'.section .rodata\n.balign 64\n.global {key}\n{key}:\n.incbin "{path}"\n' for key,path in assets.items()))
    subprocess.run(['riscv64-unknown-elf-gcc','-B'+str(root/'work/tools/usr/lib/riscv64-unknown-elf/bin')+'/',
                    '-march=rv64gc','-mabi=lp64d','-mcmodel=medany','-msmall-data-limit=0','-mno-relax',
                    '-O3','-ffp-contract=fast','-ffreestanding','-nostdlib','-DPACKED_NETWORK','-Iwork/build',
                    '-T','src/guest/link.ld','src/guest/start.S','src/guest/network.c',assembly,'-o',work/(mode+'.elf')],env=env,check=True)
# Use the matched baseline's generated instruction entry point, with only fmadd.s replaced.
src=Path('work/src/spike').resolve()
build=Path('work/build/spike').resolve()
stage=work.resolve()/'layer-handler'
(stage/'insns').mkdir(parents=True,exist_ok=True)
base=Path('work/extensions/baseline')
(stage/'fmadd_s.cc').write_text('#include "layer-count.h"\n'+(base/'fmadd_s.cc').read_text())
s=(base/'insns/fmadd_s.h').read_text()
assert s.count('f32_mulAdd(')==1
(stage/'insns/fmadd_s.h').write_text(s.replace('f32_mulAdd(','layer_fma(p->get_csr(CSR_MSCRATCH),'))
includes=[build,src,root/'src/spike',*(src/d for d in ('fesvr','riscv','disasm','customext','fdt','softfloat','spike_main','spike_dasm'))]
subprocess.run(['g++','-std=c++11','-O2','-g0','-fPIC',*('-I'+str(p) for p in includes),'-c',stage/'fmadd_s.cc','-o',stage/'fmadd_s.o'],check=True)
subprocess.run(['g++','-Wl,--export-dynamic','-o',root/work/'spike-layers','spike.o',stage/'fmadd_s.o',
                'libspike_main.a','libriscv.a','libdisasm.a','libsoftfloat.a','libfesvr.a','libfdt.a','-lpthread'],cwd=build,check=True)
