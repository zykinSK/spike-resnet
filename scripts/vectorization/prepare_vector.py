"""Export actual ResNet-20 layer operands and a scalar FP32 FMA reference."""
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mxfp4"))
from mxfp4_codec import bf16

root=Path(__file__).resolve().parents[2]
os.chdir(root)
work=Path('work/trends')
work.mkdir(exist_ok=True)
api=runpy.run_path('scripts/accumulation/layer_precision.py')

class Export:
    def prepare(self,index,weights,patches):
        w,x=bf16(weights),bf16(patches)
        if index==1:
            assert w.shape==(16,144) and x.shape==(144,1024)
            for name,data in [('weights',w),('patches',x)]:
                (data.view('u4')>>16).astype('<u2').tofile(work/(name+'.bin'))
            start=16*27+16+w.size
            bias=api['flat'][start:start+16]
            bias.tofile(work/'bias.bin')
            expected=np.empty((16,1024),'f4')
            api['accumulate'](x,w,bias,16,144,1024,False,expected)
            expected.tofile(work/'reference.bin')
        return w,x

logits=api['network'](api['images'][:1],False,formats=Export())[0]
assert logits.tobytes()==np.load('results/formats/bf16-logits.npy')[:1].tobytes()
assembly=work/'assets.S'
assembly.write_text(''.join(f'.section .rodata\n.balign 64\n.global {s}\n{s}:\n.incbin "work/trends/{s}.bin"\n'
                            for s in ('weights','patches','bias')))
env=dict(os.environ,PATH=str(root/'work/tools/usr/bin')+':'+os.environ['PATH'])
for mode in ('scalar','expanded','vector'):
    for repeat in (1,8):
        sources=['src/guest/start.S','src/guest/bf16-conv.c',assembly]
        if mode=='vector':
            sources.append('src/guest/bf16-vector.S')
        subprocess.run(['riscv64-unknown-elf-gcc','-B'+str(root/'work/tools/usr/lib/riscv64-unknown-elf/bin')+'/',
                        '-march=rv64gc','-mabi=lp64d','-mcmodel=medany','-msmall-data-limit=0','-mno-relax',
                        '-O3','-ffp-contract=fast','-ffreestanding','-nostdlib','-T','src/guest/link.ld',
                        f'-DREPEATS={repeat}',f'-DVECTOR={int(mode=="vector")}',f'-DEXPANDED={int(mode=="expanded")}',
                        *sources,'-o',work/f'{mode}-{repeat}.elf'],env=env,check=True)
