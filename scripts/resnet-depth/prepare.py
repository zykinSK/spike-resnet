"""Prepare CIFAR ResNet-56/110 for the same 1000 inputs used by ResNet-20."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parents[2]
os.chdir(root)
w=Path('work/depth')
out=Path('results/resnet-depth')
for p in (w,out/'logits/pytorch'):
    p.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'work/data'))
import resnet
torch.set_num_threads(1)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
prior=json.loads(Path('results/resnet-1000/manifest.json').read_text())['sha256']
for p in ['work/k1000/images.bin','results/resnet-1000/sample.csv']:
    assert sha(p)==prior[p]
images=np.fromfile('work/k1000/images.bin','<f4').reshape(1000,3,32,32)
labels=np.loadtxt('results/resnet-1000/sample.csv',delimiter=',',skiprows=1,dtype=int)[:,1]
os.environ['PATH']=str(root/'work/tools/usr/bin')+':'+os.environ['PATH']
base='https://raw.githubusercontent.com/akamaster/pytorch_resnet_cifar10/d5489e8995e81e91ce6b1d69dcc98ad579b0b153/pretrained_models/'
models={}
for d,h in [(56,'4bfd97631478d6b638d2764fd2baff3edb1d7d82252d54439343b6596b9b5367'),
            (110,'1d1ed7c27571399c1fef66969bc4df68d6a92c8e6c41170f444e120e5354e3bc')]:
    p=w/str(d)
    p.mkdir(exist_ok=True)
    f=Path('work/data')/f'resnet{d}-{h[:8]}.th'
    if not f.exists():
        subprocess.run(['curl','-fsSL','--retry','3',base+f.name,'-o',f],check=True)
    assert sha(f)==h
    model=getattr(resnet,'resnet'+str(d))().eval()
    state=torch.load(f,map_location='cpu',weights_only=True)['state_dict']
    model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()})
    arrays=[]
    def conv(c,bn):
        scale=bn.weight/torch.sqrt(bn.running_var+bn.eps)
        arrays.extend([c.weight*scale[:,None,None,None],bn.bias-bn.running_mean*scale])
    with torch.no_grad():
        conv(model.conv1,model.bn1)
        for stage in [model.layer1,model.layer2,model.layer3]:
            for b in stage:
                conv(b.conv1,b.bn1)
                conv(b.conv2,b.bn2)
        arrays.extend([model.linear.weight,model.linear.bias])
        assert len(arrays)==2*d
        np.concatenate([a.numpy().ravel() for a in arrays]).astype('<f4').tofile(p/'weights.bin')
        logits=np.concatenate([model(b).numpy() for b in torch.from_numpy(images).split(25)])
        np.save(out/'logits/pytorch'/f'resnet-{d}.npy',logits)
    print(d,'PyTorch',sum(logits.argmax(1)==labels),flush=True)
    n=(d-2)//6
    (p/'dataset.h').write_text('#define IMAGE_COUNT 1000\n')
    (p/'blobs.S').write_text(Path('work/build/blobs.S').read_text().replace('work/build/weights.bin',str(p/'weights.bin')).replace('work/build/images.bin','work/k1000/images.bin'))
    for name,extra in [('network',[]),('block8',['-DORDERED_FMA','-DBLOCK_SIZE=8'])]:
        subprocess.run(['riscv64-unknown-elf-gcc','-B'+str(root/'work/tools/usr/lib/riscv64-unknown-elf/bin')+'/',
            '-march=rv64gc','-mabi=lp64d','-mcmodel=medany','-msmall-data-limit=0','-mno-relax','-O3',
            '-ffp-contract=fast','-ffreestanding','-nostdlib','-DRANGE_INPUT',f'-DBLOCKS_PER_STAGE={n}',*extra,
            '-I'+str(p),'-T','src/guest/link.ld','src/guest/start.S','src/guest/network.c',p/'blobs.S','-o',p/(name+'.elf')],check=True)
    size={}
    for mode in ['bf16','mx_bf','first_last']:
        total=0
        for i,(a,b) in enumerate(zip(arrays[::2],arrays[1::2])):
            total+=4*b.numel()
            total+=2*a.numel() if mode=='bf16' or (mode=='first_last' and i in (0,d-1)) else len(a)*17*((a[0].numel()+31)//32)
        size[mode]=total
    models[d]=dict(url=base+f.name,sha256=h,weights=sha(p/'weights.bin'),parameters=sum(a.numel() for a in model.parameters()),
        fma=40551040+(n-3)*6*2359296,bytes=size,elf={k:sha(p/(k+'.elf')) for k in ('network','block8')})
files=['work/k1000/images.bin','results/resnet-1000/sample.csv','work/k1000/network.elf','work/build/spike-stock',
       'work/build/spike-approx','work/extensions/spike-baseline','work/extensions/spike-zero']
(out/'manifest.json').write_text(json.dumps(dict(models=models,files={p:sha(p) for p in files}),indent=2)+'\n')
