from pathlib import Path
import json, numpy as np,torch,tempfile
from functools import partial
import jrl.robot as rm
from jrl.robots import get_robot
from jrl.urdf_utils import get_urdf_filepath_w_filenames_updated
out=[];rng=np.random.default_rng(2027)
with tempfile.TemporaryDirectory() as d:
 rm.get_urdf_filepath_w_filenames_updated=partial(get_urdf_filepath_w_filenames_updated,download_dir=d)
 for name,root in [('a2d_arm',Path('datasets/a2d_arm')),('a2d',Path.home()/'.cache/ikflow/datasets/a2d')]:
  r=get_robot(name);limits=np.array(r.actuated_joints_limits);out.append('\nROBOT '+name)
  for split in ['tr','te']:
   x=torch.load(root/f'samples_{split}.pt__tag0=non-self-colliding',map_location='cpu',weights_only=True,mmap=True).numpy()
   p=torch.load(root/f'endpoints_{split}.pt__tag0=non-self-colliding',map_location='cpu',weights_only=True,mmap=True).numpy()
   invalid=0;badnorm=0;limitbad=0;normmax=0
   for start in range(0,len(x),100000):
    a=x[start:start+100000];b=p[start:start+100000];invalid+=int((~np.isfinite(a)).sum()+(~np.isfinite(b)).sum());err=np.abs(np.linalg.norm(b[:,3:],axis=1)-1);badnorm+=int((err>1e-4).sum());normmax=max(normmax,float(err.max()));limitbad+=int(np.any((a<limits[:,0]-1e-5)|(a>limits[:,1]+1e-5),axis=1).sum())
   out.append(f'{split}: shape {x.shape}/{p.shape}; nonfinite={invalid}; norm_max={normmax}; badnorm={badnorm}; limitbad={limitbad}')
   if split=='tr':
    for i,joint in enumerate(r.actuated_joint_names):
     vals=x[:,i];hist,_=np.histogram(vals,40,range=limits[i]);out.append(f'{joint}: limit={limits[i].tolist()} range={[float(vals.min()),float(vals.max())]} nonempty={np.count_nonzero(hist)}/40 CV={hist.std()/hist.mean():.4f}')
   idx=rng.choice(len(x),min(1000,len(x)),replace=False);q=x[idx].copy();expected=p[idx].copy();actual=r.forward_kinematics_klampt(q)
   pos=np.linalg.norm(actual[:,:3]-expected[:,:3],axis=1)*1000
   dot=np.clip(np.abs(np.sum(actual[:,3:]*expected[:,3:],axis=1)),0,1);ang=np.rad2deg(2*np.arccos(dot))
   collisions=sum(r.config_self_collides(v) for v in q[:200])
   out.append(f'{split}: FK1000 mean/max mm={pos.mean()}/{pos.max()}; angle mean/max deg={ang.mean()}/{ang.max()}; current collisions={collisions}/200')
   if split=='tr':train_rows=q[:200].copy()
   else:
    overlap=sum(any(np.array_equal(v,t) for t in train_rows) for v in q[:200]);out.append(f'200x200 sampled exact joint overlaps={overlap}')
text='\n'.join(out);Path('DATASET_DIAGNOSIS.txt').write_text(text,encoding='utf-8');print(text,flush=True)
