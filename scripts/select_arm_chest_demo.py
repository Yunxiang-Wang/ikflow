"""Measure local checkpoint targets; run from the repository root."""
import json
from pathlib import Path
import numpy as np
import torch
from ikflow.utils import set_seed
from ikflow.model_loading import get_ik_solver
from ikflow.evaluation_utils import solution_pose_errors
from ikflow.config import DEVICE

set_seed()
solver, _ = get_ik_solver('a2d_arm_local')
demo_z = torch.randn(10, solver.network_width).to(DEVICE)
rng = np.random.default_rng(620)
root = Path('datasets/a2d_arm')
q = torch.load(root/'samples_te.pt__tag0=non-self-colliding', map_location='cpu', weights_only=True).numpy()
p = torch.load(root/'endpoints_te.pt__tag0=non-self-colliding', map_location='cpu', weights_only=True).numpy()
mask = (p[:,0]>.34)&(p[:,0]<.65)&(abs(p[:,1])<.16)&(p[:,2]>.52)&(p[:,2]<.71)
ids=np.flatnonzero(mask)
c=torch.linspace(0,2400,64,device=DEVICE)[:,None]*.75
i=torch.arange(solver.network_width,device=DEVICE)[None,:]
z=.5*torch.cos(c/25+2*torch.pi*i/solver.network_width)-.5*torch.cos(c/100+2*torch.pi*i/solver.network_width)+.25*torch.sin(c/(100+i*100))

@torch.inference_mode()
def errors(poses, latents):
    poses=torch.as_tensor(poses,device=DEVICE,dtype=torch.float32)
    targets=poses.repeat_interleave(len(latents),dim=0)
    zs=latents.repeat(len(poses),1)
    es=[]; aa=[]
    for k in range(0,len(targets),512):
        t=targets[k:k+512]
        out=solver.generate_ik_solutions(t,latent=zs[k:k+512])
        e,a=solution_pose_errors(solver.robot,out,t)
        es.append(e.cpu().numpy()*1000);aa.append(a.cpu().numpy()*180/np.pi)
    return np.concatenate(es).reshape(len(poses),-1),np.concatenate(aa).reshape(len(poses),-1)

e,a=errors(p[ids],z)
score=e.mean(1)+2*a.mean(1)+.15*np.quantile(e,.95,axis=1)
rank=np.argsort(score)
print('FIXED',[(int(ids[k]),round(float(e[k].mean()),2),round(float(a[k].mean()),2)) for k in rank[:10]],flush=True)
best=int(ids[rank[0]])
theta=np.linspace(0,2*np.pi,121)
limits=np.array(solver.robot.actuated_joints_limits)
paths=[]
for idx in ids[rank[:12]]:
    for trial in range(14):
        amp=rng.uniform(.07,.32,7)
        d=rng.normal(size=(2,7))*amp
        joints=q[idx]+np.sin(theta)[:,None]*d[0]+(1-np.cos(theta))[:,None]*d[1]
        if np.any(joints<limits[:,0]) or np.any(joints>limits[:,1]): continue
        with torch.inference_mode():
            poses=solver.robot.forward_kinematics(torch.tensor(joints,device=DEVICE,dtype=torch.float32)).cpu().numpy()
        if not np.all((poses[:,0]>.30)&(poses[:,0]<.70)&(abs(poses[:,1])<.23)&(poses[:,2]>.45)&(poses[:,2]<.78)): continue
        length=np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1).sum()
        if length<.20: continue
        paths.append((idx,joints,poses,float(length)))
print('PATH CANDIDATES',len(paths),flush=True)
scored=[]
for n,(idx,joints,poses,length) in enumerate(paths):
    e1,a1=errors(poses[::6],demo_z)
    quality=float(e1.mean()+2*a1.mean())
    scored.append((quality,length,n,float(e1.mean()),float(a1.mean())))
scored.sort(key=lambda v:v[0]/(min(v[1],.8)**.4))
print('PATH RANK',scored[:12],flush=True)
chosen=None
for s in scored:
    path=paths[s[2]]
    if not any(solver.robot.config_self_collides(x) for x in path[1]):
        chosen=path;break
if chosen is None: raise RuntimeError('No collision-free candidate loop')
idx,joints,poses,length=chosen
for j in range(1,len(poses)):
    if np.dot(poses[j-1,3:],poses[j,3:])<0: poses[j,3:]*=-1
poses[-1]=poses[0];joints[-1]=joints[0]
holdout=torch.as_tensor(rng.normal(size=(64,solver.network_width)),device=DEVICE,dtype=torch.float32)
def metrics(poses,latents):
    ee,aa=errors(poses,latents)
    return dict(mean_mm=float(ee.mean()),p95_mm=float(np.quantile(ee,.95)),mean_deg=float(aa.mean()),p95_deg=float(np.quantile(aa,.95)))
c_full=torch.arange(2400,device=DEVICE)[:,None]*.75
z_full=.5*torch.cos(c_full/25+2*torch.pi*i/solver.network_width)-.5*torch.cos(c_full/100+2*torch.pi*i/solver.network_width)+.25*torch.sin(c_full/(100+i*100))
report=dict(fixed_test_row=best,fixed_pose=p[best].tolist(),test_row=int(idx),cycle_seconds=36,poses=poses.tolist(),reference_joints=joints.tolist(),length_m=length,xyz_min=poses[:,:3].min(0).tolist(),xyz_max=poses[:,:3].max(0).tolist(),fixed_waveform=metrics(p[best:best+1],z_full),fixed_holdout=metrics(p[best:best+1],holdout),path_demo=metrics(poses,demo_z),path_holdout=metrics(poses[::6],holdout),reference_collision_free=True)
Path('ikflow/demo_targets/a2d_arm_low_error.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('RESULT',json.dumps({k:v for k,v in report.items() if k not in ('poses','reference_joints')}),flush=True)
