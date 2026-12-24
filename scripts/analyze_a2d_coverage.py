from pathlib import Path
import json, tempfile
from functools import partial
import numpy as np
import torch
import jrl.robot as rm
from jrl.urdf_utils import get_urdf_filepath_w_filenames_updated
from ikflow.model_loading import get_ik_solver
from ikflow.evaluation_utils import solution_pose_errors

def main():
 torch.manual_seed(123); np.random.seed(123)
 root=Path.home()/'.cache/ikflow/datasets/a2d'
 x=torch.load(root/'samples_tr.pt__tag0=non-self-colliding',map_location='cpu',weights_only=True).numpy()
 quantiles=np.quantile(x,[0,.01,.5,.99,1],axis=0)
 with tempfile.TemporaryDirectory() as directory:
  rm.get_urdf_filepath_w_filenames_updated=partial(get_urdf_filepath_w_filenames_updated,download_dir=directory)
  solver,h=get_ik_solver('a2d_local_step48000');r=solver.robot
  subset=x[np.random.choice(len(x),1500,replace=False)]
  limits=np.asarray(r.actuated_joints_limits);width=quantiles[3]-quantiles[1]
  centers=[]
  # Representative low/middle/high waist configurations, not chosen by prediction error.
  for target in [.15,.5,.85]:
   normalized=(subset-quantiles[1])/np.maximum(width,1e-6)
   score=(normalized[:,0]-target)**2+(normalized[:,1]-.5)**2+.03*np.mean((normalized[:,2:]-.5)**2,axis=1)
   for index in np.argsort(score):
    q=subset[index]
    phase=np.linspace(0,2*np.pi,121)
    amplitude=.025*width
    trajectory=q+np.sin(phase[:,None]+np.arange(r.ndof)[None,:]*.55)*amplitude
    trajectory=np.clip(trajectory,limits[:,0]+1e-4,limits[:,1]-1e-4)
    if all(not r.config_self_collides(row) for row in trajectory):
     centers.append(trajectory);break
   else:raise RuntimeError('No collision-free candidate trajectory')
  results=[]
  for i,trajectory in enumerate(centers):
   targets=r.forward_kinematics(torch.tensor(trajectory,dtype=torch.float32)).detach()
   for j in range(1,len(targets)):
    if torch.dot(targets[j-1,3:],targets[j,3:])<0:targets[j,3:]*=-1
   # 10 latent samples at each of 25 evenly spaced points.
   sample=targets[::5].repeat_interleave(10,dim=0)
   solutions=solver.generate_ik_solutions(sample)
   e,a=solution_pose_errors(r,solutions,sample)
   entry={'name':f'coverage_{i+1}','poses':targets.cpu().tolist(),'reference_joints':trajectory.tolist(),'mean_mm':e.mean().item()*1000,'p95_mm':torch.quantile(e,.95).item()*1000,'mean_deg':torch.rad2deg(a).mean().item()}
   results.append(entry);print(entry['name'],entry['mean_mm'],entry['mean_deg'],flush=True)
  report={'model':'a2d_local_step48000','joint_names':r.actuated_joint_names,'joint_quantiles':quantiles.tolist(),'trajectories':results}
  output = Path(__file__).resolve().parents[1] / 'ikflow/demo_targets/a2d_demo_targets.json'
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(report,indent=2), encoding='utf-8')
  lines=['# A2D 数据覆盖与演示轨迹','', '训练集全部样本分位数；升降单位 m，其余 rad。','', '| 关节 | min | P1 | median | P99 | max |','|---|---:|---:|---:|---:|---:|']
  for name,values in zip(r.actuated_joint_names,quantiles.T):lines.append('| '+name+' | '+' | '.join(f'{v:.4f}' for v in values)+' |')
  lines+=['','轨迹按腰部低/中/高位置选择，不按模型误差筛选；围绕真实训练样本在各关节 P1–P99 范围的 ±2.5% 内变化。121 个参考关节配置全部通过当前 Klampt 自碰撞检查。目标由 FK 产生，姿态随轨迹变化。','', '| 轨迹 | 平均位置 mm | P95位置 mm | 平均角度 ° |','|---|---:|---:|---:|']
  for e in results:lines.append(f"| {e['name']} | {e['mean_mm']:.2f} | {e['p95_mm']:.2f} | {e['mean_deg']:.2f} |")
  lines+=['','误差使用当前 48000 步模型，每条轨迹 25 个目标，每目标 10 个随机解。参考轨迹无碰撞不代表网络生成的解无碰撞。这些局部轨迹不覆盖整个关节空间，也不保证满足实际速度/加速度约束。']
  Path('A2D_COVERAGE.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':main()
