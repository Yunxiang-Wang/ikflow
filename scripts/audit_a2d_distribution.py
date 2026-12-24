from pathlib import Path
from functools import partial
from collections import Counter
import tempfile,json
import numpy as np,torch
import jrl.robot as rm
from jrl.robots import get_robot
from jrl.urdf_utils import get_urdf_filepath_w_filenames_updated
np.random.seed(2026)
x=torch.load(Path.home()/'.cache/ikflow/datasets/a2d/samples_tr.pt__tag0=non-self-colliding',map_location='cpu',weights_only=True).numpy()
with tempfile.TemporaryDirectory() as d:
 rm.get_urdf_filepath_w_filenames_updated=partial(get_urdf_filepath_w_filenames_updated,download_dir=d)
 r=get_robot('a2d');limits=np.array(r.actuated_joints_limits);raw=r.sample_joint_angles(6000,joint_limit_eps=.004363323129985824)
 accepted=[];pairs=Counter(); contact_sets=[]
 for q in raw:
  r.set_klampt_robot_config(q)
  contacts=list(r._klampt_collision_checker.robotSelfCollisions(r._klampt_robot))
  contact_sets.append(set(tuple(sorted((a.getName(),b.getName()))) for a,b in contacts))
  accepted.append(not contacts)
  pairs.update(set(tuple(sorted((a.getName(),b.getName()))) for a,b in contacts))
 ok=np.array(accepted)
 lines=['# A2D 关节覆盖与碰撞筛选审计','','训练集样本数：'+str(len(x))+'。重新从当前 URDF 限位独立均匀采样 6000 组，种子 2026；采用与构建数据相同的边界余量和当前碰撞规则。','','新采样接受率：'+f'{ok.mean()*100:.2f}% ({ok.sum()}/6000)'+'。','','| 关节 | URDF范围 | 数据范围 | 范围覆盖率 | 40箱非空数 | 分布CV |','|---|---|---|---:|---:|---:|']
 results=[]
 for i,name in enumerate(r.actuated_joint_names):
  lo,hi=limits[i];hist,edges=np.histogram(x[:,i],bins=40,range=(lo,hi));before,_=np.histogram(raw[:,i],bins=edges);after,_=np.histogram(raw[ok,i],bins=edges)
  row={'joint':name,'limits':[lo,hi],'min':float(x[:,i].min()),'max':float(x[:,i].max()),'quantiles':np.quantile(x[:,i],[.01,.5,.99]).tolist(),'hist':hist.tolist(),'edges':edges.tolist(),'probe_before':before.tolist(),'probe_accepted':after.tolist()};results.append(row)
  factor=1 if i==0 else 180/np.pi;unit='m' if i==0 else 'deg'
  lines.append(f'| {name} | {lo*factor:.2f} .. {hi*factor:.2f} {unit} | {row["min"]*factor:.2f} .. {row["max"]*factor:.2f} | {(row["max"]-row["min"])/(hi-lo)*100:.1f}% | {np.count_nonzero(hist)}/40 | {hist.std()/hist.mean():.3f} |')
 lines+=['','CV 为40个等宽箱计数的标准差/均值；小表示边际分布接近均匀。边界余量会让范围略小于URDF。','', '## 当前碰撞筛选最常见的连杆对','','同一配置可有多对碰撞，计数不能相加作为拒绝配置数。','']
 for pair,n in pairs.most_common(15):lines.append(f'- {pair[0]} ↔ {pair[1]}: {n}/6000')
 lines+=['','## 分箱筛选接受率','','以下为腰部俯仰和左臂第2关节，按当前URDF全范围分成10箱；各箱重新统计，不是网络预测。','']
 for i in [1,3]:
  h,e=np.histogram(raw[:,i],10,range=limits[i]);a,_=np.histogram(raw[ok,i],bins=e)
  lines.append(r.actuated_joint_names[i])
  for k in range(10):lines.append(f'- {np.rad2deg(e[k]):.1f}° .. {np.rad2deg(e[k+1]):.1f}°: {a[k]}/{h[k]} ({100*a[k]/max(h[k],1):.1f}%)')
 lines+=['','## Counterfactual acceptance (diagnosis only; collision rules unchanged)','']
 suspect=[tuple(sorted(('arm_left_link2','waist_pitch_link'))),tuple(sorted(('base_link','waist_pitch_link')))]
 for removed in [{suspect[0]},{suspect[1]},set(suspect)]:
  mask=np.array([not (contacts-removed) for contacts in contact_sets])
  lines.append(f'- Ignoring {sorted(removed)}: {mask.sum()}/6000 ({mask.mean()*100:.2f}%)')
 Path('A2D_COLLISION_AUDIT.md').write_text('\n'.join(lines),encoding='utf-8')
 Path('a2d_collision_audit.json').write_text(json.dumps({'samples':len(x),'probe_count':len(raw),'accepted':int(ok.sum()),'joints':results,'collision_pairs':[{'pair':p,'count':n} for p,n in pairs.most_common()]},indent=2))
 print('Audit saved to A2D_COLLISION_AUDIT.md',flush=True)
