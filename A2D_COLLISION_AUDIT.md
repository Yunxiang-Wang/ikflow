# A2D 关节覆盖与碰撞筛选审计

训练集样本数：2500000。重新从当前 URDF 限位独立均匀采样 6000 组，种子 2026；采用与构建数据相同的边界余量和当前碰撞规则。

新采样接受率：2.70% (162/6000)。

| 关节 | URDF范围 | 数据范围 | 范围覆盖率 | 40箱非空数 | 分布CV |
|---|---|---|---:|---:|---:|
| idx01_waist_lift_joint | 0.00 .. 0.55 m | 0.00 .. 0.55 | 98.4% | 40/40 | 0.070 |
| idx02_waist_pitch_joint | 0.00 .. 90.00 deg | 0.25 .. 37.06 | 40.9% | 17/40 | 1.180 |
| idx05_left_arm_joint1 | -179.91 .. 179.91 deg | -179.66 .. 179.66 | 99.9% | 40/40 | 0.009 |
| idx06_left_arm_joint2 | -119.75 .. 84.80 deg | -7.96 .. 7.96 | 7.8% | 4/40 | 3.353 |
| idx07_left_arm_joint3 | -177.62 .. 177.62 deg | -177.37 .. 177.37 | 99.9% | 40/40 | 0.006 |
| idx08_left_arm_joint4 | -84.80 .. 84.80 deg | -84.55 .. 84.55 | 99.7% | 40/40 | 0.013 |
| idx09_left_arm_joint5 | -177.62 .. 177.62 deg | -177.37 .. 177.37 | 99.9% | 40/40 | 0.008 |
| idx10_left_arm_joint6 | -91.67 .. 91.67 deg | -91.42 .. 91.42 | 99.7% | 40/40 | 0.012 |
| idx11_left_arm_joint7 | -177.62 .. 177.62 deg | -177.37 .. 177.37 | 99.9% | 40/40 | 0.008 |

CV 为40个等宽箱计数的标准差/均值；小表示边际分布接近均匀。边界余量会让范围略小于URDF。

## 当前碰撞筛选最常见的连杆对

同一配置可有多对碰撞，计数不能相加作为拒绝配置数。

- arm_left_link2 ↔ waist_pitch_link: 5534/6000
- base_link ↔ waist_pitch_link: 3611/6000
- arm_left_link3 ↔ waist_pitch_link: 684/6000
- arm_left_link6 ↔ base_link: 275/6000
- arm_left_link5 ↔ base_link: 226/6000
- arm_left_link4 ↔ base_link: 222/6000
- base_link ↔ left_robotiq_arg2f_base_link: 170/6000
- arm_left_link3 ↔ base_link: 134/6000
- arm_left_link7 ↔ base_link: 127/6000
- arm_left_link4 ↔ waist_lift_link: 122/6000
- arm_left_link4 ↔ waist_pitch_link: 121/6000
- base_link ↔ left_robotiq_right_inner_knuckle: 112/6000
- base_link ↔ left_robotiq_left_inner_knuckle: 104/6000
- arm_left_link3 ↔ waist_lift_link: 100/6000
- base_link ↔ left_robotiq_right_outer_finger: 96/6000

## 分箱筛选接受率

以下为腰部俯仰和左臂第2关节，按当前URDF全范围分成10箱；各箱重新统计，不是网络预测。

idx02_waist_pitch_joint
- 0.0° .. 9.0°: 52/589 (8.8%)
- 9.0° .. 18.0°: 32/598 (5.4%)
- 18.0° .. 27.0°: 37/568 (6.5%)
- 27.0° .. 36.0°: 36/580 (6.2%)
- 36.0° .. 45.0°: 5/631 (0.8%)
- 45.0° .. 54.0°: 0/583 (0.0%)
- 54.0° .. 63.0°: 0/654 (0.0%)
- 63.0° .. 72.0°: 0/617 (0.0%)
- 72.0° .. 81.0°: 0/566 (0.0%)
- 81.0° .. 90.0°: 0/614 (0.0%)
idx06_left_arm_joint2
- -119.7° .. -99.3°: 0/620 (0.0%)
- -99.3° .. -78.8°: 0/577 (0.0%)
- -78.8° .. -58.4°: 0/590 (0.0%)
- -58.4° .. -37.9°: 0/590 (0.0%)
- -37.9° .. -17.5°: 0/537 (0.0%)
- -17.5° .. 3.0°: 108/589 (18.3%)
- 3.0° .. 23.4°: 54/626 (8.6%)
- 23.4° .. 43.9°: 0/636 (0.0%)
- 43.9° .. 64.3°: 0/649 (0.0%)
- 64.3° .. 84.8°: 0/586 (0.0%)

## Counterfactual acceptance (diagnosis only; collision rules unchanged)

- Ignoring [('arm_left_link2', 'waist_pitch_link')]: 2011/6000 (33.52%)
- Ignoring [('base_link', 'waist_pitch_link')]: 466/6000 (7.77%)
- Ignoring [('arm_left_link2', 'waist_pitch_link'), ('base_link', 'waist_pitch_link')]: 5079/6000 (84.65%)