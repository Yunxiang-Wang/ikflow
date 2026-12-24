# A2D 左臂数据集与训练

机器人来自 `Jrl/jrl/urdfs/a2d/A2D.urdf`，使用原 URDF 的关节限位。

| robot_name | 自由度 | 可动关节 | 默认网络维度 |
| --- | --- | --- | --- |
| a2d_arm | 7 | 左臂 7 关节 | 8 |
| a2d | 9 | 腰部升降、腰部俯仰、左臂 7 关节 | 10 |

两者的位姿均在 `base_link` 坐标系中，末端是 `left_robotiq_arg2f_base_link`（夹爪安装基座，不是指尖 TCP）。右臂、头部、夹爪关节固定为零；`a2d_arm` 的腰部也固定为零。腰部旋转在该 URDF 中是 pitch，不是 yaw。

## 先生成数据集

在项目根目录、已激活的虚拟环境运行：

```powershell
python scripts/build_dataset.py --robot_name=a2d_arm --training_set_size=10000 --test_set_size=500 --only_non_self_colliding
python scripts/build_dataset.py --robot_name=a2d --training_set_size=10000 --test_set_size=500 --only_non_self_colliding
```

默认数据位置为 `%USERPROFILE%/.cache/ikflow/datasets/<robot_name>/`。同名数据文件会被覆盖。正式训练时可增大训练集；默认测试集为 15000。

## 再训练

以下是小规模起步配置，每个机器人分别训练：

```powershell
python scripts/train.py --robot_name=a2d_arm --batch_size=64 --coeff_fn_internal_size=256 --n_epochs=10 --val_set_size=50 --eval_every=100 --checkpoint_every=100 --disable_wandb
python scripts/train.py --robot_name=a2d --batch_size=64 --coeff_fn_internal_size=256 --n_epochs=10 --val_set_size=50 --eval_every=100 --checkpoint_every=100 --disable_wandb
```

训练需要 CUDA。网络维度自动按自由度选择；显式指定 `--dim_latent_space` 时不能小于机器人自由度。`--eval_every` 不应大于每轮批次数（向下取整的训练样本数 / batch_size）。上面的参数用于验证流程，不代表已调优的训练配置。显存不足时先减小 batch_size 或 coeff_fn_internal_size。

检查点保存在 `%USERPROFILE%/.cache/ikflow/training_logs/`。训练生成的是新模型，不会自动成为 `model_descriptions.yaml` 中的预训练模型。

## 碰撞与验证范围

- 使用 URDF 碰撞几何，保留基座和腰部的全部多个碰撞体；没有借用 Fetch 的碰撞胶囊。
- 忽略刚性/零位固定组件内部、直接相连组件之间，以及夹爪闭链枢轴处的内部接触。
- 默认额外忽略 `arm_left_link2` 与 `waist_pitch_link`、`base_link` 与 `waist_pitch_link` 两对碰撞；两对之外的非相邻组件碰撞仍会过滤。这两对不保证无碰撞。`a2d` 中腰部也参与运动。
- 无需额外模式参数或标签。重新生成同名同标签数据会覆盖旧数据，旧数据不会因代码修改自动扩大关节覆盖范围。
- 数据集不含环境障碍物检查；URDF 碰撞形状和固定姿态需要与实际设备一致。
- 已检查两版本的 Klampt / PyTorch 正运动学一致性、小样本数据保存、GPU 单轮训练和验证。未启动正式训练或评估训练收敛质量。
