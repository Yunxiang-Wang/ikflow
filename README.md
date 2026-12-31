# IKFlow
A2D机器人逆运动学中的流量归一化


## 安装

### 环境准备
创建并激活虚拟环境
`conda create --name ikflow python==3.11`或者`python -m venv venv`
安装依赖
`pip install -r requirements.txt`
### 数据集准备
```shell
python scripts/build_dataset.py --robot_name=a2d_arm --training_set_size=25000000 --test_set_size=15000
python scripts/build_dataset.py --robot_name=a2d --training_set_size=25000000 --test_set_size=15000
```
数据集会生成在项目的`datasets/$robot_name/`文件夹下
### 下载预训练权重
hf download Yunxiang-Wang/ikflow --include "a2d/*" --local-dir ./model/a2d
hf download Yunxiang-Wang/ikflow --include "a2d_arm/*" --local-dir ./model/a2d_arm
## 推理

**> 用IKFlow为A2D生成大致的逆向运动学解**
腰部关节可动
```
python scripts/evaluate.py --testset_size=500 --model_name=a2d_local
```
腰部关节不可动
```
python scripts/evaluate.py --testset_size=500 --model_name=a2d_arm_local
```

**> Example 3: 可视化**
python scripts/visualize.py --model_name=a2d_local --demo_name=oscillate_target --target_name=coverage_2
python scripts/visualize.py --model_name=a2d_local --demo_name=oscillate_target --target_name=coverage_1
python scripts/visualize.py --model_name=a2d_local --demo_name=oscillate_latent --target_name=coverage_1
python scripts/visualize.py --model_name=a2d_arm_local --demo_name=oscillate_target
python scripts/visualize.py --model_name=a2d_arm_local --demo_name=oscillate_latent

## 训练新模型

```
python scripts/train.py --robot_name=panda --dim_latent_space=7 --learning_rate=0.0001 --eval_every=20000 --batch_size=128 --disable_wandb
python scripts/train.py --robot_name=a2d --n_epochs=20 --dim_latent_space=10 --learning_rate=0.0001 --eval_every=20000 --batch_size=512 --disable_wandb     
```