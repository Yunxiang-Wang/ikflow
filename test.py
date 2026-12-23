# from jrl.robots import Robot
# from dataclasses import dataclass

# @dataclass
# class A:
#     A: str="11"
#     c: int=1
# obj = A()
# print(obj.__dict__)  # 空字典，存在
# obj.__dict__.update({"c":2})
# print(obj.__dict__)


# from ikflow.model import IkflowModelParameters

# print(IkflowModelParameters())

from pathlib import Path
import torch

path = (
    Path.home()
    / ".cache/ikflow/datasets/a2d"
    / "samples_te.pt__tag0=non-self-colliding"
)

data = torch.load(path, map_location="cpu", weights_only=True)

print("数据形状：", data.shape)
print("数据类型：", data.dtype)
print("前 5 行：\n", data[:5])