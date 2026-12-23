import argparse
from contextlib import contextmanager
import os
from pathlib import Path

import jrl

from ikflow import visualizations
from ikflow.utils import set_seed
from ikflow.model_loading import MODEL_DESCRIPTIONS, get_ik_solver

set_seed()

VIS_FN_ARGUMENTS = {"oscillate_target": {"nb_sols": 10, "fixed_latent": True}, "oscillate_latent": {}}


@contextmanager
def _model_texture_directory(model_name):
    """Resolve Fetch's relative texture names while Klampt loads its meshes."""
    robot_name = MODEL_DESCRIPTIONS[model_name]["robot_name"]#model_descriptions.yaml配置
    if robot_name not in ("fetch", "fetch_arm"):
        yield
        return
    mesh_directory = Path(jrl.__file__).resolve().parent / "urdfs" / "fetch" / "meshes"
    previous_directory = Path.cwd()
    try:
        os.chdir(mesh_directory)
        yield
    finally:
        os.chdir(previous_directory)

""" Example usage. Note that `model_name` should match an entry in `model_descriptions.yaml`

# Panda
uv run python scripts/visualize.py --model_name=panda__full__lp191_5.25m --demo_name=oscillate_latent
uv run python scripts/visualize.py --model_name=panda__full__lp191_5.25m --demo_name=oscillate_target

# Rizon4
uv run python scripts/visualize.py --model_name rizon4__snowy-brook-208__global_step=2.75M --demo_name=oscillate_latent
uv run python scripts/visualize.py --model_name rizon4__snowy-brook-208__global_step=2.75M --demo_name=oscillate_target

# Fetch
uv run python scripts/visualize.py --model_name=fetch__large__ns183_9.75m --demo_name=oscillate_latent
uv run python scripts/visualize.py --model_name=fetch__large__ns183_9.75m --demo_name=oscillate_target

# FetchArm
uv run python scripts/visualize.py --model_name=fetch_arm__large__mh186_9.25m --demo_name=oscillate_latent
uv run python scripts/visualize.py --model_name=fetch_arm__large__mh186_9.25m --demo_name=oscillate_target
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="评估")
    parser.add_argument("--model_name", type=str, help="Name of the saved model to look for in model_descriptions.yaml")
    parser.add_argument("--demo_name", type=str, 
                        choices=['oscillate_latent', 'oscillate_target'],
                        help="One of ['oscillate_latent', 'oscillate_target']，显示模式" \
                        "oscillate_target目标位姿不断变化，" \
                        "oscillate_latent目标位姿保持不变")
    args = parser.parse_args()

    #获取解算器和权重
    with _model_texture_directory(args.model_name):
        ik_solver, hyper_parameters = get_ik_solver(args.model_name)

    fn = getattr(visualizations, args.demo_name)#类比于fn = visualizations.oscillate_latent
    fn(ik_solver, **VIS_FN_ARGUMENTS[args.demo_name])
