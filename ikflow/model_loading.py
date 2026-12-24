from typing import Tuple, Optional, Dict
import yaml
import os
import torch
from urllib.request import urlretrieve

from jrl.robot import Robot
from jrl.robots import get_robot
from ikflow.utils import safe_mkdir, get_filepath
from ikflow.ikflow_solver import IKFlowSolver
from ikflow.model import IkflowModelParameters
from ikflow.config import MODELS_DIR

with open(get_filepath("model_descriptions.yaml"), "r", encoding="utf-8-sig") as f:
    MODEL_DESCRIPTIONS = yaml.safe_load(f)


def _assert_model_downloaded_correctly(filepath: str):
    filesize_bytes = os.path.getsize(filepath)
    filesize_mb = filesize_bytes * 0.000001  # Appriximate MB
    assert filesize_mb > 10, (
        f"Model weights saved at '{filepath}' has only {filesize_mb} MB - was it saved correctly? Tip: Check that the"
        " file is publically available on GCP."
    )


def get_all_model_names() -> Tuple[str]:
    """Return a tuple of the model names"""
    return tuple(MODEL_DESCRIPTIONS.keys())


def download_model(url: str, download_dir: Optional[str] = None) -> str:
    """Download the model at the url `url` to the given directory. download_dir defaults to MODELS_DIR

    Args:
        model_url (str): _description_
        download_dir (str): _description_
    """
    if download_dir is None:
        download_dir = MODELS_DIR
    safe_mkdir(download_dir)
    assert os.path.isdir(download_dir), f"Download directory {download_dir} does not exist"
    model_name = model_filename(url)
    save_filepath = os.path.join(download_dir, model_name)
    if os.path.isfile(save_filepath):
        _assert_model_downloaded_correctly(save_filepath)#判断文件是否是预期的大小，防止文件损坏
        return save_filepath
    urlretrieve(url, filename=save_filepath)  # returns (filename, headers)
    _assert_model_downloaded_correctly(save_filepath)
    return save_filepath


def model_filename(url: str) -> str:
    """Return the model alias given the url of the model (stored in google cloud presumably).

    Example input/output: https://storage.googleapis.com/ikflow_models/atlas_desert-sweep-6.pkl -> atlas_desert-sweep-6.pkl
    """
    return url.split("/")[-1]


def get_ik_solver(
    model_name: str, 
    robot: Optional[Robot] = None, 
    compile_model: Optional[Dict] = None
) -> Tuple[IKFlowSolver, IkflowModelParameters]:
    """Build and return the `IKFlowSolver` for the given model. The input `model_name` should match and index in `model_descriptions.yaml`

    Returns:
        Tuple[IKFlowSolver, IkflowModelParameters]: A `IKFlowSolver` solver and the corresponding
                                                            `IkflowModelParameters` parameters object
    """
    assert model_name in MODEL_DESCRIPTIONS, f"Model name '{model_name}' not found in model descriptions"
    model_weights_url = MODEL_DESCRIPTIONS[model_name].get("model_weights_url")
    robot_name = MODEL_DESCRIPTIONS[model_name]["robot_name"]
    hparams = MODEL_DESCRIPTIONS[model_name]
    assert isinstance(robot_name, str), f"robot_name must be a string, got {type(robot_name)}"
    assert isinstance(hparams, dict), f"model_hyperparameters must be a Dict, got {type(hparams)}"

    local_weights = hparams.get("model_weights_path")
    if local_weights is not None:
        model_weights_filepath = os.path.expanduser(local_weights)
        if not os.path.isabs(model_weights_filepath):
            model_weights_filepath = os.path.join(os.path.dirname(__file__), local_weights)
    else:
        model_weights_filepath = download_model(model_weights_url)
    assert os.path.isfile(model_weights_filepath), (
        f"File '{model_weights_filepath}' was not found. Unable to load model weights"
    )

    if robot is None:
        robot = get_robot(robot_name)
    assert robot.name == robot_name

    # Build IKFlowSolver and set weights
    hyper_parameters = IkflowModelParameters()
    checkpoint = None
    if model_weights_filepath.lower().endswith(".ckpt"):
        # Local training checkpoints contain an IkflowModelParameters object.
        checkpoint = torch.load(model_weights_filepath, map_location="cpu", weights_only=False)
        saved = checkpoint["hyper_parameters"]["base_hparams"]
        hyper_parameters.__dict__.update(saved if isinstance(saved, dict) else vars(saved))
    if checkpoint is None:
        hyper_parameters.__dict__.update(hparams)
    ik_solver = IKFlowSolver(hyper_parameters, robot, compile_model=compile_model)
    if checkpoint is None:
        ik_solver.load_state_dict(model_weights_filepath)
    else:
        state = _checkpoint_network_state(checkpoint)
        network = ik_solver.nn_model
        if ik_solver._do_compile_model:
            network = network._orig_mod
        network.load_state_dict(state, strict=True)
        ik_solver._model_weights_loaded = True
    return ik_solver, hyper_parameters


def _checkpoint_network_state(checkpoint):
    """Extract the network once from Lightning's duplicated solver/module state."""
    prefix = "nn_model."
    state = {
        key[len(prefix):].removeprefix("_orig_mod."): value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith(prefix)
    }
    if not state:
        raise ValueError("Checkpoint contains no nn_model weights")
    for name, value in state.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Checkpoint contains non-finite weights: {name}")
    return state


if __name__ == "__main__":
    ik_solver, hyper_parameters = get_ik_solver("panda_tpm")
