"""Regression checks for the two locally supplied A2D configurations."""
from functools import partial

import numpy as np
import pytest
import torch

import jrl.robot as robot_module
from jrl.robots import get_robot
from jrl.urdf_utils import get_urdf_filepath_w_filenames_updated
from ikflow.ikflow_solver import IKFlowSolver
from ikflow.model import IkflowModelParameters
from ikflow.training.lt_model import IkfLitModel


@pytest.mark.parametrize("name,ndof", [("a2d_arm", 7), ("a2d", 9)])
def test_a2d_kinematics_sampling_and_training(tmp_path, monkeypatch, name, ndof):
    monkeypatch.setattr(
        robot_module, "get_urdf_filepath_w_filenames_updated",
        partial(get_urdf_filepath_w_filenames_updated, download_dir=str(tmp_path)),
    )
    robot = get_robot(name)
    assert robot.ndof == ndof
    assert robot.end_effector_link_name == "left_robotiq_arg2f_base_link"
    assert [robot._compound_collision_geometries[n].numElements() for n in
            ("base_link", "waist_lift_link", "waist_pitch_link")] == [2, 2, 4]
    x, poses = robot.sample_joint_angles_and_poses(16)
    predicted = robot.forward_kinematics(torch.tensor(x, dtype=torch.float32)).detach().cpu().numpy()
    np.testing.assert_allclose(predicted[:, :3], poses[:, :3], atol=1e-5)
    np.testing.assert_allclose(np.abs(np.sum(predicted[:, 3:] * poses[:, 3:], axis=1)), 1, atol=1e-5)
    assert not any(robot.config_self_collides(q) for q in x)
    params = IkflowModelParameters()
    params.dim_latent_space = ndof + 1
    params.nb_nodes = 2
    params.coeff_fn_internal_size = 32
    model = IkfLitModel(IKFlowSolver(params, robot), params, learning_rate=1e-4,
                       checkpoint_every=10, optimizer_name="adamw")
    loss, _, _ = model.ml_loss_fn((torch.tensor(x, dtype=torch.float32),
                                  torch.tensor(poses, dtype=torch.float32)))
    assert torch.isfinite(loss)
    loss.backward()
