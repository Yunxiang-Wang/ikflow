from typing import List, Callable, Any
from time import sleep
from dataclasses import dataclass

from jrl.robot import Robot
from jrl.robots import Panda, Fetch, FetchArm, Rizon4, A2D, A2DArm
from klampt.math import so3
from klampt.model import coordinates, trajectory
from klampt import vis
from klampt import WorldModel
import numpy as np
import torch
import torch.optim

from ikflow.ikflow_solver import IKFlowSolver
from ikflow.config import DEVICE, DEFAULT_TORCH_DTYPE
from ikflow.evaluation_utils import solution_pose_errors


_OSCILLATE_LATENT_TARGET_POSES = {
    A2D.name: torch.tensor([0.41585225, 0.36653814, 0.74369377, 0.32892931, 0.47670484, -0.50546169, 0.63958305], dtype=DEFAULT_TORCH_DTYPE),
    A2DArm.name: torch.tensor([0.6361522079, -0.0211908277, 0.6958273053, 0.6414676905, 0.6830621362, 0.3166519999, 0.1472305954], dtype=DEFAULT_TORCH_DTYPE),
    Panda.name: torch.tensor([0.25, 0.65, 0.45, 1.0, 0.0, 0.0, 0.0], dtype=DEFAULT_TORCH_DTYPE),
    Fetch.name: torch.tensor([0.45, 0.65, 0.55, 1.0, 0.0, 0.0, 0.0], dtype=DEFAULT_TORCH_DTYPE),
    FetchArm.name: torch.tensor([0.6, 0.5, 0.75, 1.0, 0.0, 0.0, 0.0], dtype=DEFAULT_TORCH_DTYPE),
    Rizon4.name: torch.tensor([0.4, 0.4, 0.45, 1.0, 0.0, 0.0, 0.0], dtype=DEFAULT_TORCH_DTYPE),
}

_TARGET_POSE_FUNCTIONS = {
    A2D.name: lambda counter: torch.tensor(
        [0.41585225 + 0.02 * np.sin(counter / 50), 0.36653814, 0.74369377,
         0.32892931, 0.47670484, -0.50546169, 0.63958305], dtype=DEFAULT_TORCH_DTYPE
    ),
    A2DArm.name: lambda counter: _arm_low_error_target(counter),
    Panda.name: lambda counter: torch.tensor(
        [0.4 * np.sin(counter / 50), 0.6, 0.75, 0.7071068, -0.7071068, 0.0, 0.0], dtype=DEFAULT_TORCH_DTYPE
    ),
    Fetch.name: lambda counter: torch.tensor(
        [0.25 * np.sin(counter / 50) + 0.5, 0.5, 0.75, 1.0, 0.0, 0.0, 0.0], dtype=DEFAULT_TORCH_DTYPE
    ),
    FetchArm.name: lambda counter: torch.tensor(
        [0.6, 0.15 * np.sin(counter / 50) + 0.5, 0.75, 1.0, 0.0, 0.0, 0.0], dtype=DEFAULT_TORCH_DTYPE
    ),
    Rizon4.name: lambda counter: torch.tensor(
        [0.25 * np.sin(counter / 50) + 0.5, 0.5, 0.75, 1.0, 0.0, 0.0, 0.0], dtype=DEFAULT_TORCH_DTYPE
    ),
}

PI = np.pi


def _arm_low_error_target(counter):
    """Measured chest-front loop for the current arm checkpoint."""
    import json
    from pathlib import Path
    from time import monotonic

    if not hasattr(_arm_low_error_target, "poses"):
        data = json.loads((Path(__file__).parent / "demo_targets/a2d_arm_low_error.json").read_text(encoding="utf-8"))
        _arm_low_error_target.poses = torch.tensor(data["poses"], device=DEVICE, dtype=DEFAULT_TORCH_DTYPE)
        _arm_low_error_target.duration = float(data.get("cycle_seconds", 36.0))
    if counter == 0 or not hasattr(_arm_low_error_target, "start_time"):
        _arm_low_error_target.start_time = monotonic()
    poses = _arm_low_error_target.poses
    phase = ((monotonic() - _arm_low_error_target.start_time) % _arm_low_error_target.duration) / _arm_low_error_target.duration * (len(poses) - 1)
    index = int(phase)
    pose = torch.lerp(poses[index], poses[index + 1], phase - index)
    pose[3:] /= torch.linalg.vector_norm(pose[3:])
    return pose


def _coverage_target_function(name):
    """Replay dense FK target samples from the measured A2D coverage report."""
    import json
    from pathlib import Path

    report = json.loads((Path(__file__).parent / "demo_targets/a2d_demo_targets.json").read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in report["trajectories"]}
    if name not in entries:
        raise ValueError(f"Unknown target {name}; available: {list(entries)}")
    poses = torch.tensor(entries[name]["poses"], device=DEVICE, dtype=DEFAULT_TORCH_DTYPE)

    from time import monotonic

    start_time = monotonic()
    duration = float(report.get("cycle_seconds", 24.0))

    def target(counter):
        phase = 0.0 if counter == 0 else ((monotonic() - start_time) % duration) / duration * (len(poses) - 1)
        index = int(phase)
        pose = torch.lerp(poses[index], poses[index + 1], phase - index)
        pose[3:] = pose[3:] / torch.linalg.vector_norm(pose[3:])
        return pose

    return target


def _defer_screen_labels(scene):
    """Draw overlay text after geometry, avoiding Qt painter/OpenGL interleaving."""
    render_screen = scene.renderScreenGL

    class DeferredTextWindow:
        def __init__(self, window):
            self.window = window
            self.labels = []

        def __getattr__(self, name):
            return getattr(self.window, name)

        def draw_text(self, *args, **kwargs):
            # Klampt normally takes the text color from the current GL state.
            from OpenGL import GL

            if kwargs.get("color") is None and len(args) < 4:
                kwargs["color"] = GL.glGetFloatv(GL.GL_CURRENT_COLOR).tolist()
            self.labels.append((args, kwargs))

    def render_screen_with_deferred_text(view, window):
        deferred = DeferredTextWindow(window)
        render_screen(view, deferred)
        for args, kwargs in deferred.labels:
            window.draw_text(*args, **kwargs)

    scene.renderScreenGL = render_screen_with_deferred_text


def _plot_pose(name: str, pose: np.ndarray | torch.Tensor, hide_label: bool = False):
    # Klampt's native projection interface requires Python sequences.
    if isinstance(pose, torch.Tensor):
        pose = pose.detach().cpu().tolist()
    else:
        pose = np.asarray(pose).tolist()
    vis.add(
        name,
        coordinates.Frame(name=name, worldCoordinates=(so3.from_quaternion(pose[3:]), pose[0:3])),
        hide_label=hide_label,
    )


def _run_demo(
    robot: Robot,
    n_worlds: int,
    setup_fn: Callable[[List[WorldModel]], None],
    loop_fn: Callable[[List[WorldModel], Any], None],
    viz_update_fn: Callable[[List[WorldModel], Any], None],
    demo_state: Any = None,
    time_p_loop: float = 2.5,
    title: str = "Anonymous demo",
    main_thread: bool = False,
):
    """Internal function for running a demo."""
    worlds = [robot.klampt_world_model]
    if robot.name in ("a2d", "a2d_arm"):
        # Keep the collision world intact; load a separate world for visual meshes.
        import tempfile
        import xml.etree.ElementTree as ET
        from pathlib import Path

        root = ET.parse(robot.urdf_filepath_absolute).getroot()
        options = root.find("klampt")
        if options is None:
            options = ET.SubElement(root, "klampt")
        options.set("use_vis_geom", "1")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a2d_visual.urdf"
            ET.ElementTree(root).write(path)
            visual_world = WorldModel()
            visual_world.loadRobot(str(path))
            if visual_world.numRobots() != 1:
                raise RuntimeError("Failed to load A2D visual meshes")
        worlds = [visual_world]
    if n_worlds > 1:
        for _ in range(n_worlds - 1):
            worlds.append(worlds[0].copy())

    vis.init()
    _defer_screen_labels(vis.scene())
    vis.add("coordinates", coordinates.manager())
    background_color = (1, 1, 1, 0.7)
    vis.setBackgroundColor(background_color[0], background_color[1], background_color[2], background_color[3])
    size = 5
    for x0 in range(-size, size + 1):
        for y0 in range(-size, size + 1):
            vis.add(
                f"floor_{x0}_{y0}",
                trajectory.Trajectory([1, 0], [(-size, y0, 0), (size, y0, 0)]),
                color=(0.75, 0.75, 0.75, 1.0),
                width=2.0,
                hide_label=True,
                pointSize=0,
            )
            vis.add(
                f"floor_{x0}_{y0}2",
                trajectory.Trajectory([1, 0], [(x0, -size, 0), (x0, size, 0)]),
                color=(0.75, 0.75, 0.75, 1.0),
                width=2.0,
                hide_label=True,
                pointSize=0,
            )
    setup_fn(worlds)

    vis.setWindowTitle(title)
    if main_thread:
        from time import monotonic

        next_update = [0.0]

        def tick():
            now = monotonic()
            if now < next_update[0]:
                return
            loop_fn(worlds, demo_state)
            viz_update_fn(worlds, demo_state)
            next_update[0] = now + time_p_loop

        vis.loop(callback=tick)
        return
    vis.show()
    while vis.shown():
        # Modify the world here. Do not modify the internal state of any visualization items outside of the lock
        vis.lock()
        try:
            loop_fn(worlds, demo_state)
        finally:
            vis.unlock()

        # Outside of the lock you can use any vis.X functions, including vis.setItemConfig() to modify the state of objects
        viz_update_fn(worlds, demo_state)
        sleep(time_p_loop)
    vis.kill()


def visualize_fk(ik_solver: IKFlowSolver, solver="klampt"):
    """Set the robot to a random config. Visualize the poses returned by fk"""
    assert solver in ["klampt", "batch_fk"]

    n_worlds = 1
    time_p_loop = 30
    title = "Visualize poses returned by FK"
    robot = ik_solver.robot

    def setup_fn(worlds):
        vis.add("robot", worlds[0].robot(0))

    def loop_fn(worlds, _demo_state):
        x_random = robot.sample_joint_angles(1)
        q_random = robot._x_to_qs(x_random)
        worlds[0].robot(0).setConfig(q_random[0])

        if solver == "klampt":
            fk = robot.forward_kinematics_klampt(x_random)
            ee_pose = fk[0, 0:7]
            vis.add("ee", (so3.from_quaternion(ee_pose[3:]), ee_pose[0:3]), length=0.15, width=2)
        else:
            # (B x 3*(n+1) )
            x_torch = torch.from_numpy(x_random).float().to(DEVICE)
            fk = robot.forward_kinematics(x_torch)
            ee_pose = fk[0, 0:3]
            vis.add("ee", (so3.identity(), ee_pose[0:3]), length=0.15, width=2)

    def viz_update_fn(worlds, _demo_state):
        return

    _run_demo(robot, n_worlds, setup_fn, loop_fn, viz_update_fn, time_p_loop=time_p_loop, title=title)


def oscillate_latent(ik_solver: IKFlowSolver, target_name=None):
    """Fixed end pose, oscillate through the latent space"""

    n_worlds = 2
    time_p_loop = 0.01
    time_dilation = 0.75
    title = "Fixed end pose with oscillation through the latent space"
    robot = ik_solver.robot
    target_pose = _OSCILLATE_LATENT_TARGET_POSES[robot.name]
    if target_name is not None:
        target_pose = _coverage_target_function(target_name)(0)
    rev_input = torch.zeros(1, ik_solver.network_width).to(DEVICE)

    def setup_fn(worlds):
        vis.add("robot", worlds[0].robot(0))

        # Axis
        vis.add("coordinates", coordinates.manager())
        _plot_pose("target_pose.", target_pose, hide_label=True)

        # Configure joint angle plot
        vis.addPlot("joint_vector")
        vis.setPlotDuration("joint_vector", 5)
        vis.setPlotRange("joint_vector", -PI, PI)

        # Configure joint angle plot
        vis.addPlot("latent_vector")
        vis.setPlotDuration("latent_vector", 5)
        vis.setPlotRange("latent_vector", -1.25, 1.25)

    @dataclass
    class DemoState:
        counter: int
        last_joint_vector: np.ndarray
        last_latent: np.ndarray

    def loop_fn(worlds, _demo_state):
        for i in range(ik_solver.network_width):
            counter = time_dilation * _demo_state.counter
            offset = 2 * PI * i / ik_solver.network_width
            rev_input[0, i] = (
                0.5 * np.cos(counter / 25 + offset)
                - 0.5 * np.cos(counter / 100 + offset)
                + 0.25 * np.sin(counter / (100 + i * 100))
            )
        _demo_state.last_latent = rev_input.detach().cpu().numpy()[0]

        # Get solutions to pose of random sample
        solutions = ik_solver.generate_ik_solutions(target_pose, 1, latent=rev_input)
        solutions = solutions.detach().cpu().numpy()
        # qs = robot._x_to_qs(solutions)
        robot.set_klampt_robot_config(solutions[0])
        worlds[0].robot(0).setConfig(robot._klampt_robot.getConfig())

        # Update _demo_state
        _demo_state.counter += 1
        _demo_state.last_joint_vector = solutions[0]

    def viz_update_fn(worlds, _demo_state):
        del worlds
        for i in range(3):
            vis.logPlot("joint_vector", f"joint_{i}", _demo_state.last_joint_vector[i])
        for i in range(3):
            vis.logPlot("latent_vector", f"latent_{i}", _demo_state.last_latent[i])

    demo_state = DemoState(
        counter=0, last_joint_vector=np.zeros(robot.ndof), last_latent=np.zeros(ik_solver.network_width)
    )
    _run_demo(
        robot, n_worlds, setup_fn, loop_fn, viz_update_fn, demo_state=demo_state, time_p_loop=time_p_loop, title=title
    )


# TODO(@jeremysm): Add/flesh out plots. Consider plotting each solutions x, or error
def oscillate_target(ik_solver: IKFlowSolver, nb_sols=5, fixed_latent=True, target_name=None):
    """Oscillating target pose"""

    time_p_loop = 0.01
    title = "Solutions for oscillating target pose"
    latent = None
    if fixed_latent:
        latent = torch.randn((nb_sols, ik_solver.network_width)).to(DEVICE)

    robot = ik_solver.robot
    target_pose_fn = _TARGET_POSE_FUNCTIONS[robot.name]
    if target_name is not None:
        target_pose_fn = _coverage_target_function(target_name)

    def setup_fn(worlds):
        vis.add("coordinates", coordinates.manager())
        for i in range(len(worlds)):
            vis.add(f"robot_{i}", worlds[i].robot(0))

        # Add target pose plot
        vis.addPlot("target_pose")
        vis.logPlot("target_pose", "target_pose x", 0)
        vis.setPlotDuration("target_pose", 5)
        vis.addPlot("solution_error")
        vis.logPlot("solution_error", "l2 (mm)", 0)
        vis.logPlot("solution_error", "angular (deg)", 0)
        vis.setPlotDuration("solution_error", 5)
        # Let large errors remain visible instead of clipping them above 25.

        # update the cameras pose
        # vp = vis.getViewport()
        # camera_tf = vp.get_transform()
        # vis.setViewport(vp)
        # vp.fit((0, 0.25, 0.5), 1.5)

    @dataclass
    class DemoState:
        counter: int
        target_pose: np.ndarray
        ave_l2_error: float
        ave_angular_error: float

    def loop_fn(worlds, _demo_state):
        # Update target pose
        _demo_state.target_pose = target_pose_fn(_demo_state.counter)

        # Get solutions to pose of random sample
        ik_solutions = ik_solver.generate_ik_solutions(_demo_state.target_pose, nb_sols, latent=latent)
        l2_errors, ang_errors = solution_pose_errors(ik_solver.robot, ik_solutions, _demo_state.target_pose)

        _demo_state.ave_l2_error = l2_errors.mean().item() * 1000
        _demo_state.ave_ang_error = np.rad2deg(ang_errors.mean().item())

        # Update viz with solutions
        qs = robot._x_to_qs(ik_solutions.detach().cpu().numpy())
        for i in range(nb_sols):
            worlds[i].robot(0).setConfig(qs[i])

        # Update _demo_state
        _demo_state.counter += 1

    def viz_update_fn(worlds, _demo_state):
        del worlds
        _plot_pose("target_pose.", _demo_state.target_pose)
        vis.logPlot("target_pose", "target_pose x", _demo_state.target_pose[0].item())
        vis.logPlot("solution_error", "l2 (mm)", _demo_state.ave_l2_error)
        vis.logPlot("solution_error", "angular (deg)", _demo_state.ave_ang_error)

    demo_state = DemoState(counter=0, target_pose=target_pose_fn(0), ave_l2_error=0, ave_angular_error=0)
    _run_demo(
        robot, nb_sols, setup_fn, loop_fn, viz_update_fn, demo_state=demo_state, time_p_loop=time_p_loop, title=title
    )


def visualize_dataset(robot, split="test", count=100, interval=1.0, start=0, stride=1):
    """Inspect saved samples directly, with FK consistency and collision diagnostics."""
    from ikflow.utils import get_dataset_directory, get_dataset_filepaths
    from ikflow.config import DATASET_TAG_NON_SELF_COLLIDING
    from ikflow.evaluation_utils import pose_errors

    paths = get_dataset_filepaths(get_dataset_directory(robot.name), [DATASET_TAG_NON_SELF_COLLIDING])
    offset = 0 if split == "train" else 2
    joints = torch.load(paths[offset], map_location="cpu", weights_only=True)
    poses = torch.load(paths[offset + 1], map_location="cpu", weights_only=True)
    if joints.ndim != 2 or joints.shape[1] != robot.ndof or poses.shape != (len(joints), 7):
        raise ValueError("Dataset joint/pose dimensions do not match this robot")
    if start >= len(joints):
        raise ValueError(f"start_index must be below dataset size {len(joints)}")
    indices = list(range(start, min(len(joints), start + count * stride), stride))
    selected_joints = joints[indices].numpy()
    selected_poses = poses[indices].numpy()
    if not np.isfinite(selected_joints).all() or not np.isfinite(selected_poses).all():
        raise ValueError("Selected dataset samples contain NaN or Inf")
    actual = robot.forward_kinematics_klampt(selected_joints)
    e, a = pose_errors(torch.tensor(actual, dtype=DEFAULT_TORCH_DTYPE),
                       torch.tensor(selected_poses, dtype=DEFAULT_TORCH_DTYPE))
    limits = np.asarray(robot.actuated_joints_limits)
    exceeded = np.any((selected_joints < limits[:, 0] - 1e-6) |
                      (selected_joints > limits[:, 1] + 1e-6), axis=1)
    collisions = [robot.config_self_collides(q) for q in selected_joints]
    print(f"Dataset {robot.name}/{split}: displaying {len(indices)} of {len(joints)} rows")
    print(f"FK max error: {e.max().item()*1000:.6f} mm, {torch.rad2deg(a).max().item():.6f} deg")
    print(f"Joint-limit violations: {int(exceeded.sum())}; self-collisions: {sum(collisions)}")
    state = {"cursor": 0}

    def setup(worlds):
        # Register the owning world, not a temporary RobotModel wrapper.
        # This also supplies Klampt with the correct world for link appearances.
        vis.add("dataset_world", worlds[0])

    def loop(worlds, state):
        cursor = state["cursor"]
        worlds[0].robot(0).setConfig(robot._x_to_qs(selected_joints[cursor:cursor+1])[0])

    def update(worlds, state):
        cursor = state["cursor"]
        _plot_pose("saved_endpoint", selected_poses[cursor], hide_label=True)
        _plot_pose("FK_endpoint", actual[cursor], hide_label=True)
        message = (f"row {indices[cursor]} | FK {e[cursor].item()*1000:.4f} mm | "
                   f"{torch.rad2deg(a[cursor]).item():.4f} deg | "
                   f"self collision: {collisions[cursor]} | limits: {bool(exceeded[cursor])}")
        vis.addText("dataset_status", message, position=(10, 20))
        state["cursor"] = (cursor + 1) % len(indices)

    _run_demo(robot, 1, setup, loop, update, demo_state=state, time_p_loop=interval,
              title=f"Dataset samples: {robot.name}/{split} (independent configurations)", main_thread=True)


def random_target_pose(ik_solver: IKFlowSolver, nb_sols=5):
    """Set the end effector to a randomly drawn pose. Generate and visualize `nb_sols` solutions for the pose"""

    raise NotImplementedError("need to fix this function")

    robot = ik_solver.robot
    def setup_fn(worlds):
        vis.add("robot_goal", worlds[0].robot(0))
        vis.setColor("robot_goal", 0.5, 1, 1, 0)

        for i in range(1, nb_sols + 1):
            vis.add(f"robot_{i}", worlds[i].robot(0))
            vis.setColor(f"robot_{i}", 1, 1, 1, 1)

    def loop_fn(worlds, _demo_state):
        # Get random sample
        random_sample = robot.sample_joint_angles(1)
        random_sample_q = robot._x_to_qs(random_sample)
        worlds[0].robot(0).setConfig(random_sample_q[0])
        target_pose = robot.forward_kinematics_klampt(random_sample)[0]

        # Get solutions to pose of random sample
        ik_solutions = ik_solver.generate_ik_solutions(target_pose, nb_sols)
        qs = robot._x_to_qs(ik_solutions)
        for i in range(nb_sols):
            worlds[i + 1].robot(0).setConfig(qs[i])

    time_p_loop = 2.5
    title = "Solutions for randomly drawn poses - Green link is the target pose"

    def viz_update_fn(worlds, _demo_state):
        return

    _run_demo(robot, nb_sols + 1, setup_fn, loop_fn, viz_update_fn, time_p_loop=time_p_loop, title=title)


def oscillate_joints(robot: Robot):
    """Set the end effector to a randomly drawn pose. Generate and visualize `nb_sols` solutions for the pose"""

    inc = 0.01

    class DemoState:
        def __init__(self):
            self.q = np.array([lim[0] for lim in robot.actuated_joints_limits])
            self.increasing = True

    def setup_fn(worlds):
        vis.add("robot", worlds[0].robot(0))
        assert len(worlds) == 1

    def loop_fn(worlds, _demo_state):
        no_change = True
        for i in range(robot.ndof):
            joint_limits = robot.actuated_joints_limits[i]
            if _demo_state.increasing:
                if _demo_state.q[i] < joint_limits[1]:
                    _demo_state.q[i] += inc
                    no_change = False
                    break
            else:
                if _demo_state.q[i] > joint_limits[0]:
                    _demo_state.q[i] -= inc
                    no_change = False
                    break
        if no_change:
            _demo_state.increasing = not _demo_state.increasing

        q = robot._x_to_qs(np.array([_demo_state.q]))
        worlds[0].robot(0).setConfig(q[0])

    time_p_loop = 1 / 60  # 60Hz, in theory
    title = "Oscillate joint angles"

    def viz_update_fn(worlds, _demo_state):
        return

    demo_state = DemoState()
    _run_demo(
        robot,
        1,
        setup_fn,
        loop_fn,
        viz_update_fn,
        time_p_loop=time_p_loop,
        title=title,
        demo_state=demo_state,
    )
