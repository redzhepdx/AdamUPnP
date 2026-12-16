"""Policy review: who acted is recorded per step, a handback drops the policy's queue, shards replay."""

import json
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from adamu_pnp.data.collection import list_shards, read_shard
from adamu_pnp.data.manual import KeyboardInput
from adamu_pnp.data.render import replay_episode
from adamu_pnp.imitation.live_play import LiveSession
from adamu_pnp.imitation.review_policy import EpisodeState, ReviewRun, ScriptedKeys
from adamu_pnp.imitation.review_view import PRESETS, ViewerRenderer
from adamu_pnp.imitation.scene import read_eval_task, split_scene
from adamu_pnp.imitation.sim_workers import make_eval_env, reset_episode
from adamu_pnp.paths import DATA, OUTPUTS

DATASET = DATA / "imitation_datasets" / "manual_plus_corrected"
KEYBOARD = {
    "speeds": [0.25, 0.5, 1.0], "speed_index": 1, "fine_scale": 0.3, "accel_s": 0.15,
    "decel_s": 0.1, "servo_gain": 0.8, "max_lag": 0.04, "servo_damping": 0.6,
}  # fmt: skip
ACT_CHECKPOINT = (
    OUTPUTS
    / "manual_big_target_il"
    / "act_n124_big_target"
    / "checkpoints"
    / "100000"
    / "pretrained_model"
)
GOAL = np.array([0.42, -0.2, 1.0, -1.0], dtype=np.float32)
BUFFERS = [None, 3.0]  # synchronous loop, buffered loop (60 steps ahead)
CHUNK = 1000  # longer than any test episode: only a reset makes the stub plan again

pytestmark = pytest.mark.skipif(
    not DATASET.exists(), reason="needs the manual_plus_corrected dataset"
)


class DictObsEnv:
    """A state-only env whose observations are `{"state": ...}`, like the camera env's."""

    def __init__(self) -> None:
        task = json.loads((DATASET / "task.json").read_text())
        self.env = make_eval_env("toppled_no_edge", [], 64, task)
        self.cameras: list[str] = []

    def __getattr__(self, name: str) -> object:
        return getattr(self.env, name)

    def reset(self, seed: int | None = None) -> tuple:
        obs, info = self.env.reset(seed=seed)
        return {"state": obs}, info

    def reset_to_snapshot(self, snapshot: dict[str, Any], fresh_budget: bool = False) -> tuple:
        obs, info = self.env.reset_to_snapshot(snapshot, fresh_budget)
        return {"state": obs}, info

    def step(self, action: np.ndarray) -> tuple:
        obs, *rest = self.env.step(action)
        return ({"state": obs}, *rest)


class StubPolicy:
    """Chunked policy with the `BatchedChunkPolicy` queue interface; counts its plans."""

    def __init__(self) -> None:
        self.queue: deque = deque()
        self.plans = 0
        self.resets: list[int] = []

    def reset_slot(self, slot: int, seed: int = 0) -> None:
        self.queue.clear()
        self.resets.append(seed)

    def act_batch(self, observations: dict[int, Any]) -> dict[int, np.ndarray]:
        if not self.queue:
            self.plans += 1
            self.queue.extend([GOAL] * CHUNK)

        return {0: self.queue.popleft()}


class StubSession:
    """Just the parts of `LiveSession` the review loop touches, on a state-only env."""

    def __init__(self, scene_dir: Path) -> None:
        self.scene = self.build_scene("manual")
        self.policy = StubPolicy()
        self.cameras: list[str] = []
        self.scene_dirs = {"manual": scene_dir}
        self.observation: dict[str, Any] = {}
        self.scene_name = "manual"

    def build_scene(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(
            env=DictObsEnv(), camera_map=None, keys=[], absolute_goal=True, force_noise_off=True
        )

    def start(self, scene_name: str, seed: int) -> None:
        self.observation = reset_episode(self.scene.env, seed, None, None, [], True)
        self.policy.reset_slot(0, seed)


def run_script(
    tmp_path: Path, script: dict[str, list[str]], buffer_s: float | None
) -> tuple[StubSession, ReviewRun]:
    session = StubSession(tmp_path)
    run = ReviewRun(
        session, KeyboardInput(), KEYBOARD, ScriptedKeys(script), None, tmp_path / "out", "stub",
        Path("ckpt"), realtime=False, buffer_s=buffer_s,
    )  # fmt: skip

    try:
        run.play_episode("manual", 8_000_000)
    finally:
        run.close()

    return session, run


@pytest.mark.parametrize("buffer_s", BUFFERS)
def test_actor_fields_and_queue_reset(tmp_path: Path, buffer_s: float | None) -> None:
    script = {
        "10": ["tap:c"], "12": ["down:up"], "20": ["up:up"], "30": ["tap:c"], "50": ["tap:return"]
    }  # fmt: skip
    session, run = run_script(tmp_path, script, buffer_s)
    episodes, _ = read_shard(list_shards(tmp_path / "out" / "manual")[0])
    meta = episodes[0]["meta"]
    human = np.array(meta["intervention"])

    assert run.saved == 1 and len(episodes) == 1
    assert (
        len(meta["actor"]) == len(meta["goal_xyz"]) == len(human) == len(episodes[0]["action"]) == 50
    )
    assert meta["actor"][:10] == ["policy"] * 10 and meta["actor"][10:30] == ["human"] * 20
    assert meta["actor"][30:] == ["policy"] * 20
    assert human.sum() == 20 and meta["n_interventions"] == 1
    assert meta["human_step_fraction"] == pytest.approx(0.4)
    assert list(episodes[0]["agent_id"][[5, 15, 35]]) == [0, 3, 0]
    assert {"policy", "checkpoint", "scene", "seed", "success_at_mm"} <= set(meta)
    # The hand moved in +x only while the arrow key was held.
    assert episodes[0]["action"][12:20, 0].max() > 0
    # One plan at the start, one after the handback: the stale chunk was dropped.
    assert session.policy.plans == 2
    assert len(session.policy.resets) == 2


@pytest.mark.parametrize("buffer_s", BUFFERS)
def test_no_handback_keeps_the_queue(tmp_path: Path, buffer_s: float | None) -> None:
    session, _ = run_script(tmp_path, {"10": ["tap:c"], "20": ["tap:return"]}, buffer_s)

    assert session.policy.plans == 1


@pytest.mark.parametrize("buffer_s", BUFFERS)
def test_pause_stops_stepping_and_saved_shard_replays(
    tmp_path: Path, buffer_s: float | None
) -> None:
    script = {"5": ["tap:space"], "15": ["tap:space"], "25": ["tap:return"]}
    session, _ = run_script(tmp_path, script, buffer_s)
    episodes, task = read_shard(list_shards(tmp_path / "out" / "manual")[0])
    env = DictObsEnv()

    assert len(episodes[0]["action"]) == 15  # 25 loop iterations, 10 of them paused
    assert episodes[0]["meta"]["n_interventions"] == 0
    assert task["max_steps"] == episodes[0]["meta"]["max_steps"]
    replay_episode(env, episodes[0])  # raises when any state or the final MuJoCo state differs


@pytest.mark.parametrize("buffer_s", BUFFERS)
def test_discard_writes_nothing(tmp_path: Path, buffer_s: float | None) -> None:
    run_script(tmp_path, {"5": ["tap:backspace"]}, buffer_s)

    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("buffer_s", BUFFERS)
def test_per_step_mj_state_round_trip(tmp_path: Path, buffer_s: float | None) -> None:
    script = {
        "10": ["tap:c"],
        "12": ["down:up"],
        "20": ["up:up"],
        "30": ["tap:c"],
        "50": ["tap:return"],
    }
    run_script(tmp_path, script, buffer_s)
    shard = list_shards(tmp_path / "out" / "manual")[0]
    episodes, _ = read_shard(shard)
    episode = episodes[0]
    steps = np.load(tmp_path / "out" / "manual" / shard.name.replace("shard", "steps"))
    length = len(episode["action"])

    assert steps["mj_state"].shape == (length + 1, episode["final_mj_state"].shape[0])
    assert steps["next_state"].shape == (length, 31)
    assert steps["terminal"].shape == steps["truncated"].shape == (length,)
    assert np.array_equal(steps["mj_state"][0], episode["start_snapshot"]["mj_state"])
    assert np.array_equal(steps["mj_state"][-1], episode["final_mj_state"])
    assert np.array_equal(steps["next_state"][:-1], episode["state"][1:])

    env = DictObsEnv()
    worst = 0.0

    for t in range(length):
        prev = episode["action"][t - 1] if t else episode["start_snapshot"]["prev_action"]
        snapshot = {**episode["start_snapshot"], "mj_state": steps["mj_state"][t],
                    "step_count": t, "prev_action": np.asarray(prev, np.float64)}  # fmt: skip
        env.reset_to_snapshot(snapshot)
        env.step(episode["applied_action"][t])
        worst = max(
            worst, float(np.abs(env.get_snapshot()["mj_state"] - steps["mj_state"][t + 1]).max())
        )

    print(f"max |mj_state[t+1] - step(restore(mj_state[t]), applied_action[t])| = {worst:.3e}")
    assert worst < 1e-9


class TakeoverSpy:
    """Wraps `ReviewRun._toggle_control` and records the env around the first takeover."""

    def __init__(self, run: ReviewRun) -> None:
        self.run, self.original = run, run._toggle_control
        self.shown: np.ndarray | None = None
        self.after: np.ndarray | None = None
        self.next_record: Any = None
        self.discarded = 0

    def __call__(self, state: EpisodeState) -> None:
        if self.shown is None and not state.human:
            producer = self.run.producer
            deadline = time.time() + 20.0

            while producer.fill() < 30 and time.time() < deadline:
                time.sleep(0.01)  # let the producer run ahead of the display, as in a window

            self.shown = state.snapshot_now["mj_state"].copy()
            self.next_record = producer.peek()
            self.discarded = producer.fill()

        self.original(state)

        if self.after is None:
            self.after = self.run.session.scene.env.get_snapshot()["mj_state"]


def test_takeover_continues_from_the_displayed_frame(tmp_path: Path) -> None:
    script = {"10": ["tap:c"], "12": ["down:up"], "20": ["up:up"], "50": ["tap:return"]}
    session = StubSession(tmp_path)
    run = ReviewRun(
        session, KeyboardInput(), KEYBOARD, ScriptedKeys(script), None, tmp_path / "out", "stub",
        Path("ckpt"), realtime=False, buffer_s=3.0,
    )  # fmt: skip
    spy = TakeoverSpy(run)
    run._toggle_control = spy

    try:
        run.play_episode("manual", 8_000_000)
    finally:
        run.close()

    episodes, _ = read_shard(list_shards(tmp_path / "out" / "manual")[0])
    meta = episodes[0]["meta"]
    steps = np.load(list_shards(tmp_path / "out" / "manual")[0].parent / "steps_00000.npz")

    assert spy.discarded > 10  # the producer was ahead of the display: those steps are dropped
    assert np.array_equal(spy.shown, spy.after)  # env after takeover == frame on screen
    assert np.array_equal(steps["mj_state"][10], spy.shown)  # step 10 starts where step 9 ended
    assert len(episodes[0]["action"]) == 50
    assert meta["actor"][:10] == ["policy"] * 10 and meta["actor"][10:] == ["human"] * 40
    assert len(meta["goal_xyz"]) == len(meta["intervention"]) == 50
    assert steps["next_state"].shape == (50, 31) and steps["mj_state"].shape[0] == 51

    # The dropped record is what the policy would have done next: restoring the shown frame and
    # applying its action reproduces its state bit for bit.
    env = DictObsEnv()
    snapshot = {**episodes[0]["start_snapshot"], "mj_state": spy.shown, "step_count": 10,
                "prev_action": np.asarray(episodes[0]["action"][9], np.float64)}  # fmt: skip
    env.reset_to_snapshot(snapshot)
    env.step(spy.next_record.info["applied_action"])
    assert np.abs(env.get_snapshot()["mj_state"] - spy.next_record.snapshot["mj_state"]).max() == 0


def test_view_controls_move_the_camera_and_never_the_recording(tmp_path: Path) -> None:
    script = {
        "2": ["orbit:20:-10"], "3": ["pan:30:5"], "4": ["zoom:2"], "5": ["down:j", "down:u"],
        "8": ["up:j", "up:u", "tap:v"], "12": ["tap:return"],
    }  # fmt: skip
    session = StubSession(tmp_path)
    run = ReviewRun(
        session, KeyboardInput(), KEYBOARD, ScriptedKeys(script), None, tmp_path / "out", "stub",
        Path("ckpt"), realtime=False,
    )  # fmt: skip
    state = run._begin("manual", 8_000_000)
    camera = run.viewers["manual"].camera
    first = (camera.azimuth, camera.elevation, camera.distance, camera.lookat.copy())

    try:
        run._loop(state)
    finally:
        run.close()

    assert camera.preset == 1 and PRESETS[camera.preset] == "top"  # V went to the next view

    reference = ViewerRenderer(session.scene.env).camera
    reference.orbit(-20 * 0.4, 10 * 0.4)
    reference.pan(30, 5)
    reference.zoom(2)

    for _ in range(3):
        reference.orbit(2.0, 0.0)
        reference.zoom(0.3)

    assert first[3].shape == (3,) and reference.distance < first[2]
    assert state.step == 12  # the view keys did not touch the control state


def test_policy_cameras_are_bit_identical_with_the_viewer_overlay() -> None:
    task = read_eval_task(DATASET)
    fields, scene = split_scene(task)
    cameras = list(scene["camera_to_dataset_key"])
    plain = make_eval_env(scene["randomization"], cameras, 128, fields)
    viewed = make_eval_env(scene["randomization"], cameras, 128, fields)
    obs_plain, _ = plain.reset(seed=3)
    obs_viewed, _ = viewed.reset(seed=3)
    viewer = ViewerRenderer(viewed)
    n_geoms = viewed.model.ngeom
    rng = np.random.default_rng(0)
    drawn = []

    for step in range(8):
        viewer.camera.orbit(7.0, 2.0)
        viewer.overlay = True
        drawn.append(viewer.render(viewed, viewed.ee_pos() + [0.02, 0.0, 0.0]))
        viewer.overlay = False
        bare = viewer.render(viewed, None)

        for camera in cameras + ["state"]:
            assert np.array_equal(obs_plain[camera], obs_viewed[camera]), (step, camera)

        assert not np.array_equal(drawn[-1], bare)  # the overlay is really drawn in the viewer
        action = rng.uniform(-1, 1, 4).astype(np.float32)
        obs_plain = plain.step(action)[0]
        obs_viewed = viewed.step(action)[0]

    assert viewed.model.ngeom == plain.model.ngeom == n_geoms  # no geom or site was added
    plain.close()
    viewed.close()
    viewer.close()


@pytest.mark.skipif(not ACT_CHECKPOINT.exists(), reason="needs the ACT checkpoint")
def test_buffered_and_sync_give_the_same_act_actions(tmp_path: Path) -> None:
    session = LiveSession(ACT_CHECKPOINT, DATASET, {"manual": DATASET})
    commands = {}

    for name, buffer_s in (("sync", None), ("buffered", 3.0)):
        run = ReviewRun(
            session, KeyboardInput(), KEYBOARD, ScriptedKeys({"80": ["tap:return"]}), None,
            tmp_path / name, "act", ACT_CHECKPOINT, realtime=False, buffer_s=buffer_s,
        )  # fmt: skip

        try:
            run.play_episode("manual", 8_000_123)
        finally:
            run.close()

        episodes, _ = read_shard(list_shards(tmp_path / name / "manual")[0])
        commands[name] = episodes[0]["command"]

    session.close()
    worst = float(np.abs(commands["sync"] - commands["buffered"]).max())
    print(f"ACT, {len(commands['sync'])} policy steps: max |sync - buffered| command = {worst:.3e}")
    assert commands["sync"].shape == commands["buffered"].shape == (80, 4)
    assert worst == 0.0, worst
