"""VecTask's step protocol, its CUDA-graph replay of the per-step torch region, and policy files.

Uses sim-less tasks (build_robot=None), so this needs torch, and for the replay a CUDA device, but no
PhysX: the machinery under test is VecTask's, not the physics backend's.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

from threepp.rl import VecTask                                   # noqa: E402


class Counter(VecTask):
    """A task with no physics: the state is a counter the action nudges. Everything it does is
    shape-static and free of host reads, so it is exactly what the capture expects."""
    control_hz = 50
    episode_s = 1.0
    act_dim = 1

    def __init__(self, k=64, **kw):
        super().__init__(k, None, device="cuda", **kw)
        self.x = self.env_state(())
        # registered, so the reset that follows the capture wipes what the warm-up did to it
        self.bias = self.env_state(())

    def simulate(self, a):
        self.x.add_(a[:, 0] * 0.01 + 0.001)

    def on_reset(self, idx):
        self.x[idx] = 0.0

    def on_step(self, s):
        self.bias.add_(0.5)                       # in place: the graph captured this address

    def observe(self, s):
        return torch.stack([self.x, self.bias, torch.sin(self.x * 3.0)], dim=1)

    def reward_terms(self, s, a):
        return {"live": torch.ones(self.K, device=self.device),
                "eff": -0.01 * a[:, 0].pow(2)}

    def terminated(self, s):
        return self.x > 1e9                       # never; the time limit ends episodes


class RebindOnReset(Counter):
    """on_reset rebinds `x` instead of writing through it. The reset path runs eagerly, outside the
    graph, so from then on everything eager uses the new tensor while the replayed observation is
    still reading the address the capture recorded — the classic way a graph goes stale."""
    episode_s = 0.1                               # 5 steps, so a reset lands inside a short check

    def on_reset(self, idx):
        self.x = self.x.clone()                   # NOT in place
        self.x[idx] = 0.0


@cuda
def test_graph_replay_matches_eager():
    env = Counter(graph=True)
    env.reset()
    a = torch.zeros(env.K, 1, device=env.device)
    for _ in range(5):
        env.step(a)
    assert env.verify_graph(steps=24) == 0.0


@cuda
def test_graph_and_eager_agree_step_for_step():
    """Same task, same seed, same actions: replay must reproduce the eager trajectory exactly."""
    a = torch.full((64, 1), 0.3, device="cuda")
    out = {}
    for label, use in (("eager", False), ("graph", True)):
        env = Counter(k=64, seed=3, graph=use)
        obs = env.reset()
        traj = [obs.clone()]
        for _ in range(40):
            traj.append(env.step(a)[0].clone())
        out[label] = torch.stack(traj)
    assert torch.equal(out["eager"], out["graph"])


@cuda
def test_verify_graph_catches_a_frozen_capture():
    """The guard has to fail on a task that varies something the graph froze — otherwise it is
    only ever confirming that two identical code paths agree."""
    env = RebindOnReset(graph=True)
    env.reset()
    a = torch.zeros(env.K, 1, device=env.device)
    for _ in range(5):
        env.step(a)
    with pytest.raises(AssertionError, match="froze"):
        env.verify_graph(steps=12)


class Clock(VecTask):
    """Counts its steps in a registered buffer and hands that very buffer out as the observation."""
    control_hz = 100
    episode_s = 0.29                              # times 100 is 28.999999999999996
    act_dim = 1

    def __init__(self):
        super().__init__(2, None, device="cpu")
        self.x = self.env_state((1,))

    def simulate(self, a):
        self.x += 1.0

    def on_reset(self, idx):
        pass

    def observe(self, s):
        return self.x

    def reward_terms(self, s, a):
        return {"one": torch.ones(self.K)}

    def terminated(self, s):
        return torch.tensor([False, True]) & (self.steps >= 4)


def test_terminal_observation_is_from_before_the_reset():
    env, a = Clock(), torch.zeros(2, 1)
    env.reset()
    for t in range(1, 30):
        obs, _, done, terminal, timeout = env.step(a)
        if t in (4, 29):
            k = int(t == 4)
            assert done.tolist() == [k == 0, k == 1] and timeout.tolist() == [k == 0, False]
            assert terminal[k].item() == t and obs[k].item() == 0.0
    assert env.max_steps == 29


def test_reward_means_after_a_reset_in_mid_episode():
    env, a = Clock(), torch.zeros(2, 1)
    env.reset()
    for _ in range(3):
        env.step(a)
    env.reset()
    for _ in range(4):
        env.step(a)
    assert env.stats_line() == "one +1.000"


def test_a_policy_with_numpy_numbers_in_its_contract_loads(tmp_path):
    from threepp.rl import ActorCritic, load_policy, save_policy
    contract = {"obs_dim": 3, "act_dim": 2, "hidden": [8], "scale": np.float64(0.5), "k": (np.int32(2), 3),
                "gains": {"hip": np.arange(2.0)}}
    save_policy(str(tmp_path / "p.pt"), ActorCritic(3, 2, hidden=(8,)), None, contract)
    meta = load_policy(str(tmp_path / "p.pt"), "cpu")[2]
    assert meta["scale"] == 0.5 and meta["k"] == (2, 3) and meta["gains"] == {"hip": [0.0, 1.0]}
