import numpy as np
import pytest

from envs.common import load_yaml
from envs.domain_rand import DomainRandomizer
from envs.failure import classify_failure
from envs.so101_pick_place import SO101PickPlaceEnv

TASK = load_yaml("configs/task.yaml")
FCFG = dict(TASK["failure"], tol_xy=TASK["success"]["tol_xy"])


# ---------- domain randomization ----------
def test_c0_no_randomization():
    p = DomainRandomizer("configs/dr/c0.yaml").sample_episode(np.random.default_rng(0))
    assert np.all(p.joint_offset == 0) and p.friction_scale == 1 and p.control_delay == 0 and p.kp_scale == 1


def test_c1_ranges_and_units():
    dr = DomainRandomizer("configs/dr/c1_guess.yaml")
    rng = np.random.default_rng(0)
    ps = [dr.sample_episode(rng) for _ in range(2000)]
    off = np.array([p.joint_offset for p in ps])
    assert np.abs(off).max() <= np.deg2rad(2.0) + 1e-12 and np.abs(off).max() > np.deg2rad(1.9)
    assert 0 <= min(p.control_delay for p in ps) and max(p.control_delay for p in ps) <= 0.05
    assert 0.5 <= min(p.friction_scale for p in ps) and max(p.friction_scale for p in ps) <= 1.5
    noise = np.array([dr.sample_obs_noise(rng) for _ in range(2000)])
    assert np.abs(noise).max() <= 0.01 + 1e-12


def test_empty_params_raises(tmp_path):
    # 비어 있는 DR 설정은 오류 (C2가 실측 전 비어 있던 때의 보호 장치. 2026-12-02부터 c2_measured.yaml은 실측값으로 채워짐)
    f = tmp_path / "empty.yaml"
    f.write_text("name: empty\nparams: {}\n")
    with pytest.raises(ValueError):
        DomainRandomizer(str(f))


def test_c2_measured_loads():
    dr = DomainRandomizer("configs/dr/c2_measured.yaml")
    dr.sample_episode(np.random.default_rng(0))


def test_empirical_distribution(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text("err_cm\n1.0\n-1.0\n")
    dr = DomainRandomizer({"name": "C2", "params": {
        "object_pos_error": {"type": "empirical", "samples_csv": str(csv), "column": "err_cm", "unit": "cm"}}})
    p = dr.sample_episode(np.random.default_rng(0))
    assert set(np.round(p.object_pos_error, 6)) <= {0.01, -0.01}


# ---------- failure classification ----------
def _traj(T=60, obj=(0.2, 0, 0.0125)):
    obj = np.tile(obj, (T, 1)).astype(float)
    return obj, obj.copy(), obj + [0, 0, 0.1], np.full(T, 1.0)


def test_failure_success_is_none():
    o, d, g, q = _traj()
    assert classify_failure(True, o, d, g, q, (0.2, 0.16), 0.0125, 1 / 30, FCFG) is None


def test_failure_order():
    o, d, g, q = _traj()
    d2 = d + [0.02, 0, 0]                    # 인식 오차 2 cm -> perception (다른 조건보다 우선)
    assert classify_failure(False, o, d2, g, q, (0.2, 0.16), 0.0125, 1 / 30, FCFG) == "perception"
    assert classify_failure(False, o, d, g, q, (0.2, 0.16), 0.0125, 1 / 30, FCFG) == "reach"
    g2 = o.copy(); q2 = np.full(len(o), 0.1)  # 도달 + 닫힘 + 안 올라옴 -> grasp
    assert classify_failure(False, o, d, g2, q2, (0.2, 0.16), 0.0125, 1 / 30, FCFG) == "grasp"
    o3 = o.copy(); o3[20:40, 2] += 0.05       # 들었다가 원위치(목표 밖)에 떨어뜨림 -> drop
    assert classify_failure(False, o3, o3, o3, q2, (0.2, 0.16), 0.0125, 1 / 30, FCFG) == "drop"
    o4 = o.copy(); o4[20:, 2] += 0.05         # 들고 끝남 -> other
    assert classify_failure(False, o4, o4, o4, q2, (0.2, 0.16), 0.0125, 1 / 30, FCFG) == "other"


# ---------- env ----------
def test_env_spaces_and_determinism():
    env = SO101PickPlaceEnv("configs/dr/c1_guess.yaml")
    o1, i1 = env.reset(seed=7)
    a = np.linspace(-1, 1, 6)
    r1 = [env.step(a)[0] for _ in range(5)][-1]
    o2, i2 = env.reset(seed=7)
    r2 = [env.step(a)[0] for _ in range(5)][-1]
    assert o1.shape == (13,) and np.allclose(o1, o2) and np.allclose(r1, r2)
    assert i1["dr"] == i2["dr"]


def test_control_delay_shifts_response():
    def first_move_step(delay_ms):
        env = SO101PickPlaceEnv({"name": "D", "params": {"control_delay": {"type": "constant", "value": delay_ms, "unit": "ms"}}})
        env.reset(seed=0)
        q0 = env._q_true()[0]
        for t in range(10):
            env.step(np.array([1, 0, 0, 0, 0, 0.0]))
            if abs(env._q_true()[0] - q0) > 1e-3:
                return t
        return 99
    assert first_move_step(100) > first_move_step(0)


def test_joint_offset_affects_reported_angle():
    env = SO101PickPlaceEnv({"name": "O", "params": {"joint_offset": {"type": "constant", "value": 2.0, "unit": "deg"}}})
    obs, _ = env.reset(seed=0)
    assert np.allclose(obs[:6], env.home)                       # 정책이 보는 홈 자세는 같다
    assert np.allclose(env._q_true(), env.home + np.deg2rad(2))  # 실제 자세는 2도 다르다


def test_success_return_beats_hovering():
    """성공한 IK 정답 궤적의 보상 합이, 큐브 옆에 시간 끝까지 머무는 최대 보상보다 커야 한다(0% 원인 재발 방지)."""
    from envs.scripted import ScriptedPickPlace
    env = SO101PickPlaceEnv("configs/dr/c0.yaml")
    sp = ScriptedPickPlace(env)
    obs, _ = env.reset(seed=0, options={"object_xy": (0.2, 0.0)})
    ret = 0.0
    while True:
        obs, r, te, tr, info = env.step(sp(obs))
        ret += r
        if te or tr:
            break
    assert info["is_success"]
    hover_max = env.rw["reach"] * env.max_steps
    assert ret > hover_max


def test_no_grasp_reward_for_closing_in_air():
    env = SO101PickPlaceEnv("configs/dr/c0.yaml")
    env.reset(seed=0, options={"object_xy": (0.2, 0.0)})
    for _ in range(20):
        _, _, _, _, info = env.step(np.array([0, 0, 0, 0, 0, -1.0]))   # 큐브와 떨어진 곳에서 그리퍼만 닫기
    assert not info["holding"]


def test_push_into_goal_is_not_success():
    env = SO101PickPlaceEnv("configs/dr/c0.yaml")
    env.reset(seed=0, options={"object_xy": tuple(env.goal_xy)})   # 큐브가 처음부터 목표 구역 안 (밀어 넣은 상황과 같음)
    _, _, te, _, info = env.step(np.zeros(6))
    assert not info["is_success"] and not te


def test_obs_bias_is_fixed_per_episode_and_per_axis():
    dr = {"name": "B", "params": {
        "obs_bias": {"per_axis": [{"type": "constant", "value": 3.0, "unit": "mm"},
                                  {"type": "constant", "value": -2.0, "unit": "mm"},
                                  {"type": "constant", "value": 0.0, "unit": "mm"}]}}}
    env = SO101PickPlaceEnv(dr)
    obs, _ = env.reset(seed=0, options={"object_xy": (0.2, 0.0)})
    for _ in range(3):
        obs, *_ = env.step(np.zeros(6))
        assert np.allclose(obs[7:10] - env.obj_pos(), [0.003, -0.002, 0.0], atol=1e-9)
