"""Two simulated planar robot arms with different action dimensions.

Robot A: 2-joint arm + gripper  -> action dim 3 (dq1, dq2, grip)
Robot B: 4-joint arm + gripper  -> action dim 5 (dq1..dq4, grip)

Task: "put the <color> block in the <zone> zone". Observations are a 64x64 RGB
render, proprioception (sin/cos of joint angles + gripper) and the instruction.
"""
import numpy as np

COLOR_NAMES = ["red", "green", "blue"]
COLOR_RGB = np.array([[220, 40, 40], [40, 170, 60], [40, 80, 220]], dtype=np.float32)
ZONE_NAMES = ["left", "middle", "right"]
ZONE_POS = np.array([[-0.6, 0.8], [0.0, 0.8], [0.6, 0.8]])
ZONE_R = 0.15
BASE = np.array([0.0, -0.7])
GRASP_R = 0.08
JOINT_STEP = 0.1  # radians per step at |action| = 1
BLOCK_HALF = 0.07
MAX_STEPS = 120

ROBOTS = {
    "A": dict(links=[0.9, 0.8], color=(60, 60, 60)),
    "B": dict(links=[0.5, 0.45, 0.4, 0.35], color=(170, 100, 20)),
}
ROBOT_NAMES = ["A", "B"]
ACTION_DIM = {"A": 3, "B": 5}
STATE_DIM = {"A": 5, "B": 9}
MAX_ACTION_DIM = 5
MAX_STATE_DIM = 9

TEMPLATES = ["put the {c} block in the {z} zone",
             "move the {c} block to the {z} zone",
             "place the {c} block in the {z} zone"]
VOCAB = ["<pad>", "put", "move", "place", "the", "block", "in", "to", "zone"] + COLOR_NAMES + ZONE_NAMES
WORD2ID = {w: i for i, w in enumerate(VOCAB)}
TEXT_LEN = 8


def tokenize(text):
    ids = [WORD2ID[w] for w in text.split()][:TEXT_LEN]
    return np.array(ids + [0] * (TEXT_LEN - len(ids)), dtype=np.int64)


def fk_points(q, links):
    pts = [BASE.copy()]
    ang, p = 0.0, BASE.copy()
    for qi, l in zip(q, links):
        ang += qi
        p = p + l * np.array([np.cos(ang), np.sin(ang)])
        pts.append(p)
    return np.array(pts)


def jacobian(q, links):
    pts = fk_points(q, links)
    ee = pts[-1]
    J = np.zeros((2, len(q)))
    for i in range(len(q)):
        r = ee - pts[i]
        J[:, i] = [-r[1], r[0]]
    return J


_SIZE = 64
_coords = (np.arange(_SIZE) + 0.5) / _SIZE * 2 - 1
_GX, _GY = np.meshgrid(_coords, -_coords)  # world coords per pixel, y up


class ArmEnv:
    def __init__(self, robot, seed=0):
        self.robot = robot
        self.links = ROBOTS[robot]["links"]
        self.rng = np.random.default_rng(seed)

    # ---------------- core ----------------
    def reset(self, task=None):
        rng = self.rng
        n = len(self.links)
        while True:
            q = np.concatenate([[np.pi / 2 + rng.uniform(-0.4, 0.4)], rng.uniform(-0.8, 0.8, n - 1)])
            ee = fk_points(q, self.links)[-1]
            if -0.8 < ee[0] < 0.8 and -0.3 < ee[1] < 0.7:
                break
        self.q = q
        blocks = []
        while len(blocks) < 3:
            p = np.array([rng.uniform(-0.7, 0.7), rng.uniform(-0.35, 0.45)])
            if all(np.linalg.norm(p - b) > 0.2 for b in blocks):
                blocks.append(p)
        self.blocks = np.array(blocks)
        if task is None:
            task = (int(rng.integers(3)), int(rng.integers(3)))
        self.target, self.zone = task
        self.instruction = TEMPLATES[int(rng.integers(len(TEMPLATES)))].format(
            c=COLOR_NAMES[self.target], z=ZONE_NAMES[self.zone])
        self.held = None
        self.grip = False
        self.t = 0
        self.success = False
        # diagnostics only (do not affect dynamics)
        self.grasped_target = False
        self.grasped_wrong = False
        self.min_dist_target = float("inf")
        return self

    def ee(self):
        return fk_points(self.q, self.links)[-1]

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)[: ACTION_DIM[self.robot]]
        self.q = self.q + np.clip(action[:-1], -1, 1) * JOINT_STEP
        self.grip = bool(action[-1] > 0)
        ee = self.ee()
        if self.grip and self.held is None:
            d = np.linalg.norm(self.blocks - ee, axis=1)
            j = int(np.argmin(d))
            if d[j] < GRASP_R:
                self.held = j
        if not self.grip:
            self.held = None
        if self.held is not None:
            self.blocks[self.held] = ee
            if self.held == self.target:
                self.grasped_target = True
            else:
                self.grasped_wrong = True
        if not self.grasped_target:
            self.min_dist_target = min(self.min_dist_target, float(np.linalg.norm(self.blocks[self.target] - ee)))
        self.t += 1
        in_zone = np.linalg.norm(self.blocks[self.target] - ZONE_POS[self.zone]) < ZONE_R
        self.success = bool(in_zone and self.held != self.target)
        done = self.success or self.t >= MAX_STEPS
        return done

    def state(self):
        s = np.concatenate([np.sin(self.q), np.cos(self.q), [1.0 if self.grip else -1.0]])
        out = np.zeros(MAX_STATE_DIM, dtype=np.float32)
        out[: len(s)] = s
        return out

    # ---------------- rendering ----------------
    def render(self):
        img = np.full((_SIZE, _SIZE, 3), 235.0, dtype=np.float32)
        for z in ZONE_POS:
            m = (_GX - z[0]) ** 2 + (_GY - z[1]) ** 2 < ZONE_R ** 2
            img[m] = 195.0
        for i, b in enumerate(self.blocks):
            if i == self.held:
                continue
            m = (np.abs(_GX - b[0]) < BLOCK_HALF) & (np.abs(_GY - b[1]) < BLOCK_HALF)
            img[m] = COLOR_RGB[i]
        pts = fk_points(self.q, self.links)
        col = np.array(ROBOTS[self.robot]["color"], dtype=np.float32)
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            t = np.clip(((_GX - a[0]) * ab[0] + (_GY - a[1]) * ab[1]) / (ab @ ab + 1e-9), 0, 1)
            dx, dy = _GX - (a[0] + t * ab[0]), _GY - (a[1] + t * ab[1])
            img[dx * dx + dy * dy < 0.035 ** 2] = col
        if self.held is not None:  # held block drawn on top of the gripper
            b = self.blocks[self.held]
            m = (np.abs(_GX - b[0]) < BLOCK_HALF) & (np.abs(_GY - b[1]) < BLOCK_HALF)
            img[m] = COLOR_RGB[self.held]
        ee = pts[-1]
        m = (_GX - ee[0]) ** 2 + (_GY - ee[1]) ** 2 < 0.045 ** 2
        img[m] = (0, 0, 0) if self.grip else (240, 200, 0)
        return img.astype(np.uint8)


def expert_action(env):
    """Scripted expert: reach target block, grasp, carry to zone, release."""
    ee = env.ee()
    if env.held != env.target:
        goal = env.blocks[env.target]
        close = np.linalg.norm(goal - ee) < 0.05 and env.held is None
        grip = 1.0 if close else -1.0
    else:
        goal = ZONE_POS[env.zone]
        grip = -1.0 if np.linalg.norm(goal - ee) < 0.05 else 1.0
    v = goal - ee
    n = np.linalg.norm(v)
    if n > 0.06:
        v = v / n * 0.06
    J = jacobian(env.q, env.links)
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(2), v)
    a = dq / JOINT_STEP
    m = np.abs(a).max()
    if m > 1:
        a = a / m
    out = np.zeros(MAX_ACTION_DIM, dtype=np.float32)
    out[: len(a)] = a
    out[len(a)] = grip
    return out
