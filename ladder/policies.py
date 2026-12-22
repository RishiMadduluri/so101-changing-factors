"""The policies on the ladder. Each one maps (joint reading, front image, wrist image) to the next 100 joint targets at 30 Hz."""
import glob, os
from pathlib import Path

import numpy as np
import torch

from ladder.world import DEMO, ROOT, s  # noqa: F401  (also sets the working directory)

ACT_PATH = os.environ.get("ACT_CKPT") or sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--rishimadduluri--act_so101_block_in_bowl/snapshots/*")))[0]
DEVICE = os.environ.get("LADDER_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")


class ACT:
    """My ACT checkpoint: 52M-parameter transformer trained for 25,000 steps on the 50 real demos."""
    def __init__(self, path=ACT_PATH):
        from evaluate import Policy
        self.p = Policy(path, DEVICE); f = self.p.net.predict_action_chunk
        def one(b):                                                                  # batched ACT on Apple's GPU (MPS) silently returns wrong joint commands, up to 29 deg off
            assert DEVICE != "mps" or b["observation.state"].shape[0] == 1, "ACT on MPS must run one observation at a time"; return f(b)
        self.p.net.predict_action_chunk = one
    def start(self, world): pass
    def __call__(self, x, front, wrist): return self.p.chunk(x, front, wrist)


class Lookup:
    """No training at all: average the recorded actions of the 5 most similar demos (the method of my k-NN audit). `feat`: g = global image features, z = features on a 5x5 grid."""
    def __init__(self, feat, k=5):
        from ladder.bank import FILE, Net
        d = np.load(FILE); self.feat, self.k, self.net = feat, k, Net(); self.A, self.g, self.ep = d["actions"], d["gidx"], d["episode"]; self.pca = {c: (d[f"{c}_mean"], d[f"{c}_pca"]) for c in ("front", "wrist")}
        B = [d[f"front_{feat}"], d[f"wrist_{feat}"], d["state"]]; self.mu = [b.mean(0) for b in B]
        self.sd = [b.std(0) + 1e-6 if feat == "g" or i == 2 else np.sqrt(b.var(0).mean()) for i, b in enumerate(B)]             # PCA numbers keep their relative scale
        self.keys = self.key(*B); ea = d["episode_all"]; self.last = np.array([np.where(ea == ea[g])[0][-1] for g in self.g])
    def key(self, *B): return np.concatenate([(b - m) / s / np.sqrt(b.shape[1]) for b, m, s in zip(B, self.mu, self.sd)], 1).astype(np.float32)
    def embed(self, x, front, wrist):
        G, Z = self.net(np.stack([front, wrist]))
        if self.feat == "z": G = [(z - m) @ V for z, (m, V) in zip(Z, self.pca.values())]
        return self.key(G[0][None], G[1][None], x[None])[0]
    def nearest(self, key):
        """Best frame of each of the k closest demos -> frame ids, squared distances."""
        D = ((self.keys - key) ** 2).sum(1); ids = np.array([np.where(self.ep == e)[0][D[self.ep == e].argmin()] for e in np.unique(self.ep)]); o = ids[np.argsort(D[ids])[:self.k]]; return o, D[o]
    def start(self, world): pass
    def __call__(self, x, front, wrist):
        i, d = self.nearest(self.embed(x, front, wrist)); w = np.exp(-(d - d[0]) / (np.median(d) + 1e-8)); w /= w.sum()
        return sum(a * self.A[np.minimum(np.arange(self.g[j], self.g[j] + 100), self.last[j])] for a, j in zip(w, i)).astype(np.float32)


class Diffusion:
    """Diffusion Policy (LeRobot), same 50 demos. Looks at this frame and the one before, plans 64 steps, runs 32."""
    def __init__(self, path):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        DEVICE = "cpu" if globals()["DEVICE"] == "mps" else globals()["DEVICE"]        # its image encoder always sees a batch (2 frames x 2 cameras), so keep it off MPS
        c = PreTrainedConfig.from_pretrained(path); c.device = DEVICE; self.net = DiffusionPolicy.from_pretrained(path, config=c).to(DEVICE).eval(); self.c = c
        self.pre, self.post = make_pre_post_processors(c, path, preprocessor_overrides={"device_processor": {"device": DEVICE}})
    def start(self, world): self.w = world; torch.manual_seed(world.trial["seed"])
    def __call__(self, x, front, wrist):
        im = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255                                                   # noqa: E731
        old = self.w.before(); b = [self.pre({"observation.state": torch.from_numpy(s_)[None], "observation.images.front": im(f), "observation.images.wrist": im(w)}) for s_, f, w in (old, (x, front, wrist))]
        q = {k: torch.stack([o[k] for o in b], 1) for k in ("observation.state", "observation.images.front", "observation.images.wrist")}
        q["observation.images"] = torch.stack([q[k] for k in self.c.image_features], 2)
        with torch.inference_mode(): return self.post(self.net.diffusion.generate_actions(q))[0].float().cpu().numpy()


class Oracle:
    """Not a policy: is told the true brick pose and replays the closest demo, bent to that pose with inverse kinematics, without looking. Shows what the arm could still do."""
    def __init__(self):
        import generate as g
        self.g = g
    def start(self, world):
        g, b = self.g, world.brick; cost = [np.hypot(*(g.B[e, 1:3] - b[:2])) + .0006 * abs((g.B[e, 3] - b[2] + 45) % 90 - 45) for e in g.SRC]
        r = np.random.default_rng(0); X, _ = g.retarget(g.SRC[int(np.argmin(cost))], b, r); self.q, self.last = X, X[-1]                      # hold this demo's own final pose once it ends
    def __call__(self, x, front, wrist):
        c, self.q = self.q[:100], self.q[100:]
        if len(c) < 100: c = np.concatenate([c, np.repeat(self.last[None], 100 - len(c), 0)])
        return c


class Blind:
    """Control added after the main run: never looks. Replays the one demo whose brick placement is closest to the average placement."""
    def __init__(self):
        import generate as g
        e = int(g.SRC[np.hypot(*(g.B[g.SRC, 1:3] - g.B[g.SRC, 1:3].mean(0)).T).argmin()]); self.X = np.asarray(g.E[e][0], np.float32)
    def start(self, world): self.t = 0
    def __call__(self, x, front, wrist): i = np.minimum(np.arange(self.t, self.t + 100), len(self.X) - 1); self.t += 100; return self.X[i]


POLICIES = dict(act=ACT, blind=Blind, knn=lambda: Lookup("z"), knn_global=lambda: Lookup("g"), oracle=Oracle, **{k: (lambda k=k: Diffusion(os.environ["CKPT_" + k.upper()])) for k in ("dp_real", "dp_aug")},
                **{k: (lambda k=k: ACT(os.environ["CKPT_" + k.upper()])) for k in ("act_seed2", "act_aug", "act_light")})
