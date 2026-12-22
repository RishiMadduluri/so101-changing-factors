"""Frame bank for the lookup policies: every second frame of the 50 real demos -> frozen ImageNet ResNet-18 features, joints, and the recorded actions.
`g` = global average (as in my k-NN audit); `z` = the same features kept on a 5x5 image grid (256 PCA numbers per camera), so *where* the brick is survives.
Reads the recorded demos, never writes to them. Output: data/bank.npz        python -m ladder.bank"""
import subprocess, time
import numpy as np, pandas as pd, torch, torchvision
from ladder.world import ROOT
from twin.real_data import TRAIN

GRID, FILE = (5, 5), ROOT / "data/bank.npz"


class Net:
    """images (n, 480, 640, 3) uint8 -> global features (n, 512) and grid features (n, 12800)"""
    def __init__(self, dev="cpu"):
        n = torchvision.models.resnet18(weights="IMAGENET1K_V1"); self.n = torch.nn.Sequential(*list(n.children())[:-2]).eval().to(dev); self.dev = dev
        self.mu, self.sd = (torch.tensor(v)[None, :, None, None].to(dev) for v in ([.485, .456, .406], [.229, .224, .225]))
    @torch.inference_mode()
    def __call__(self, im):
        x = torch.from_numpy(np.ascontiguousarray(im)).to(self.dev).permute(0, 3, 1, 2).float() / 255; f = self.n((x - self.mu) / self.sd)
        return f.mean((2, 3)).cpu().numpy(), torch.nn.functional.avg_pool2d(f, (3, 4)).flatten(1).cpu().numpy()


def frames(cam):
    for f in sorted((TRAIN / f"videos/observation.images.{cam}").rglob("*.mp4")):
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(f), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        while len(b := p.stdout.read(640 * 480 * 3)) == 640 * 480 * 3: yield b
        assert p.wait() == 0, f


if __name__ == "__main__":
    d = pd.concat(pd.read_parquet(f) for f in sorted((TRAIN / "data").rglob("*.parquet"))).sort_values("index"); keep = np.where(d["frame_index"] % 2 == 0)[0]; S = set(keep.tolist()); t0 = time.time()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"; net = Net(dev); out = dict(gidx=keep, episode=d["episode_index"].to_numpy()[keep], state=np.stack(d["observation.state"])[keep].astype(np.float32), actions=np.stack(d["action"]).astype(np.float32), episode_all=d["episode_index"].to_numpy())
    for cam in ("front", "wrist"):
        G, X, buf = [], [], []
        def flush(): a, b = net(np.frombuffer(b"".join(buf), np.uint8).reshape(-1, 480, 640, 3).copy()); G.append(a); X.append(b.astype(np.float16)); buf.clear()
        for i, b in enumerate(frames(cam)):
            if i in S: buf.append(b)
            if len(buf) == 32: flush()
        if buf: flush()
        assert i + 1 == len(d), (i + 1, len(d)); X = np.concatenate(X).astype(np.float32); m = X.mean(0); Z = X[np.random.default_rng(0).permutation(len(X))[:3000]] - m
        V = np.linalg.svd(Z, full_matrices=False)[2][:256].T; out |= {f"{cam}_g": np.concatenate(G), f"{cam}_mean": m, f"{cam}_pca": V, f"{cam}_z": (X - m) @ V}; print(cam, X.shape, f"{time.time() - t0:.0f}s", flush=True)
    FILE.parent.mkdir(exist_ok=True); np.savez(FILE, **out); print("saved", FILE)
