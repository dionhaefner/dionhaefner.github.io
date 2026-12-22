# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""Render the illustrations on the research page.

Run from the repository root: uv run scripts/research_illustrations.py

Each image is the output of a small simulation, drawn as the density of many
trajectories. Only the alpha channel carries information, so the stylesheet can
use the images as masks and fill them with the accent color of the theme.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else "content/images/research"
W, H = 1360, 420


class Canvas:
    def __init__(self):
        self.density = np.zeros(W * H)

    def splat(self, x, y, weight=1.0):
        """Add points in pixel coordinates, spread over the 4 nearest pixels."""
        weight = np.broadcast_to(weight, x.shape)
        ok = (x >= 0) & (x < W - 1) & (y >= 0) & (y < H - 1)
        x, y, weight = x[ok], y[ok], weight[ok]
        ix, iy = x.astype(int), y.astype(int)
        fx, fy = x - ix, y - iy
        for dx, dy, w in [(0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)]:
            self.density += np.bincount((iy + dy) * W + ix + dx, w * weight, minlength=W * H)

    def save(self, name, contrast=30.0, gamma=1.0):
        d = self.density.reshape(H, W)
        d = np.minimum(d / np.quantile(d[d > 0], 0.998), 1)
        alpha = (np.log1p(contrast * d) / np.log1p(contrast)) ** gamma
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[..., 3] = np.round(255 * alpha)
        Image.fromarray(rgba).save(f"{OUT}/{name}.webp", quality=80, alpha_quality=80, method=6)


def differentiable_systems():
    """Gradient descent with momentum around a field of hills, from many starting points to one optimum."""
    rng = np.random.default_rng(8)
    canvas = Canvas()
    optimum = np.array([1.9, 0.0])
    centers = rng.uniform([-3, -0.95], [1.5, 0.95], (22, 2))
    height = rng.uniform(0.5, 1, 22) * 0.25
    width = rng.uniform(0.16, 0.34, 22)

    def gradient(p):
        d = p - optimum
        g = d / np.sqrt((d**2).sum(1) + 0.12)[:, None] + p * [0, 0.55]
        for c, h, s in zip(centers, height, width):
            r = p - c
            g -= (h / s**2 * np.exp(-(r**2).sum(1) / (2 * s**2)))[:, None] * r
        return g

    n, dt = 1500, 0.012
    p = np.stack([rng.normal(-2.6, 0.12, n), rng.normal(0, 0.4, n)], 1)
    v = np.zeros_like(p)
    for _ in range(1500):
        v = v - dt * (gradient(p) + 0.4 * v)
        p = p + dt * v
        for f in (0, 0.5):  # fill the gaps between steps
            q = p - f * dt * v
            # weight by speed, so that every stretch of a path is equally dark
            canvas.splat(W / 2 + (q[:, 0] - 0.25) * 200, H / 2 + q[:, 1] * 200, np.hypot(*v.T))
    canvas.save("differentiable-systems", contrast=40, gamma=1.4)


def halvorsen_step(p, dt=0.004):
    """One Runge-Kutta step of the Halvorsen system."""

    def slope(p):
        x, y, z = p.T
        return np.stack([
            -1.4 * x - 4 * y - 4 * z - y**2,
            -1.4 * y - 4 * z - 4 * x - z**2,
            -1.4 * z - 4 * x - 4 * y - x**2,
        ], 1)

    k1 = slope(p)
    k2 = slope(p + dt / 2 * k1)
    k3 = slope(p + dt / 2 * k2)
    k4 = slope(p + dt * k3)
    return p + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def learned_simulators():
    """A chaotic system (left), and a small neural network trained to imitate it (right)."""
    rng = np.random.default_rng(2)
    canvas = Canvas()

    def rollout(step, n, steps, spinup):
        p = -3 + rng.normal(size=(n, 3)) * 0.6
        path = []
        for i in range(steps + spinup):
            p = step(p)
            if i >= spinup:
                path.append(p)
        return np.array(path)

    # one hidden layer of 40 neurons with random weights, output layer fitted by ridge regression
    train = rollout(halvorsen_step, 150, 250, 2500).reshape(-1, 3)
    mean, std = train.mean(0), train.std(0)
    weights, bias = rng.normal(0, 0.5, (3, 40)), rng.uniform(-2, 2, 40)

    def features(p):
        p = (p - mean) / std
        return np.concatenate([np.tanh(p @ weights + bias), p, np.ones((len(p), 1))], 1)

    f = features(train)
    fit = np.linalg.solve(f.T @ f + 0.01 * np.eye(f.shape[1]), f.T @ (halvorsen_step(train) - train))

    paths = [rollout(step, 60, 2200, 4000) for step in (halvorsen_step, lambda p: p + features(p) @ fit)]

    # look along the symmetry axis of the system, slightly rotated
    c, s = np.cos(np.pi / 9), np.sin(np.pi / 9)
    view = np.array([[c, -s], [s, c]]) @ (np.array([[1, -1, 0], [1, 1, -2]]) / np.sqrt([[2], [6]]))
    paths = [path @ view.T for path in paths]
    low, high = paths[0].min((0, 1)), paths[0].max((0, 1))
    scale = H * 0.91 / (high - low)[1]
    for path, center in zip(paths, (0.29, 0.71)):
        path = (path - (low + high) / 2) * scale
        for t in np.linspace(0, 1, 8, endpoint=False):  # fill the gaps between steps
            q = (1 - t) * path[:-1] + t * path[1:]
            canvas.splat(W * center + q[..., 0].ravel(), H / 2 + q[..., 1].ravel())
    canvas.save("learned-simulators", contrast=25, gamma=1.25)


def earth_system_models():
    """Tracers carried along by two-dimensional turbulence."""
    rng = np.random.default_rng(5)
    canvas = Canvas()
    nx, ny, lx, ly = 384, 128, 6 * np.pi, 2 * np.pi
    kx = 2 * np.pi * np.fft.rfftfreq(nx, lx / nx)[None, :]
    ky = 2 * np.pi * np.fft.fftfreq(ny, ly / ny)[:, None]
    k2 = kx**2 + ky**2
    inv = np.where(k2 > 0, 1 / np.where(k2 > 0, k2, 1), 0)
    dealias = (np.abs(kx) < kx.max() * 2 / 3) & (np.abs(ky) < np.abs(ky).max() * 2 / 3)
    k = np.sqrt(k2)
    vort = np.fft.rfft2(rng.normal(size=(ny, nx))) * np.exp(-((k - 5) ** 2) / 4) * dealias
    vort *= 4 / np.fft.irfft2(vort, (ny, nx)).std()
    back = lambda f: np.fft.irfft2(f, (ny, nx))
    velocity = lambda w: (back(1j * ky * inv * w), back(-1j * kx * inv * w))

    def tendency(w):
        u, v = velocity(w)
        return -np.fft.rfft2(u * back(1j * kx * w) + v * back(1j * ky * w)) * dealias

    dt = 0.006
    damping = np.exp(-dt * 2e-7 * k2**3)

    def sample(f, p):
        gx, gy = p[:, 0] / lx * nx, p[:, 1] / ly * ny
        ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
        fx, fy = gx - ix, gy - iy
        ix, iy, jx, jy = ix % nx, iy % ny, (ix + 1) % nx, (iy + 1) % ny
        return (1 - fy) * ((1 - fx) * f[iy, ix] + fx * f[iy, jx]) + fy * ((1 - fx) * f[jy, ix] + fx * f[jy, jx])

    fade = lambda y: np.exp(-(((y / ly - 0.5) / 0.4) ** 8))
    p = rng.normal([lx / 2, ly / 2], [lx * 0.13, ly * 0.09], (5000, 2))
    for i in range(1900):
        mid = (vort + dt / 2 * tendency(vort)) * np.sqrt(damping)
        vort = (vort * np.sqrt(damping) + dt * tendency(mid)) * np.sqrt(damping)
        if i > 700:  # let the eddies form first
            u, v = velocity(vort)
            p = p + dt * np.stack([sample(u, p), sample(v, p)], 1)
            canvas.splat(W / 2 + (p[:, 0] / lx - 0.5) * W, H / 2 + (p[:, 1] / ly - 0.5) * W / 3, fade(p[:, 1]))
    canvas.save("earth-system-models", contrast=10, gamma=1.5)


def equation_discovery():
    """Noisy samples of an Euler spiral, with noise that fades out along the curve."""
    rng = np.random.default_rng(3)
    canvas = Canvas()
    n = 2400
    s = np.linspace(-3.4, 3.4, n)
    step = s[1] - s[0]
    x, y = np.cumsum(np.cos(np.pi / 2 * s**2)) * step, np.cumsum(np.sin(np.pi / 2 * s**2)) * step
    x, y = x - (x[0] + x[-1]) / 2, y - (y[0] + y[-1]) / 2
    x, y = (x + y) / np.sqrt(2), (y - x) / np.sqrt(2)  # put both ends of the spiral side by side

    noise_level = 0.09 * np.linspace(1, 0, n) ** 1.5
    kernel = np.exp(-0.5 * (np.arange(-180, 181) / 45) ** 2)
    kernel /= np.sqrt((kernel**2).sum())
    for _ in range(260):
        dx, dy = (np.convolve(rng.normal(size=n + 360), kernel, mode="valid") for _ in range(2))
        px = W / 2 + (x + noise_level * dx) * 450
        py = H / 2 - (y + noise_level * dy) * 450
        length = np.hypot(np.diff(px), np.diff(py))
        for t in (0, 0.25, 0.5, 0.75):  # fill the gaps between points
            canvas.splat((1 - t) * px[:-1] + t * px[1:], (1 - t) * py[:-1] + t * py[1:], length)
    canvas.save("equation-discovery", contrast=40, gamma=1.3)


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        jobs = [pool.submit(f) for f in (differentiable_systems, learned_simulators, earth_system_models, equation_discovery)]
        for job in jobs:
            job.result()
