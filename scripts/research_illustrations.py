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


def learned_simulators():
    """A small neural network with sine activations, fed its own output over and over."""
    rng = np.random.default_rng(0)
    canvas = Canvas()
    # picked from random networks for its attractor
    weights_in = np.array([[-0.259, 1.271, 0.942], [-1.518, -0.301, -1.696]])
    bias = np.array([-2.082, 0.128, 0.343])
    weights_out = np.array([[1.080, -1.319], [-0.374, 2.532], [-0.640, 0.242]])

    x = rng.normal(scale=0.01, size=(60000, 2))
    path = []
    for i in range(190):
        x = np.sin(x @ weights_in + bias) @ weights_out
        if i >= 60:  # let all points settle on the attractor first
            path.append(x)
    # leave out the few points that end up stuck at a fixed point
    moving = np.linalg.norm(path[-1] - path[-2], axis=1) > 1e-2
    path = np.concatenate([x[moving] for x in path])

    # align the long side of the attractor with the image, and fit it
    path -= path.mean(0)
    axes = np.linalg.svd(path[::60], full_matrices=False)[2]
    path = path @ (axes * np.sign(axes[:, :1])).T  # the sign of the axes is arbitrary
    low, high = path.min(0), path.max(0)
    scale = min(W * 0.92 / (high - low)[0], H * 0.95 / (high - low)[1])
    path = (path - (low + high) / 2) * scale
    canvas.splat(W / 2 + path[:, 0], H / 2 + path[:, 1])
    canvas.save("learned-simulators", contrast=30, gamma=1.2)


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
    """Rays of ocean waves, focused into branches by weak random currents."""
    rng = np.random.default_rng(21)
    canvas = Canvas()
    nx, ny, strength, scale = 1024, 512, 0.03, 16
    kx = 2 * np.pi * np.fft.rfftfreq(nx)[None, :]
    ky = 2 * np.pi * np.fft.fftfreq(ny)[:, None]
    field = np.fft.rfft2(rng.normal(size=(ny, nx))) * np.exp(-(kx**2 + ky**2) * scale**2 / 4)
    field *= strength / np.fft.irfft2(field, (ny, nx)).std()
    slope_x = np.fft.irfft2(1j * kx * field, (ny, nx))
    slope_y = np.fft.irfft2(1j * ky * field, (ny, nx))

    n = 60000
    x, y = np.full(n, 30.0), ny / 2 + rng.normal(size=n) * 45
    u, v = np.ones(n), np.zeros(n)
    for _ in range(1950):
        ix, iy = x.astype(int) % nx, y.astype(int) % ny
        u -= 0.5 * slope_x[iy, ix]
        v -= 0.5 * slope_y[iy, ix]
        x += 0.5 * u
        y += 0.5 * v
        px, py = (x - 20) * W / 960, (y - ny / 2) * W / 960
        # fade out towards the edges of the image
        fade = ((np.maximum(560 - x, 0) / 440) ** 8 + (np.maximum(x - 560, 0) / 280) ** 4 + (py / 195) ** 8)
        canvas.splat(px, H / 2 + py, np.exp(-fade))
    canvas.save("equation-discovery", contrast=14, gamma=1.4)


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        jobs = [pool.submit(f) for f in (differentiable_systems, learned_simulators, earth_system_models, equation_discovery)]
        for job in jobs:
            job.result()
