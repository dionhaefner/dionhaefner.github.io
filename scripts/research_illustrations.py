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


def lorenz(u):
    x, y, z = u.T
    return np.stack([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z], 1)


def lorenz_step(u, dt=0.01):
    k1 = lorenz(u)
    k2 = lorenz(u + dt / 2 * k1)
    k3 = lorenz(u + dt / 2 * k2)
    k4 = lorenz(u + dt * k3)
    return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def learned_simulators():
    """The Lorenz system (left), and a small neural network trained to imitate it (right)."""
    rng = np.random.default_rng(0)
    canvas = Canvas()

    def rollout(step, n, steps, spinup):
        u = rng.normal([0, 0, 25], [8, 8, 8], (n, 3))
        out = []
        for i in range(steps + spinup):
            u = step(u)
            if i >= spinup:
                out.append(u)
        return np.array(out)

    # one hidden layer with random weights, output layer fitted by ridge regression
    train = rollout(lorenz_step, 200, 200, 300).reshape(-1, 3)
    mean, std = train.mean(0), train.std(0)
    A, b = rng.normal(0, 0.45, (3, 300)), rng.uniform(-2, 2, 300)

    def features(u):
        s = (u - mean) / std
        return np.concatenate([np.tanh(s @ A + b), s, np.ones((len(s), 1))], 1)

    F = features(train)
    coef = np.linalg.solve(F.T @ F + 1e-6 * np.eye(F.shape[1]), F.T @ (lorenz_step(train) - train))

    for step, center in [(lorenz_step, 0.27), (lambda u: u + features(u) @ coef, 0.73)]:
        path = rollout(step, 60, 2500, 200)
        for f in np.linspace(0, 1, 12, endpoint=False):  # fill the gaps between steps
            q = (1 - f) * path[:-1] + f * path[1:]
            x = W * center + (0.8 * q[..., 0] + 0.35 * q[..., 1]) * 11
            y = H / 2 - (q[..., 2] - 25) * 8.2
            canvas.splat(x.ravel(), y.ravel())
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
    """Random linear waves that share one extreme crest, and converge to the same shape around it."""
    rng = np.random.default_rng(2)
    canvas = Canvas()
    t = np.linspace(-34, 34, 5 * W)
    omega = np.linspace(0.4, 2.2, 160)
    spectrum = np.exp(-((omega - 1) ** 2) / (2 * np.where(omega < 1, 0.12, 0.22) ** 2))
    spectrum /= spectrum.sum()
    c, s = np.cos(omega[:, None] * t), np.sin(omega[:, None] * t)
    shape = spectrum @ c  # autocorrelation function
    slope = (spectrum * omega) @ s
    m2 = (spectrum * omega**2).sum()
    x = (t - t[0]) / (t[-1] - t[0]) * (W - 1)
    fade = np.exp(-((t / 21) ** 4))
    for _ in range(260):
        a, b = rng.normal(size=(2, len(omega))) * np.sqrt(spectrum)
        sea = a @ c + b @ s
        # condition on a crest of fixed height at t = 0
        sea = sea - (a.sum()) * shape - (b @ omega) / m2 * slope + 4.4 * shape
        canvas.splat(x, H * 0.48 - sea * 40, fade * np.hypot(1, np.gradient(sea * 40, x)))
    canvas.save("equation-discovery", contrast=60, gamma=1.5)


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        jobs = [pool.submit(f) for f in (differentiable_systems, learned_simulators, earth_system_models, equation_discovery)]
        for job in jobs:
            job.result()
