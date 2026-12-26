<div align="center">

# 🌊 water-sim

**A real-time, interactive 3D water sandbox that runs on your GPU**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Taichi](https://img.shields.io/badge/Taichi-1.7.4-000000)
![CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

<img src="docs/demo.gif" alt="Water collapsing and splashing around a floating ball" width="720">

<sub>Frames from the simulator, rendered offline on a CPU. Playback speed is not a performance measure.</sub>

[Quick start](#-quick-start) · [Controls](#-controls) · [Physics](#-the-physics) · [Experiments](#-experiments) · [Roadmap](#-roadmap)

</div>

---

## ✨ Highlights

| | |
|---|---|
| 🧪 **Physics** | MLS-MPM with APIC transfers, 120,000 particles by default |
| 💎 **Rendering** | Reflection, refraction, absorption and caustic-style light |
| 💦 **Detail** | Stretched and flattened particle surfaces, spray and foam |
| 🔊 **Sound** | Synthesized splashes positioned relative to the camera (headphones recommended) |
| 🎮 **Interaction** | Stir, pour, throw balls and drag the lamp |

## 🚀 Quick start

> [!IMPORTANT]
> You need an NVIDIA GPU with a recent driver and 64-bit **Python 3.12**. The CUDA Toolkit is not required.

```bash
git clone https://github.com/bluetreesandredskies/water-sim.git
cd water-sim
py -3.12 -m pip install -r requirements.txt
py -3.12 water_sim.py
```

On Linux, use `python3.12` instead of `py -3.12`.

<details>
<summary><b>⚙️ Quality presets</b></summary>

| Command | Particles |
|---|---|
| `py -3.12 water_sim.py fast` | 70,000 |
| `py -3.12 water_sim.py` | 120,000 |
| `py -3.12 water_sim.py high` | 180,000 |

Presets also change the amount of water. Developed on an RTX 3050 6 GB laptop with an Intel Core 5 210H.
</details>

## 🎮 Controls

| Input | Action |
|---|---|
| <kbd>Left drag</kbd> | Move a ball or the lamp, or stir the water |
| <kbd>Right drag</kbd> | Rotate the camera |
| <kbd>W</kbd> <kbd>S</kbd> | Zoom |
| <kbd>←</kbd> <kbd>→</kbd> <kbd>↑</kbd> <kbd>↓</kbd> | Move the lamp |
| <kbd>Q</kbd> <kbd>E</kbd> | Lower or raise the lamp |
| <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> | Drop a wood, steel or beach ball |
| <kbd>4</kbd> | Drop a block of water |
| <kbd>Space</kbd> | Pour a stream (recycles existing water) |
| <kbd>M</kbd> | Mute or unmute sound |
| <kbd>C</kbd> <kbd>R</kbd> <kbd>P</kbd> <kbd>Esc</kbd> | Clear balls, reset water, pause, quit |

## 🔬 The physics

```mermaid
flowchart LR
  P[Particles] -->|mass, momentum, stress| G[Grid]
  G -->|gravity, walls, objects| G
  G -->|velocity, gradient| P
  P --> S[Fit ellipsoids] --> F[Filter surface] --> R[Shade]
```

<details>
<summary><b>📐 Show the equations</b></summary>

Water obeys conservation of mass and momentum:

```math
\frac{D\rho}{Dt} + \rho\,\nabla\cdot\mathbf{v} = 0, \qquad
\rho\frac{D\mathbf{v}}{Dt} = \nabla\cdot\boldsymbol{\sigma} + \rho\,\mathbf{g}
```

The water is treated as **weakly compressible**, with a little viscosity:

```math
p = K(1 - J), \qquad \boldsymbol{\sigma} = -p\,\mathbf{I} + \mu\,(\mathbf{C} + \mathbf{C}^T)
```

`J` is the local volume ratio, `K` the bulk modulus, `μ` the viscosity and `C` the local velocity gradient.

### Solver: MLS-MPM with APIC transfers

Particles carry the water. A 64³ grid computes forces. Each time step:

1. **Particle to grid:** transfer mass and momentum, including stress.

```math
m_i = \sum_p w_{ip} m_p, \qquad
(m\mathbf{v})_i = \sum_p w_{ip}\left[m_p\mathbf{v}_p + \left(m_p\mathbf{C}_p - \frac{4\,\Delta t\, V_p}{\Delta x^2}\boldsymbol{\sigma}_p\right)(\mathbf{x}_i - \mathbf{x}_p)\right]
```

2. **Grid update:** apply gravity, walls, mouse forces and ball collisions.
3. **Grid to particle:** recover velocity and its gradient, then move.

```math
\mathbf{v}_p = \sum_i w_{ip}\mathbf{v}_i, \quad
\mathbf{C}_p = \frac{4}{\Delta x^2}\sum_i w_{ip}\mathbf{v}_i(\mathbf{x}_i - \mathbf{x}_p)^T, \quad
J_p \leftarrow J_p\,(1 + \Delta t\,\mathrm{tr}\,\mathbf{C}_p)
```

The weights `w` are quadratic B-splines. Impulses removed from the grid at a ball's surface are applied back to the ball.
</details>

<details>
<summary><b>🖼️ Show the rendering methods</b></summary>

- **Refraction:** Snell's law with a refractive index of 1.333
- **Reflectance:** Schlick's approximation of Fresnel
- **Color:** Beer–Lambert absorption, strongest in red
- **Caustics:** estimated from the curvature of a water height map
</details>

## ⚖️ Real water vs. this project

> [!NOTE]
> This is a visual simulation built on real physics, **not a validated CFD tool**.

| Aspect | Real water | This project |
|---|---|---|
| Speed of sound | about 1,480 m/s | about 11 m/s, to allow larger time steps |
| Surface tension | Shapes droplets | Not modelled |
| Smallest detail | Far below 1 mm | Grid cells about 16 mm, taking the tank as 1 m |
| Spray and foam | Air–water interaction | Simplified visual particles |
| Objects | Full rigid-body motion | Spheres only, no rotation |
| Time | Real time | Runs in slow motion |

## 🧪 Experiments

Change one value at a time near the top of `water_sim.py` and record what happens.

| Parameter | Default | Try | Watch for |
|---|---|---|---|
| `VISC` | 0.006 | 0.05 | Thicker, calmer flow |
| `BULK` | 120 | 200 (lower `DT` to 4.5e-4) | Less compression |
| `G` | 9.8 | 1.6 | Moon-like gravity |
| `RAD` | 0.009 | 0.007–0.012 | Surface detail against holes |

Large changes can make the simulation unstable.

## 🗺️ Roadmap

**Next**
- [ ] FPS benchmarks for each preset
- [ ] Boxes and imported meshes, with rotation
- [ ] Better foam and bubbles

**Later**
- [ ] Surface tension
- [ ] Sparse or finer grid for thinner sheets
- [ ] Offline cinematic video export

**Research**
- [ ] Validate against a dam-break experiment
- [ ] Explore a C++ with Vulkan or CUDA version

## 📚 References

- Hu et al., *A Moving Least Squares Material Point Method* (SIGGRAPH 2018)
- Jiang et al., *The Affine Particle-In-Cell Method* (SIGGRAPH 2015)
- Yu and Turk, *Reconstructing Surfaces of Particle-Based Fluids Using Anisotropic Kernels* (2013)
- Truong and Yuksel, *A Narrow-Range Filter for Screen-Space Fluid Rendering* (2018)

The surface filter, anisotropy and spray here are simplified versions of published ideas.

## 🤝 Contributing

Issues and pull requests are welcome. For performance reports, include your GPU, preset, and the **sim** and **render** times shown in the window.

## 📄 License

[MIT](LICENSE)
