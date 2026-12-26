# 💧 Interactive 3D Water Simulator

A GPU water sandbox written in Python with [Taichi](https://www.taichi-lang.org/). Splash it, stir it, pour it, drop objects in and move the lamp around.

<!-- Add your own capture, then uncomment: ![demo](docs/demo.gif) -->

## Features

- 3D fluid simulation using MLS-MPM (120,000 particles by default)
- Balls of different densities that float or sink and push the water
- Screen-space water rendering with reflection, refraction and depth-based absorption
- Anisotropic particle shapes for sheets and strands
- Spray and foam particles
- Movable lamp with ball shadows and caustic-style light patterns

## Getting started

Developed for an NVIDIA RTX 3050 6 GB laptop (Intel Core 5 210H) on Windows. You need a recent NVIDIA driver and 64-bit Python 3.12. The CUDA Toolkit is not required.

```bash
git clone https://github.com/bluetreesandredskies/water-sim.git
cd water-sim
py -3.12 -m pip install -r requirements.txt
py -3.12 water_sim.py          # 120k particles
py -3.12 water_sim.py fast     # 70k particles
py -3.12 water_sim.py high     # 180k particles
```

On Linux, use `python3.12` instead of `py -3.12`. The presets also change the amount of water.

## Controls

| Input | Action |
|---|---|
| Left-drag a ball or the lamp | Move it (balls can be thrown) |
| Left-drag elsewhere | Stir the water |
| Right-drag | Rotate the camera |
| W / S | Zoom |
| Arrow keys, Q / E | Move the lamp, lower / raise it |
| 1 / 2 / 3 | Drop a wood / steel / beach ball |
| 4 | Drop a blob of water |
| Space | Pour a stream (recycles existing water) |
| C / R / P / Esc | Clear balls / reset water / pause / quit |

## The physics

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

### Rendering

```mermaid
flowchart LR
  A[Particles] --> B[Smooth and fit ellipsoids]
  B --> C[Depth and thickness]
  C --> D[Filter surface]
  D --> E[Shade]
```

- **Refraction:** Snell's law with water's index of 1.333
- **Reflectance:** Schlick's approximation of Fresnel
- **Color:** Beer–Lambert absorption, `I = I₀·exp(-kd)`, strongest in red
- **Caustics:** estimated from the curvature of a water height map

## How realistic is it?

This is a real-time visual simulation, **not a validated engineering (CFD) tool**.

| Aspect | Real water | This project |
|---|---|---|
| Speed of sound | about 1,480 m/s | about 11 m/s, to allow larger time steps |
| Surface tension | Shapes droplets | Not modelled |
| Smallest detail | Far below 1 mm | Grid cells about 16 mm, taking the tank as 1 m |
| Spray and foam | Air–water interaction | Simplified visual particles |
| Objects | Full rigid-body motion | Spheres only, no rotation |
| Time | Real time | Runs in slow motion |

## Experiments to try

Change one value at a time near the top of `water_sim.py` and record what happens.

| Parameter | Default | Try | Watch for |
|---|---|---|---|
| `VISC` | 0.006 | 0.05 | Thicker, calmer flow |
| `BULK` | 120 | 200 (lower `DT` to 4.5e-4) | Less compression |
| `G` | 9.8 | 1.6 | Moon-like gravity |
| `RAD` | 0.009 | 0.007–0.012 | Surface detail against holes |

Large changes can make the simulation unstable.

## Roadmap

- [ ] Publish FPS benchmarks for each preset
- [ ] Surface tension
- [ ] Boxes and imported meshes, with rotation
- [ ] Sparse or finer grid for thinner sheets
- [ ] Better foam and bubbles
- [ ] Offline "cinematic" video export
- [ ] Validate against a dam-break experiment
- [ ] Explore a C++ / Vulkan or CUDA version

## References

- Hu et al., *A Moving Least Squares Material Point Method* (SIGGRAPH 2018)
- Jiang et al., *The Affine Particle-In-Cell Method* (SIGGRAPH 2015)
- Yu and Turk, *Reconstructing Surfaces of Particle-Based Fluids Using Anisotropic Kernels* (2013)
- Truong and Yuksel, *A Narrow-Range Filter for Screen-Space Fluid Rendering* (2018)

The surface filter, anisotropy and spray here are simplified versions of published ideas.

## Contributing

Issues and pull requests are welcome. For performance reports, include your GPU, preset, and the **sim** and **render** times shown in the window.

## License

[MIT](LICENSE)
