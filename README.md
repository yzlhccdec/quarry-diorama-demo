# Quarry Diorama Demo

An interactive 3D miniature quarry swimming-hole diorama built with **Blender 5.2** and **Three.js** (`WebGL2`), featuring a real-time GPGPU shallow-water heightfield simulation, physically coupled refractive area-ratio caustics, glass cross-section water walls, rigged character animations, and procedural Web Audio ambience.

<p align="center">
  <img src="showcase/hero_t2.png" alt="Quarry Diorama Hero View" width="48%" />
  <img src="showcase/closeup_water.png" alt="Water & Caustics Close-up" width="48%" />
</p>

<p align="center">
  <img src="showcase/preview.gif" alt="Animated Preview" width="60%" />
</p>

## Quick Start

```bash
npm install
npm run dev
```

Build for production:

```bash
npm run build
npm run preview
```

## Features & Architecture

- **Real-time Physical Water (`src/water.js`)**
  - **2D Shallow-Water PDE Heightfield**: `256x256` `Float32` ping-pong FBO via Three.js `GPUComputationRenderer`, using an auto-baked wet mask from the quarry mesh for reflective rock/stair boundaries, absorbing open glass edges, subtle wind forcing, and swimmer/dive impulses.
  - **Refractive Area-Ratio Caustics**: Static light-space receiver map (`1024x1024`) paired with a `512x512` water grid refracted along 3 RGB dispersion indices (`1.329 / 1.333 / 1.338`) into an additive HDR caustics render target using Jacobian area ratios, projected onto submerged slabs, boulders, and stairs.
  - **Refractive Surface & Cross-Section Glass**: Offscreen `HalfFloat` color + depth pass, Beer-Lambert depth absorption, dual-phase scrolling micro-ripple normals blended via RNM, and meniscus/corner highlights locked to the live wave heightfield.
- **Photogrammetry-Displaced Quarry Assets (`tools/blender/build_quarry_v3.py`)**
  - Built in Blender 5.2 using Geometry Nodes triplanar 16-bit 4K displacement maps and Cycles multi-zone PBR baking (`public/assets/quarry_block.glb`, `tree_foliage.glb`, `props.glb`), aligned to `scene-contract.json`.
- **Characters, Micro-Ecosystem & Audio (`src/characters.js`, `src/ecosystems.js`, `src/audio.js`)**
  - Swinging character on dynamic rope constraints, diving/swimming character with splash particles and live heightfield wake impulses, instanced fish, wave-riding floating leaves, dragonflies, wind-animated foliage, and optional Web Audio ambience.

## Rebuilding Blender Assets (Optional)

Raw 4K source textures and scanned models (`tools/blender/textures_v3/`) are excluded from the repository due to size. Download the CC0 assets listed below into `tools/blender/textures_v3/`, then run:

```bash
blender --background --python tools/blender/build_quarry_v3.py -- ./build-out
```

## Headless Capture

```bash
npm run capture
```

## Asset Credits

- Stone, moss, sand, and boulder scans from [Poly Haven](https://polyhaven.com/license) (**CC0 1.0**):
  - Textures: `quarry_wall`, `quarry_wall_02`, `rock_face_03`, `mossy_rock`, `dense_sand`
  - 3D Scans: `boulder_01`, `rock_moss_set_01`
