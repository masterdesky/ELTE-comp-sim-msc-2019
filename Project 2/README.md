# Molecular dynamics

Run these commands from the Project 2 directory with GNU Make, a C++11 compiler, Python 3, NumPy, SciPy, Matplotlib and FFmpeg with libx264 on your PATH.

```sh
make run STEPS=12 PARTICLES=32
cd notebooks
python -m animate_mol 2 0 12 particles
python -m animate_mol_2 2 0 12 speeds
python -m animate_mol_3 0 12 comparison
```

The first two animations take a model number (1, 2 or 3). The third compares all models. The remaining arguments are the first frame, the exclusive stop frame and the video name without an extension. Frame zero shows the first integration step. All videos use 40 frames per second.

Run `make` to compile only. `make run` replaces the three trajectories in `out/` after all generators succeed. The videos also go in `out/`. Use distinct video names to keep earlier renders.

## Simulation settings

The Makefile defines the simulation parameters. Override them on the command line, for example with `make run BOUNDARY=periodic STEPS=100 PARTICLES=32`. The two boundary modes are `bounded` and `periodic`.

MD1 uses a fixed box and a simple cubic lattice. MD2 and MD3 use the specified density and a face-centered cubic lattice. MD3 also uses a force cutoff and a neighbor list. The pair radius must cover the cutoff. The time step is 0.01 in all three models.

## Data layout

Each file begins with `# steps particles box_length` using numeric values. Each subsequent row contains the three position components, three velocity components and three acceleration components for each particle, followed by the system energy, virial and instantaneous temperature. The speed plots use the Euclidean norm of each velocity vector. Panels share the same speed bins.
