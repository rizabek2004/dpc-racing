# DPC Racing

Differentiable Predictive Control (DPC) for autonomous racing — a PyTorch
controller + vehicle-dynamics model trained end-to-end on real track maps
(Las Vegas Motor Speedway, Modena, Monteblanco), with a nominal NMPC
baseline built on acados.

## Simulation results

### DPC controller

One full closed-loop lap of the trained **DPC controller** on each track, without measurement noise, played at 5x speed.
Left: the car, its driven path (red), the reference (dashed) and the preview points that the controller receives (blue).
Right: velocity, lateral deviation from the reference, and position on the track.

**Monteblanco**

![DPC controller on Monteblanco](simulation_results/DPC_monteblanco_edgar.gif)

**Modena**

![DPC controller on Modena](simulation_results/DPC_modena_edgar.gif)

**Las Vegas Motor Speedway**

![DPC controller on Las Vegas Motor Speedway](simulation_results/DPC_lvms_edgar.gif)

More DPC plots: driven trajectories and noise sensitivity in [`simulation_results/`](simulation_results), and velocity,
steering and acceleration in [`state_comparison_plots/`](state_comparison_plots).

### NMPC baseline

Closed-loop simulation of the **NMPC baseline** on the three tracks: the first 100 s of each run, played at 5x speed.
Left: the car with its reference (red) and predicted (blue) trajectories. Right: velocity, lateral deviation from the
reference, and accelerations relative to their limits. No disturbances are simulated, so the
"disturbed MPC initial states" in the legend are simply the driven path.

**Monteblanco**

![NMPC baseline on Monteblanco](MPC_Racing/NMPC_monteblanco_edgar.gif)

**Modena**

![NMPC baseline on Modena](MPC_Racing/NMPC_modena_edgar.gif)

**Las Vegas Motor Speedway**

![NMPC baseline on Las Vegas Motor Speedway](MPC_Racing/NMPC_lvms_edgar.gif)

## Project structure

```
DPCModel_Racing/        # DPC model: training, closed-loop simulation, plotting
MPC_Racing/             # NMPC baseline (acados) + Pacejka vehicle simulator
racing_maps/            # track maps and trajectory logs (JSON)
simulation_results/     # DPC GIFs, trajectory & noise-sensitivity plots
state_comparison_plots/ # velocity / steering / acceleration comparison plots
TransformerMPC/
```

## Environment setup (new device)

### 1. Clone the repository

```bash
gh auth login                                # once, if not authenticated
git clone https://github.com/rizabek2004/dpc-racing.git
cd dpc-racing
```

### 2. Create the conda environment

```bash
conda create -y -n dpc-racing python=3.11
conda activate dpc-racing
pip install numpy scipy matplotlib pandas pyyaml imageio casadi torch
```

This is everything the **DPC** code needs. The **MPC** code additionally
needs acados (next step).

### 3. Build acados (required for MPC_Racing only)

acados is a C library with a Python interface; the Python package alone is
not enough — the library must be compiled once per machine.

Prerequisites: `cmake` and a C compiler (macOS: `brew install cmake`,
Ubuntu: `sudo apt install cmake build-essential`).

```bash
git clone --recursive https://github.com/acados/acados.git ~/acados
mkdir -p ~/acados/build && cd ~/acados/build
cmake -DACADOS_WITH_QPOASES=ON ..
make install -j8
```

Install the Python interface into the conda env and make the environment
variables permanent for it:

```bash
conda activate dpc-racing
pip install -e ~/acados/interfaces/acados_template

mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
cat > "$CONDA_PREFIX/etc/conda/activate.d/acados.sh" <<'EOF'
export ACADOS_SOURCE_DIR="$HOME/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:$LD_LIBRARY_PATH"
export DYLD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:$DYLD_LIBRARY_PATH"
EOF
conda deactivate && conda activate dpc-racing
```

On the first solver run acados offers to download its `tera_renderer`
binary — answer `y`.

## Running

Activate the environment first: `conda activate dpc-racing`.

**DPC** (from the repository root):

```bash
python DPCModel_Racing/simulate_trajectory.py       # closed-loop simulation
python DPCModel_Racing/draw_gif.py                  # GIFs of the simulated laps
python DPCModel_Racing/draw_map.py                  # trajectory plots
python DPCModel_Racing/draw_map_with_noise_scales.py# noise-sensitivity plots
python DPCModel_Racing/draw_states.py               # state comparison plots
python DPCModel_Racing/DPC_Racing_train_GPU.py      # training (GPU recommended)
```

Trained weights (`DPCModel_Racing/DPC_Full_Model_Racing.pth`) are included,
so simulation and plotting work without retraining.

**MPC** (must be run from inside `MPC_Racing/` — it uses relative paths):

```bash
cd MPC_Racing
python main.py
```

The track/reference data it reads lives in `MPC_Racing/Trajectories/`
(copies of the JSONs in `racing_maps/`); the active track is selected in
`MPC_Racing/Config/EDGAR/sim_main_params.yaml`.

Each run also saves a GIF in `MPC_Racing/`. For the GIFs shown above, set these values in the same file (here for Modena):

```yaml
track_file    : "track_modena.json"
ref_traj_file : "reftraj_modena_edgar.json"
live_visualization: 2       # also plot velocity, lateral deviation and accelerations
live_plot_freq: 25          # one frame every 0.5 s of simulated time
GIF_file_name           : 'NMPC_modena_edgar.gif'
```

They were rendered without a display (`MPLBACKEND=Agg`) and with `figure.dpi: 60` in a `matplotlibrc` file to keep them
small. The loop flag was added to the files afterwards.

## Credits

The NMPC baseline in `MPC_Racing/` is based on
[TUM-CONTROL](https://github.com/bzarr/TUM-CONTROL) by
Baha Zarrouki (Technical University of Munich, Institute of Automotive
Technology) — a modular simulation framework for rapid prototyping of
nonlinear, stochastic, and robust MPC for autonomous vehicle motion
control. The Pacejka single-track vehicle models, acados NMPC
formulation, planner emulator, and logging/visualization utilities
originate from that project (LGPL-3.0); this repository adapts them
(with minor compatibility fixes for recent numpy/matplotlib versions)
as a baseline for comparison against the DPC controller.

If you use the MPC components, please also cite the original work:

> B. Zarrouki, C. Wang, and J. Betz, "A Stochastic Nonlinear Model
> Predictive Control with an Uncertainty Propagation Horizon for
> Autonomous Vehicle Motion Control," *2024 American Control Conference
> (ACC)*, IEEE, 2024.
