# ADE-FDTD modelling and optimization of electromagnetic wave interaction with collisional plasma

A computational electromagnetics study of a one-dimensional cold, unmagnetized Drude plasma slab in vacuum. The explicit Yee-grid Maxwell solver is coupled to an auxiliary differential equation (ADE) for electron current density. No commercial electromagnetic solver is used. Numba accelerates the explicit numerical loops.

## Key results

| Benchmark | Result |
|---|---:|
| Vacuum pulse speed relative error | 0.0006453% |
| Seven analytical slab tests, maximum absolute R/T/A error at 2 mm | 0.09235 percentage points |
| Mean absolute error across all 21 coefficients | 0.01584 percentage points |
| Observed grid convergence orders | 1.9882 and 1.9893 |
| Density and collision-frequency sweeps | 26 + 28 FDTD runs |
| Two-parameter analytical screening | 14,641 combinations |
| Maximum sampled analytical absorption | 98.3983% |
| FDTD verification of selected maximum at 1 mm | 98.3749% |
| Power balance error at selected maximum, 1 mm | 0.02306% |

The high-absorption case has density 8.2381e16 m^-3 and collision frequency 6.3212e10 s^-1 at 1.5 GHz. A lower-density alternative gives 98.0810% FDTD absorption at roughly 68.8% lower density. More than 90% of absorbed power is deposited in the first half of the slab for all three design cases; high absorption is not equivalent to uniform deposition.

![Optimization map and deposition profiles](figures/09_plasma_optimization.png)

## Physics and numerical method

The model uses the 1D transverse field components Ey and Hz:

- Faraday: dH/dt = -(1/mu0) dE/dx
- Ampere: dE/dt = -(1/epsilon0)(dH/dx + J)
- Drude ADE: dJ/dt + nu J = epsilon0 wp^2 E, where wp^2 = ne e^2/(me epsilon0)

The E and H nodes are staggered in space and time. The J update uses a centered collision term. Mur absorbing boundaries limit spurious reflection. The harmonic fields are sampled over complete periods for the power experiments. Forward and backward complex field amplitudes are separated using two vacuum probes on either side, with the numerical vacuum wave number. Absorption is independently obtained by integrating nu <J_mid^2>/(epsilon0 wp^2) over the plasma, then normalizing by incident power. The remaining numerical energy-balance residual is reported rather than removed by setting A=1-R-T.

The exact reference uses the transfer-matrix solution for a slab surrounded by vacuum, with exp(-i omega t) convention and epsilon_r = 1 - wp^2/[omega(omega+i nu)]. A sinc-based expression avoids a removable singularity at cutoff. The explicit collisionless stability criterion for the coupled uniform-plasma periodic test is S^2 + (wp dt/2)^2 <= 1. The production solver uses a conservative check below this limit.

## Reproduce the project

```bash
python -m pip install -r requirements.txt
python simulate.py
```

The script generates all plots and CSVs in `figures/` and `results/`, then checks five regression criteria. Alternatively, open `FDTD_Plasma_Simulation.ipynb` in Jupyter or Colab and run the cells in order. The notebook is self-contained, and does not require access to a local copy of the script. A first run includes Numba compilation. Numerical differences at roundoff level may occur with different versions and hardware.

## Experiments

| Stage | Description | Figure |
|---|---|---|
| 1 | Vacuum pulse propagation, two-probe speed validation | [Plot](figures/01_vacuum_fdtd.png) |
| 2 | Collisional and collisionless plasma field response | [Plot](figures/02_drude_plasma.png) |
| 3 | 15-frequency cutoff sweep, vacuum-normalized transmission | [Plot](figures/03_plasma_cutoff.png) |
| 4 | Reflection, transmission, independent absorption and balance | [Plot](figures/04_energy_balance.png) |
| 5 | Electron density sweep, 26 FDTD runs | [Plot](figures/05_density_study.png) |
| 6 | Collision-frequency sweep, 28 FDTD runs | [Plot](figures/06_collision_study.png) |
| 7 | Seven exact analytical benchmarks | [Plot](figures/07_analytical_validation.png) |
| 8 | Grid refinement and controlled stability experiments | [Plot](figures/08_convergence_stability.png) |
| 9 | 121 x 121 analytical screening and six FDTD design checks | [Plot](figures/09_plasma_optimization.png) |

## Repository contents

- `simulate.py`: solver, analytical model and all nine studies
- `FDTD_Plasma_Simulation.ipynb`: standalone stage-by-stage notebook
- `requirements.txt`: Python dependencies
- `figures/`: regenerated figures, one per stage
- `results/`: numerical CSV data; R, T and A columns are fractions unless marked percent
- `Technical_Report.pdf`: methodology, quantitative results and limitations
- `run_log.txt`: output of a successful consolidated run

## Scope and limitations

The slab spans 0.6 to 1.0 m in a 1.6 m vacuum domain. The model assumes prescribed uniform electron density, constant momentum-transfer collision frequency, stationary ions, cold electrons and normal incidence. It does not model ionization, self-consistent density evolution, sheath dynamics, plasma chemistry, wafer uniformity, or actual reactor geometry. Validation is analytical, not experimental. The 14,641 combinations are analytical evaluations, not FDTD runs. The best design is a sampled maximum over the specified range and not necessarily physically realizable. The lower-density design meets the 98.1% threshold analytically; its finite-grid FDTD estimate is 98.0810%, slightly below that threshold. Extremely small transmission values are subject to numerical accuracy limits. Slight departures from exact conservation are retained as error indicators.

## References and provenance

- K. S. Yee, "Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media," IEEE Transactions on Antennas and Propagation, 14(3), 302–307, 1966. DOI: 10.1109/TAP.1966.1138693.
- G. Mur, "Absorbing boundary conditions for the finite-difference approximation of the time-domain electromagnetic-field equations," IEEE Transactions on Electromagnetic Compatibility, EMC-23(4), 377–382, 1981. DOI: 10.1109/TEMC.1981.303970.
- M. A. Lieberman and A. J. Lichtenberg, *Principles of Plasma Discharges and Materials Processing*, 2nd ed., Wiley, 2005.

AI-assisted educational project: the nine experiments were run in Colab by the student, with an AI-assisted implementation. This repository consolidates and reruns those experiments, with a compiled loop for performance and reformatted figures. It is not a copy of the original notebook and should be reviewed, understood, and independently extended before being presented as personal research.
