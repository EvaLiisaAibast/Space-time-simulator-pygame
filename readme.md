# 2D N-Body Gravitational Dynamics Simulator

A scientifically rigorous 2D N-body gravitational field visualization and simulation tool implementing Newtonian gravity with proper softening, symplectic integration, and scalable algorithms for educational and research applications.

## Physics Model

### Gravitational Force Calculation

The simulator implements Newtonian gravity with softening to prevent numerical singularities during close encounters:

```
F = G * m1 * m2 / (r² + ε²)
```

Where:
- `G` = Gravitational constant (configurable, default: 10000.0)
- `m1, m2` = Masses of interacting bodies
- `r` = Distance between bodies
- `ε` = Softening parameter (default: 10.0)

The softening parameter ε prevents division by zero and reduces numerical instability when bodies approach each other closely.

### True N-Body Simulation

The simulator implements a true N-body simulation where every star gravitates toward every other star, not just the massive black holes. This includes:

- **Star Masses**: Each star has an actual mass (0.1-1.0 range) instead of unit mass
- **Star-Star Gravity**: Stars attract each other gravitationally (O(N²) complexity when enabled)
- **Moving Black Holes**: Black holes accelerate from mutual gravity and respond to star gravity
- **Momentum Conservation**: All momentum calculations include both stars and black holes

Toggle star-star gravity mode with the `G` key. Warning: Enabling this with 600 stars results in ~360,000 interactions per frame and will significantly impact performance.

### Integration Methods

#### Velocity Verlet (Symplectic Integrator)

The default integrator uses the Velocity Verlet algorithm, a symplectic integrator that preserves phase space volume and provides excellent long-term energy conservation:

```
r(t+Δt) = r(t) + v(t)Δt + ½a(t)Δt²
v(t+Δt) = v(t) + ½[a(t) + a(t+Δt)]Δt
```

**Advantages:**
- Symplectic (preserves geometric structure of phase space)
- Second-order accurate
- Excellent energy conservation over long integration times
- Time-reversible

#### Fourth-Order Runge-Kutta (RK4)

An alternative higher-accuracy integrator available via the `I` key:

```
k1 = f(y(t), t)
k2 = f(y(t) + k1Δt/2, t + Δt/2)
k3 = f(y(t) + k2Δt/2, t + Δt/2)
k4 = f(y(t) + k3Δt, t + Δt)
y(t+Δt) = y(t) + (k1 + 2k2 + 2k3 + k4)Δt/6
```

**Advantages:**
- Fourth-order accurate (smaller local truncation error)
- Better short-term accuracy
- Not symplectic (energy may drift over long times)

### Adaptive Timesteps

The simulator implements adaptive timesteps with substepping for improved accuracy during close encounters:

**Algorithm:**
1. Compute maximum acceleration in the system
2. Scale timestep inversely with acceleration
3. Take multiple substeps when acceleration is high
4. Maintain same total integration time

**Advantages:**
- Dramatically improves accuracy during close encounters
- Small acceleration → large timestep (efficient)
- Large acceleration → small timestep (accurate)
- Better than simple dt adjustment

Toggle adaptive timestep mode with the `T` key.

### Barnes-Hut Algorithm

For large-scale simulations (N > 100), the simulator implements the Barnes-Hut algorithm using a quadtree data structure to reduce computational complexity from O(N²) to O(N log N):

**Algorithm Overview:**
1. Partition space into hierarchical quadtree
2. Compute center of mass and total mass for each cell using actual star masses
3. For each body, approximate distant cell interactions using cell's center of mass
4. Use exact calculation for nearby bodies

**Approximation Criterion:**
A cell is treated as a single point mass if:

```
θ = s / d < θ_threshold
```

Where:
- `s` = Cell width
- `d` = Distance from body to cell center
- `θ_threshold` = Opening angle parameter (default: 0.5)

**Complexity:**
- Direct summation: O(N²)
- Barnes-Hut: O(N log N)

The Barnes-Hut implementation now correctly uses actual star masses from the simulation data structure.

## Conservation Laws

The simulator tracks three fundamental conservation quantities to validate numerical accuracy:

### Total Energy

```
E = K + U
K = Σ ½ m_i v_i²  (Kinetic energy, includes stars and black holes)
U = -Σ G m_i m_j / r_ij  (Potential energy, includes star-star and star-black hole)
```

Energy calculations now include star masses and black hole kinetic energy for accurate conservation tracking.

### Linear Momentum

```
P = Σ m_i v_i  (includes both stars and black holes)
```

Momentum is conserved when star-star gravity is enabled, accounting for all massive bodies in the system.

### Angular Momentum

```
L = Σ m_i (r_i × v_i)  (includes both stars and black holes)
```

Angular momentum is calculated about the simulation center and includes contributions from all massive bodies.

The on-screen display shows the percentage drift from initial values, allowing users to monitor numerical stability and integrator performance.

## Simulation Modes

### N-Body Random Mode

Default mode with randomly distributed test particles orbiting massive black holes. Demonstrates chaotic dynamics and gravitational scattering.

### Solar System Generator Mode

Generates a stable planetary system with:
- Central massive star (black hole)
- Multiple orbiting planets in circular orbits
- Initial velocities calculated for stable circular motion:

```
v_circular = √(GM/r)
```

This mode provides a controlled environment for studying orbital mechanics and testing integrator accuracy.

### Collision Detection and Merging

The simulator detects collisions between stars and black holes within a configurable distance threshold (default: 5.0). When a collision occurs:

- Stars merge into black holes
- Momentum is conserved: `v_new = (m1*v1 + m2*v2) / (m1 + m2)`
- Mass is summed: `m_new = m1 + m2`
- Merged stars are removed from the simulation
- Trails array is automatically resized

Toggle collision mode with the `C` key.

## Measurement Capabilities

### Field Measurements

Left-click at any point to measure:
- **Gravitational Acceleration**: `a = Σ G m_i / r_i²`
- **Gravitational Potential**: `Φ = -Σ G m_i / r_i`
- **Escape Velocity**: `v_escape = √(2|Φ|)`

### Particle Tracking

Right-click to select a particle for:
- Real-time position and velocity tracking
- Data recording (time series of kinematic and dynamic quantities)
- CSV export for external analysis

## Controls

| Key | Function |
|-----|----------|
| `L-Click` | Measure gravitational field at cursor position |
| `R-Click` | Select nearest particle for tracking |
| `1` / `2` | Select black hole #1 or #2 |
| `UP` / `DOWN` | Increase/decrease selected black hole mass |
| `S` | Toggle Solar System Generator mode |
| `I` | Toggle integrator (Verlet ↔ RK4) |
| `B` | Toggle Barnes-Hut algorithm (N > 100) |
| `G` | Toggle star-star gravity (true N-body, O(N²)) |
| `T` | Toggle adaptive timesteps with substeps |
| `C` | Toggle collision detection and merging |
| `R` | Toggle data recording / Export CSV |
| `X` | Clear measurements and selections |
| `H` | Toggle help display |

## Data Export

The simulator supports CSV export of particle trajectories including:
- Time
- Position (x, y)
- Velocity (vx, vy)
- Acceleration (ax, ay, magnitude)
- Gravitational potential
- Escape velocity

Exported data can be analyzed with external tools (Python, MATLAB, Excel, etc.) for further scientific investigation.

## Technical Specifications

### Constants

- **Softening Parameter (ε)**: 10.0
- **Gravitational Constant (G)**: 10000.0
- **Time Scale**: 0.3
- **Barnes-Hut Opening Angle (θ)**: 0.5

### Performance

- **Direct Summation**: Suitable for N < 100
- **Barnes-Hut**: Efficient for N > 100, scales to 10,000+ bodies
- **Frame Rate**: Target 60 FPS (dependent on N and algorithm)

### Numerical Considerations

1. **Energy Drift**: Symplectic integrators (Verlet) show minimal energy drift over long simulations; RK4 may exhibit gradual drift despite higher short-term accuracy.

2. **Softening**: The softening parameter ε balances numerical stability with physical accuracy. Larger ε improves stability but reduces accuracy for close encounters.

3. **Adaptive Timesteps**: When enabled, the simulation uses substepping to maintain accuracy during close encounters. This is superior to simple dt adjustment.

4. **Barnes-Hut Accuracy**: The opening angle θ controls the trade-off between speed and accuracy. Smaller θ improves accuracy at computational cost.

5. **Star-Star Gravity Performance**: Enabling true N-body star-star gravity results in O(N²) complexity. With 600 stars, this means ~360,000 interactions per frame. Use with caution on lower-performance hardware.

6. **Collision Detection**: Collision checks add O(N × M) complexity where N is stars and M is black holes. This is generally negligible compared to gravity calculations.

## Applications

### Educational
- Demonstrate Newtonian gravity and orbital mechanics
- Visualize gravitational fields and equipotential surfaces
- Illustrate conservation laws in action
- Compare integration methods

### Research
- Test N-body algorithms and integrators
- Study gravitational scattering and three-body dynamics
- Investigate orbital stability and chaos
- Benchmark computational performance

## Requirements

- Python 3.7+
- NumPy
- Pygame

## Installation

```bash
pip install numpy pygame
```

## Usage

```bash
python "space time sim ver2.py"
```

## Future Enhancements

Potential improvements for scientific applications:
- 3D extension with full vector calculus
- General relativistic corrections (Schwarzschild metric)
- Periodic boundary conditions for cosmological simulations
- Parallel computing (MPI/GPU) for large-scale simulations
- Additional integrators (Leapfrog, Yoshida, Forest-Ruth)
- Star-star collisions (currently only star-black hole collisions)
- Gravitational wave visualization

## References

- Barnes, J., & Hut, P. (1986). A hierarchical O(N log N) force-calculation algorithm. *Nature*, 324(6096), 446-449.
- Verlet, L. (1967). Computer "Experiments" on Classical Fluids. I. Thermodynamical Properties of Lennard-Jones Molecules. *Physical Review*, 159(1), 98-103.
- Hairer, E., Lubich, C., & Wanner, G. (2006). *Geometric Numerical Integration*. Springer.

## License

This software is provided for educational and research purposes.

## Author

[EvaLiisaAibast](https://github.com/EvaLiisaAibast)

---

*Note: This simulator uses 2D Newtonian gravity as a pedagogical tool. For precise astrophysical simulations, 3D general relativistic calculations are required.*
