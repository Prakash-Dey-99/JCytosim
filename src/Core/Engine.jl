#=
================================================================================
 Core/Engine.jl  —  J-Cytosim Simulation Engine & Integration Loop Orchestrator
================================================================================

 MODULE PURPOSE
 --------------
 This file implements the top-level `SimulationEngine{D,T,N,AT}` struct and its
 associated `step!` / `run!` driver, which orchestrates every sub-system of
 J-Cytosim into a single, coherent integration step. It is the ONLY entry-point
 that user code and benchmark scripts need to interact with after system setup:

     engine = build_engine(...)   # once
     run!(engine, 10_000)         # simulate

 The Engine owns no physics: it is a PURE ORCHESTRATOR that calls the correct
 sequence of functions from Mechanics/, Kinetics/, and Core/Kernels.jl in the
 right order every timestep.


 INTEGRATION LOOP — PHASE SEQUENCE
 ────────────────────────────────────
 Each call to `step!(engine)` executes exactly six phases in order:

 ┌─────────────────────────────────────────────────────────────────────────────┐
 │ Phase 1 — ZERO FORCES                                                       │
 │   zero_forces_parallel!(ps)                                                 │
 │   Clears ps.forces to 0 using memset (CPU) or a GPU kernel (GPU).          │
 │                                                                             │
 │ Phase 2 — ELASTIC FORCES                                                    │
 │   compute_elastic_forces_parallel!(ps, fs, fiber_type_params)               │
 │   Hookean stretching + discrete curvature bending for all active fibers.   │
 │   Dispatches to serial (CPU) or KA fiber-level kernels (GPU).              │
 │                                                                             │
 │ Phase 3 — STERIC FORCES          [if use_steric_forces]                    │
 │   update_steric_system!(steric_cache, ps, fs)                               │
 │   compute_steric_forces!(ps, fs, steric_cache, steric_params, …)           │
 │   Soft-core excluded-volume repulsion via CellListMap.jl.                  │
 │   Always runs on CPU (see module header for GPU roadmap).                  │
 │                                                                             │
 │ Phase 4 — BOUNDARY FORCES                                                   │
 │   apply_boundary_forces!(ps, space, boundary_stiffness)                    │
 │   Quadratic penalty confinement forces from Geometry/Spaces.jl.            │
 │                                                                             │
 │ Phase 5 — STOCHASTIC KINETICS    [if use_kinetics]                         │
 │   advance_kinetics!(kinetic_cache, cs, ps, fs, …, dt)                      │
 │   Gillespie FRM: motor binding/unbinding/stepping events.                  │
 │   Uses the DETERMINISTIC forces from phases 2–4 (before motor springs      │
 │   and thermal noise are added) as the load force input to the Bell model.  │
 │                                                                             │
 │ Phase 6 — SOLVER STEP (motor springs + thermal noise + Euler integration)  │
 │   Dispatches based on backend:                                              │
 │   CPU → overdamped_step!(ps, cs, fs, solver_cache, …, dt)  [serial]       │
 │   GPU → apply_motor_spring_forces! + launch_thermal_noise!                 │
 │           + launch_integrate_positions! + integrate_complex_positions!      │
 │                                                                             │
 │ Update: engine.time += dt,  engine.step_count += 1                         │
 └─────────────────────────────────────────────────────────────────────────────┘

 PHASE ORDERING RATIONALE
 ─────────────────────────
 The kinetics phase (5) is placed AFTER elastic+steric+boundary force assembly
 (phases 2–4) but BEFORE the motor spring and thermal injections (phase 6).
 This ensures:

 1. Bell-model unbinding rates use the DETERMINISTIC mechanical load
    (elastic+steric+boundary), not the noisy total force including thermal
    fluctuations — physically correct because thermal fluctuations average to
    zero on the kinetic timescale.

 2. Motor spring forces (phase 6) are computed AFTER kinetics, using the
    UPDATED binding state (post-kinetics handles). This prevents a single-step
    lag between a BIND event and the motor spring taking effect.

 3. The "split-operator" architecture decouples mechanics and kinetics within
    each dt, which is valid when dt ≪ 1/k_off (the kinetic timescale). For
    systems where this is violated (very fast kinetics), reduce dt.


 CPU vs GPU BACKEND DISPATCH
 ────────────────────────────
 The Engine detects the active compute backend at the START of each `step!`
 call (via `get_backend(ps)`), allowing runtime switching. Two internal
 dispatch functions handle the backend-specific solver:

   `_cpu_solver_phase!`  — calls the serial `overdamped_step!` from Solvers.jl
   `_gpu_solver_phase!`  — calls KA launch wrappers from Kernels.jl in sequence

 **Steric forces (Phase 3) always execute on CPU** via CellListMap.jl,
 regardless of the system backend. For GPU simulations with steric forces
 enabled, this requires a device→host transfer of positions before the steric
 pass and a host→device transfer of forces afterwards. This overhead is
 acceptable for typical simulation parameters (steric forces update every step
 but position arrays are small: n_nodes × D × sizeof(T) bytes). A fully GPU-
 native steric kernel is deferred to a future Phase 6C.

 **Kinetics (Phase 5) always executes on CPU** because:
 1. Motor complex counts are typically 10²–10⁴ (small compared to 10⁵–10⁶ nodes).
 2. Gillespie SSA requires sequential event selection (inherently serial).
 3. Kinetic state (handles array) requires CPU-side integer manipulation.


 CALLBACK SYSTEM
 ────────────────
 `run!(engine, n_steps; callbacks, callback_interval)` accepts a
 `Vector{<:Function}` of callback functions, each with signature:

     callback(engine::SimulationEngine) -> Nothing

 Callbacks are called every `callback_interval` steps, AFTER the full step
 completes (including time update). They may write trajectories, compute
 statistics, plot, or trigger adaptive timestep adjustments.


 HEALTH MONITORING
 ─────────────────
 When `check_health=true` in `run!`, the engine calls `_health_check(engine)`
 every `callback_interval` steps to detect NaN/Inf in positions. If detected,
 simulation halts with a warning rather than silently propagating bad state.

================================================================================
=#

using StaticArrays
using LinearAlgebra
using Printf

# ============================================================================
# EngineStats — Per-Step Diagnostic Snapshot
# ============================================================================

"""
    EngineStats{T<:AbstractFloat}

Immutable snapshot of simulation diagnostics at a specific step.
Returned by [`collect_stats`](@ref) and optionally logged by callbacks.

# Fields
- `time::T`: Simulation time at snapshot [s].
- `step::Int`: Step count at snapshot.
- `n_bound_handles::Int`: Total bound motor/crosslinker handles.
- `mean_speed::T`: Mean fiber node speed [μm/s].
- `max_displacement::T`: Maximum node displacement in last step [μm].
- `elastic_energy::T`: Total elastic potential energy [pN·μm].
- `n_kinetic_events::Int`: Number of KMC events fired in the last step
  (set to `0` if kinetics is disabled).

# Examples
```julia
stats = collect_stats(engine)
println("t=\$(stats.time) s, bound=\$(stats.n_bound_handles), KE=\$(stats.elastic_energy) pN·μm")
```
"""
struct EngineStats{T<:AbstractFloat}
    time              :: T
    step              :: Int
    n_bound_handles   :: Int
    mean_speed        :: T
    max_displacement  :: T
    elastic_energy    :: T
    n_kinetic_events  :: Int
end

function Base.show(io::IO, s::EngineStats{T}) where {T}
    @printf(io, "EngineStats{%s}(t=%.3e s, step=%d, bound=%d, v̄=%.3e μm/s, E=%.3e pN·μm)",
            T, s.time, s.step, s.n_bound_handles, s.mean_speed, s.elastic_energy)
end

# ============================================================================
# SimulationEngine{D,T,N,AT} — The Central Simulation State Container
# ============================================================================

"""
    SimulationEngine{D, T<:AbstractFloat, N, AT<:AbstractVector{T}}

Mutable struct bundling ALL simulation state, parameters, and caches into a
single handle. After construction via [`build_engine`](@ref), the only
functions users need are [`step!`](@ref) and [`run!`](@ref).

# Type Parameters
- `D`: Spatial dimensionality (`2` or `3`).
- `T`: Numeric precision (`Float32` or `Float64`).
- `N`: Motor complex valence — the `N` in `ComplexSystem{D,T,N,AT}`.
  Set `N=2` for two-headed motors (kinesin-like); `N=1` for single-headed;
  `N=0` for simulations without motor complexes.
- `AT`: Array backend (`Vector{T}` for CPU; `CuArray{T,1}` for CUDA GPU, etc.).

# Fields
**Data systems:**
- `ps::PointSystem{D,T,AT}`: Global fiber node pool (positions, forces, velocities).
- `fs::FiberSystem{D,T,AT}`: Fiber metadata (rigidity, rest_length, n_points, type_id).
- `cs::ComplexSystem{D,T,N,AT}`: Motor/crosslinker complex pool (positions, handles).
- `space::AbstractSpace{D,T}`: Confining geometry (sphere, box, cylinder, etc.).

**Computational caches:**
- `steric_cache::StericsCache{D,T}`: CellListMap cell list for steric forces.
- `kinetic_cache::KineticCache{T}`: KMC event list and cumulative rate table.
- `solver_cache::SolverCache{D,T}`: Integration RNG and complex body force buffer.
- `thermal_cache::ThermalNoiseCache{D,T,AT}`: Pre-allocated noise buffer for GPU thermal kernel.

**Per-species parameters:**
- `fiber_type_params::Vector{FiberTypeParameters{T}}`: Elastic constants per fiber species.
- `fiber_solver_params::Vector{FiberSolverParameters{T}}`: Drag coefficients per fiber species.
- `motor_kinetic_params::Vector{MotorKineticParameters{T}}`: KMC rates per motor species.
- `motor_solver_params::Vector{MotorSolverParameters{T}}`: Spring stiffness/drag per motor species.
- `steric_params::StericsParameters{T}`: Global steric force configuration.
- `pc::PhysicalConstants{T}`: kBT, temperature, viscosity.

**Type ID arrays:**
- `type_ids_complex::Vector{Int32}`: 1-based species ID per complex slot in `cs`.
  `type_ids_complex[i] = k` means complex `i` uses `motor_kinetic_params[k]`
  and `motor_solver_params[k]`.

**Configuration:**
- `kernel_config::KernelConfig`: Workgroup sizes for KA kernels (GPU path).
- `dt::T`: Mechanical integration timestep [s].
- `boundary_stiffness::T`: Confinement penalty force stiffness [pN/μm].

**Feature flags:**
- `use_thermal_noise::Bool`: Enable Brownian fluctuations (default `true`).
- `use_steric_forces::Bool`: Enable excluded-volume repulsion (default `true`).
- `use_kinetics::Bool`: Enable stochastic KMC kinetics (default `true`).

**Time tracking:**
- `time::Base.RefValue{T}`: Current simulation time [s]. Incremented by `dt` each step.
- `step_count::Base.RefValue{Int}`: Total number of completed integration steps.
- `last_n_events::Base.RefValue{Int}`: Number of KMC events fired in the most recent step.
"""
mutable struct SimulationEngine{D, T<:AbstractFloat, N, AT<:AbstractVector{T}}
    # ── Data systems ──────────────────────────────────────────────────────
    ps    :: PointSystem{D,T,AT}
    fs    :: FiberSystem{D,T,AT}
    cs    :: ComplexSystem{D,T,N,AT}
    space :: AbstractSpace{D,T}

    # ── Caches ────────────────────────────────────────────────────────────
    steric_cache  :: StericsCache{D,T}
    kinetic_cache :: KineticCache{T}
    solver_cache  :: SolverCache{D,T}
    thermal_cache :: ThermalNoiseCache{D,T,AT}

    # ── Per-species parameters ─────────────────────────────────────────────
    fiber_type_params    :: Vector{FiberTypeParameters{T}}
    fiber_solver_params  :: Vector{FiberSolverParameters{T}}
    motor_kinetic_params :: Vector{MotorKineticParameters{T}}
    motor_solver_params  :: Vector{MotorSolverParameters{T}}
    steric_params        :: StericsParameters{T}
    pc                   :: PhysicalConstants{T}

    # ── Type ID arrays ─────────────────────────────────────────────────────
    type_ids_complex :: Vector{Int32}

    # ── Kernel configuration ───────────────────────────────────────────────
    kernel_config :: KernelConfig

    # ── Integration parameters ─────────────────────────────────────────────
    dt                 :: T
    boundary_stiffness :: T

    # ── Feature flags ──────────────────────────────────────────────────────
    use_thermal_noise :: Bool
    use_steric_forces :: Bool
    use_kinetics      :: Bool

    # ── Time tracking ──────────────────────────────────────────────────────
    time           :: Base.RefValue{T}
    step_count     :: Base.RefValue{Int}
    last_n_events  :: Base.RefValue{Int}
end

function Base.show(io::IO, eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    @printf(io,
        "SimulationEngine{%dD,%s,N=%d}(\n  t=%.4e s, step=%d\n  fibers=%d/%d, nodes=%d/%d, complexes=%d/%d\n  dt=%.2e s, backend=%s\n)",
        D, T, N,
        eng.time[], eng.step_count[],
        eng.fs.n_active, eng.fs.capacity,
        eng.ps.n_active, eng.ps.capacity,
        eng.cs.n_active, eng.cs.capacity,
        eng.dt,
        string(typeof(KernelAbstractions.get_backend(eng.ps.positions[1]))),
    )
end

# ============================================================================
# build_engine — Primary Constructor
# ============================================================================

"""
    build_engine(ps, fs, cs, space,
                 fiber_type_params, fiber_solver_params,
                 motor_kinetic_params, motor_solver_params,
                 steric_params, pc;
                 type_ids_complex,
                 dt,
                 boundary_stiffness = 1000.0,
                 use_thermal_noise  = true,
                 use_steric_forces  = true,
                 use_kinetics       = true,
                 kernel_config      = DEFAULT_KERNEL_CONFIG,
                 rng_seed_solver    = 0xcafe1234,
                 rng_seed_kinetic   = 0xdeadbeef,
                 kinetic_capacity   = 1024) where {D,T,N,AT}
        -> SimulationEngine{D,T,N,AT}

Construct and initialize a `SimulationEngine` from fully populated data
systems and parameter structs. All caches are built and initialized here;
no further setup is required before calling `step!` or `run!`.

# Required Positional Arguments
- `ps`: Pre-populated [`PointSystem{D,T,AT}`](@ref) with fiber node positions.
- `fs`: Pre-populated [`FiberSystem{D,T,AT}`](@ref) with fiber metadata.
- `cs`: Pre-populated [`ComplexSystem{D,T,N,AT}`](@ref) with motor positions
  and initial handle states.
- `space`: [`AbstractSpace{D,T}`](@ref) defining the confinement geometry.
- `fiber_type_params`: `Vector{FiberTypeParameters{T}}` — one per fiber species.
- `fiber_solver_params`: `Vector{FiberSolverParameters{T}}` — one per fiber species.
- `motor_kinetic_params`: `Vector{MotorKineticParameters{T}}` — one per motor species.
- `motor_solver_params`: `Vector{MotorSolverParameters{T}}` — one per motor species.
- `steric_params`: `StericsParameters{T}` — global steric configuration.
- `pc`: `PhysicalConstants{T}` — kBT, temperature, viscosity.

# Keyword Arguments
- `type_ids_complex`: `AbstractVector{<:Integer}` of length ≥ `cs.capacity`,
  mapping each complex slot to its species index into `motor_*_params`.
  Must be provided explicitly; no default.
- `dt`: Integration timestep [s]. Must be positive.
- `boundary_stiffness`: Confinement penalty stiffness [pN/μm] (default `1000.0`).
- `use_thermal_noise`: Enable Langevin thermal forces (default `true`).
  Set `false` for deterministic force-balance tests.
- `use_steric_forces`: Enable excluded-volume repulsion (default `true`).
  Set `false` to benchmark elastic forces in isolation.
- `use_kinetics`: Enable stochastic motor kinetics (default `true`).
  Set `false` for pure mechanics validation.
- `kernel_config`: `KernelConfig` for GPU workgroup sizes (default
  `DEFAULT_KERNEL_CONFIG`).
- `rng_seed_solver`: RNG seed for `SolverCache` (thermal noise). Default
  `0xcafe1234`. Use a fixed value for reproducible Brownian dynamics.
- `rng_seed_kinetic`: RNG seed for `KineticCache` (Gillespie SSA). Default
  `0xdeadbeef`.
- `kinetic_capacity`: Initial event buffer capacity for `KineticCache`
  (default `1024`). Grows automatically but set larger if `n_motors * 20`
  exceeds this.

# Returns
A fully initialized `SimulationEngine{D,T,N,AT}` with:
  - Steric cell list built and ready for the first step.
  - Thermal noise buffer allocated and `fiber_type_of_node` precomputed.
  - Solver and kinetic RNGs seeded.
  - `time = 0`, `step_count = 0`.

# Examples
```julia
D, T, AT = 3, Float64, Vector{Float64}
ps  = PointSystem{D,T,AT}(n_fibers * stride)
fs  = FiberSystem{D,T,AT}(n_fibers, stride)
cs  = ComplexSystem{D,T,2,AT}(n_motors)
# ... populate ps, fs, cs with initial conditions ...
space = BoxSpace(SVector(0.0,0.0,0.0), SVector(5.0,5.0,5.0))

engine = build_engine(ps, fs, cs, space,
    [FiberTypeParameters{T}(stretch_stiffness=1e5, steric_radius=0.012)],
    [FiberSolverParameters{T}(drag_coefficient=1e-3)],
    [MotorKineticParameters{T}(k_on=5.0, k_off_0=1.0, k_step_0=100.0,
                                F_detach=3.0, F_stall=6.0,
                                step_size=0.008, binding_radius=0.05)],
    [MotorSolverParameters{T}(link_stiffness=0.3, drag_coefficient=2e-3)],
    StericsParameters(fiber_type_params, 500.0),
    PhysicalConstants{T}();
    type_ids_complex = fill(Int32(1), cs.capacity),
    dt = 1e-5,
)

run!(engine, 10_000; verbose=true, callback_interval=500)
```
"""
function build_engine(
        ps                 :: PointSystem{D,T,AT},
        fs                 :: FiberSystem{D,T,AT},
        cs                 :: ComplexSystem{D,T,N,AT},
        space              :: AbstractSpace{D,T},
        fiber_type_params  :: Vector{<:FiberTypeParameters{T}},
        fiber_solver_params :: Vector{<:FiberSolverParameters{T}},
        motor_kinetic_params :: Vector{<:MotorKineticParameters{T}},
        motor_solver_params  :: Vector{<:MotorSolverParameters{T}},
        steric_params      :: StericsParameters{T},
        pc                 :: PhysicalConstants{T};
        type_ids_complex   :: AbstractVector{<:Integer},
        dt                 :: Real,
        boundary_stiffness :: Real    = T(1000.0),
        use_thermal_noise  :: Bool    = true,
        use_steric_forces  :: Bool    = true,
        use_kinetics       :: Bool    = true,
        kernel_config      :: KernelConfig = DEFAULT_KERNEL_CONFIG,
        rng_seed_solver    :: Integer = 0xcafe1234,
        rng_seed_kinetic   :: Integer = 0xdeadbeef,
        kinetic_capacity   :: Int     = 1024,
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}

    @assert dt > 0              "dt must be positive (got $dt)."
    @assert boundary_stiffness >= 0 "boundary_stiffness must be non-negative."
    @assert length(type_ids_complex) >= cs.capacity "type_ids_complex must have length ≥ cs.capacity."

    # Build all caches.
    steric_cache  = build_steric_system(ps, fs, steric_params, space)
    kinetic_cache = build_kinetic_cache(T; initial_capacity = kinetic_capacity,
                                             seed = rng_seed_kinetic)
    solver_cache  = build_solver_cache(D, T, cs.capacity; seed = rng_seed_solver)
    thermal_cache = build_thermal_noise_cache(ps, fs)

    # Ensure type_ids_complex is the right element type.
    ids_i32 = Vector{Int32}(type_ids_complex)

    return SimulationEngine{D,T,N,AT}(
        ps, fs, cs, space,
        steric_cache, kinetic_cache, solver_cache, thermal_cache,
        Vector{FiberTypeParameters{T}}(fiber_type_params),
        Vector{FiberSolverParameters{T}}(fiber_solver_params),
        Vector{MotorKineticParameters{T}}(motor_kinetic_params),
        Vector{MotorSolverParameters{T}}(motor_solver_params),
        steric_params,
        pc,
        ids_i32,
        kernel_config,
        T(dt),
        T(boundary_stiffness),
        use_thermal_noise,
        use_steric_forces,
        use_kinetics,
        Ref(zero(T)),    # time
        Ref(0),          # step_count
        Ref(0),          # last_n_events
    )
end

# ============================================================================
# _cpu_solver_phase! — Serial Overdamped Integration (CPU Path)
# ============================================================================

"""
    _cpu_solver_phase!(eng::SimulationEngine)

Execute the motor-spring + thermal + integration phase on the CPU using the
serial `overdamped_step!` from `Mechanics/Solvers.jl`.

Called by `step!` when `get_backend(eng.ps) isa KernelAbstractions.CPU`.

Passes `use_thermal_noise` from the engine config to `overdamped_step!`.
"""
function _cpu_solver_phase!(eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    overdamped_step!(
        eng.ps, eng.cs, eng.fs,
        eng.solver_cache,
        eng.fiber_solver_params,
        eng.motor_solver_params,
        eng.pc,
        eng.type_ids_complex,
        eng.dt;
        use_thermal_noise = eng.use_thermal_noise,
    )
end

# ============================================================================
# _gpu_solver_phase! — KA-Kernel Overdamped Integration (GPU Path)
# ============================================================================

"""
    _gpu_solver_phase!(eng::SimulationEngine)

Execute the motor-spring + thermal + integration phase on GPU using
KernelAbstractions kernels from `Core/Kernels.jl`.

Sequence:
1. `apply_motor_spring_forces!` — motor stalk springs onto ps.forces and
   sc.complex_forces (serial; motors are few relative to nodes).
2. `launch_thermal_noise!` — GPU kernel: fill noise buf, scale, add to
   ps.forces.
3. `launch_integrate_positions!` — GPU kernel: Euler step for fiber nodes.
4. `integrate_complex_positions!` — serial Euler step for motor bodies
   (complex count typically ≪ node count; GPU kernel not warranted).

Called by `step!` when `get_backend(eng.ps)` is a non-CPU backend.
"""
function _gpu_solver_phase!(eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    # Step 1: Motor stalk spring forces (serial — O(N_motors × N) ≪ O(N_nodes))
    apply_motor_spring_forces!(
        eng.ps, eng.cs, eng.fs,
        eng.solver_cache,
        eng.motor_solver_params,
        eng.type_ids_complex,
    )

    # Step 2: Thermal Brownian noise (GPU kernel)
    if eng.use_thermal_noise
        launch_thermal_noise!(
            eng.ps,
            eng.thermal_cache,
            eng.fiber_solver_params,
            eng.pc,
            eng.dt,
            eng.solver_cache.rng;
            cfg = eng.kernel_config,
        )
    end

    # Step 3: Euler integration of fiber node positions (GPU kernel)
    launch_integrate_positions!(
        eng.ps,
        eng.fs,
        eng.fiber_solver_params,
        eng.thermal_cache,
        eng.dt;
        cfg = eng.kernel_config,
    )

    # Step 4: Euler integration of motor body positions (serial — motor bodies are few)
    # thermal_noise = false: thermal was already injected into ps.forces in step 2
    # and the body forces in sc.complex_forces don't include thermal for bodies yet.
    # We add thermal to complex bodies here if use_thermal_noise is true.
    integrate_complex_positions!(
        eng.cs,
        eng.solver_cache,
        eng.motor_solver_params,
        eng.type_ids_complex,
        eng.pc,
        eng.dt,
        eng.use_thermal_noise,   # adds thermal noise to complex body motion
    )
end

# ============================================================================
# step! — Single Integration Step
# ============================================================================

"""
    step!(engine::SimulationEngine) -> SimulationEngine

Execute one full mechanical + kinetic integration step, advancing the
simulation by `engine.dt` seconds. Mutates `engine.ps`, `engine.cs`,
`engine.time`, and `engine.step_count` in-place.

# Phase Sequence
See the module header for the complete 6-phase integration loop description.

# Returns
`engine` (mutated in-place), for method-chaining convenience:
```julia
step!(engine)           # advance once
step!(step!(engine))    # advance twice (method chaining)
```

# Thread Safety
`step!` is NOT re-entrant. Do not call `step!` concurrently on the same
`SimulationEngine` from multiple Julia tasks.

# Notes
- Forces from ALL phases are accumulated into `ps.forces` (which was zeroed
  in Phase 1). After Phase 6 (integration), `ps.forces` holds the TOTAL
  force that was used for the Euler step (elastic + steric + boundary +
  motor springs + thermal). This is available for diagnostics until the
  next `zero_forces_parallel!` call at the start of the next step.
- If `use_kinetics=true`, `engine.last_n_events[]` is updated with the
  number of KMC events fired this step.

# Units
Advances simulation time by `engine.dt` [s]. All forces [pN], positions [μm].
"""
function step!(eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    ps = eng.ps
    fs = eng.fs
    cs = eng.cs

    # ── Phase 1: Zero force buffers ────────────────────────────────────────
    # Clears ps.forces to zero via backend-appropriate memset / GPU kernel.
    zero_forces_parallel!(ps; cfg = eng.kernel_config)

    # ── Phase 2: Elastic forces (parallel, CPU or GPU) ─────────────────────
    # Hookean stretching (per segment) + discrete curvature bending (per triplet).
    compute_elastic_forces_parallel!(ps, fs, eng.fiber_type_params; cfg = eng.kernel_config)

    # ── Phase 3: Steric excluded-volume forces (always CPU via CellListMap) ─
    if eng.use_steric_forces
        update_steric_system!(eng.steric_cache, ps, fs)
        compute_steric_forces!(
            ps, fs,
            eng.steric_cache,
            eng.steric_params,
            eng.fiber_type_params,
        )
    end

    # ── Phase 4: Boundary confinement penalty forces ────────────────────────
    # Applies a penalty force directed inward at boundary crossings.
    # Defined in Geometry/Spaces.jl; dispatches on eng.space concrete type.
    apply_boundary_forces!(ps, eng.space, eng.boundary_stiffness)

    # ── Phase 5: Stochastic KMC kinetics ────────────────────────────────────
    # Runs Gillespie FRM using DETERMINISTIC forces accumulated in phases 2–4.
    # Bell model: k_off(F) = k_off_0 * exp(|F|/F_detach).
    # Result: cs.handles updated (BIND, UNBIND, STEP events executed).
    if eng.use_kinetics
        n_events, _ = advance_kinetics!(
            eng.kinetic_cache,
            cs, ps, fs,
            eng.motor_kinetic_params,
            eng.type_ids_complex,
            eng.dt,
        )
        eng.last_n_events[] = n_events
    else
        eng.last_n_events[] = 0
    end

    # ── Phase 6: Solver step — motor springs + thermal + Euler integration ──
    # Dispatches to serial (CPU) or KA-kernel (GPU) implementation.
    backend = KernelAbstractions.get_backend(ps.positions[1])
    if backend isa KernelAbstractions.CPU
        _cpu_solver_phase!(eng)
    else
        _gpu_solver_phase!(eng)
    end

    # ── Advance simulation clock ────────────────────────────────────────────
    eng.time[]       += eng.dt
    eng.step_count[] += 1

    return eng
end

# ============================================================================
# run! — Multi-Step Integration Loop with Callbacks
# ============================================================================

"""
    run!(engine::SimulationEngine, n_steps::Int;
         callbacks        :: Vector{<:Function} = Function[],
         callback_interval :: Int  = 100,
         check_health     :: Bool  = true,
         verbose          :: Bool  = false,
         verbose_interval :: Int   = 1000) -> SimulationEngine

Run the simulation for `n_steps` integration steps by repeatedly calling
[`step!`](@ref), with optional periodic callbacks, health monitoring, and
progress reporting.

# Arguments
- `engine`: The `SimulationEngine` to advance. Mutated in-place.
- `n_steps`: Total number of integration steps to execute.

# Keyword Arguments
- `callbacks`: A `Vector` of callback functions, each with signature
  `(engine::SimulationEngine) -> Nothing`. Called every `callback_interval`
  steps after the step completes. Use callbacks for:
  - Trajectory output (write positions to disk every N steps).
  - Live visualization updates.
  - Adaptive timestepping (modify `engine.dt`).
  - Statistics collection.
  Example: `callbacks = [eng -> write_xyz(io, eng.ps)]`.

- `callback_interval`: Number of steps between callback invocations (default `100`).
  The callback is invoked when `engine.step_count[] % callback_interval == 0`.

- `check_health`: If `true` (default), call [`_health_check`](@ref) every
  `callback_interval` steps. On detection of NaN or Inf in positions, print
  a warning and HALT the simulation early (return the current engine state).
  The detection is O(N_nodes × D) and uses `any(!isfinite, arr)`.

- `verbose`: If `true`, print a progress line every `verbose_interval` steps
  showing step count, simulation time, mean node speed, and bound handles.

- `verbose_interval`: Steps between verbose progress prints (default `1000`).

# Returns
`engine` (mutated in-place). The return value may be discarded or used for
method chaining: `run!(run!(engine, 1000), 1000)` runs 2000 total steps.

# Early Termination
If `check_health = true` and NaN/Inf is detected, `run!` returns immediately
after printing a warning. The engine's `step_count` and `time` reflect the
last successfully completed step.

# Examples
```julia
# Basic run with progress printing:
run!(engine, 50_000; verbose=true, verbose_interval=500)

# Run with trajectory output every 100 steps:
open("traj.xyz", "w") do io
    run!(engine, 10_000;
         callbacks         = [eng -> write_xyz(io, eng.ps, eng.time[])],
         callback_interval = 100)
end

# Adaptive timestep: halve dt if events fire too frequently
function adaptive_dt!(eng)
    eng.last_n_events[] > 10 && (eng.dt /= 2; @info "Halved dt to \$(eng.dt) s")
end
run!(engine, 5_000; callbacks=[adaptive_dt!], callback_interval=50)
```
"""
function run!(
        eng               :: SimulationEngine,
        n_steps           :: Int;
        callbacks         :: Vector{<:Function} = Function[],
        callback_interval :: Int  = 100,
        check_health      :: Bool = true,
        verbose           :: Bool = false,
        verbose_interval  :: Int  = 1000,
)
    @assert n_steps > 0 "n_steps must be positive (got $n_steps)."

    for s in 1:n_steps
        step!(eng)

        sc = eng.step_count[]

        # ── Callback invocation ────────────────────────────────────────────
        if !isempty(callbacks) && sc % callback_interval == 0
            for cb in callbacks
                cb(eng)
            end
        end

        # ── Health monitoring ──────────────────────────────────────────────
        if check_health && sc % callback_interval == 0
            if !_health_check(eng)
                @warn "J-Cytosim: NaN/Inf detected at step $sc (t=$(eng.time[]) s). Halting."
                return eng
            end
        end

        # ── Verbose progress reporting ─────────────────────────────────────
        if verbose && sc % verbose_interval == 0
            _print_progress(eng)
        end
    end

    return eng
end

# ============================================================================
# _health_check — NaN/Inf Position Detector
# ============================================================================

"""
    _health_check(eng::SimulationEngine) -> Bool

Return `true` if all ACTIVE fiber node positions are finite (no NaN or Inf).
Return `false` and print diagnostic information if any bad value is found.

Performed on CPU for both CPU and GPU backends. For GPU simulations, this
triggers a device→host transfer of `ps.positions`, which is a data transfer
of `D × ps.capacity × sizeof(T)` bytes. This overhead is acceptable at the
default check frequency (every 100 steps = 1% overhead for a typical step).

For performance-critical production runs, set `check_health=false` in `run!`
once correctness is validated.
"""
function _health_check(eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    ps = eng.ps
    for d in 1:D
        # `any(!isfinite, arr)` works for both CPU Vector and GPU CuArray
        # (GPU arrays have `any` defined via GPU reduction).
        if any(!isfinite, ps.positions[d])
            @warn "NaN/Inf in ps.positions[$d] at step $(eng.step_count[]) t=$(eng.time[]) s"
            return false
        end
        if any(!isfinite, ps.forces[d])
            @warn "NaN/Inf in ps.forces[$d] at step $(eng.step_count[]) t=$(eng.time[]) s"
            return false
        end
    end
    return true
end

# ============================================================================
# Diagnostic Utilities
# ============================================================================

"""
    collect_stats(eng::SimulationEngine) -> EngineStats

Compute and return an [`EngineStats`](@ref) snapshot of the current simulation
state: time, step, bound handles, mean node speed, max displacement, elastic
energy, and last KMC event count.

This function involves O(N_nodes) and O(N_complexes) scans and should not be
called inside tight integration loops. Use in callbacks with
`callback_interval` ≥ 100.

# Returns
An immutable `EngineStats{T}` snapshot.
"""
function collect_stats(eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    n_bound  = count_bound_handles(eng.cs)
    v̄        = mean_node_speed(eng.ps)
    max_disp = max_node_displacement(eng.ps, eng.dt)
    E_el     = elastic_energy(eng.ps, eng.fs, eng.fiber_type_params)

    return EngineStats{T}(
        eng.time[],
        eng.step_count[],
        n_bound,
        v̄,
        max_disp,
        E_el,
        eng.last_n_events[],
    )
end

"""
    total_potential_energy(eng::SimulationEngine) -> T

Compute the total potential energy [pN·μm] of the current configuration:
elastic energy (bending + stretching) plus steric energy (if enabled).

Intended for equilibration monitoring and validation. O(N_nodes + N_pairs)
— do not call inside tight loops.

# Returns
`U_elastic + U_steric` in pN·μm, as type `T`.
"""
function total_potential_energy(eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    E_elastic = elastic_energy(eng.ps, eng.fs, eng.fiber_type_params)

    E_steric = if eng.use_steric_forces
        steric_energy(eng.ps, eng.fs, eng.steric_cache, eng.steric_params, eng.fiber_type_params)
    else
        zero(T)
    end

    return E_elastic + E_steric
end

"""
    reset_time!(eng::SimulationEngine) -> SimulationEngine

Reset `engine.time` to zero and `engine.step_count` to zero, without
changing any physical state. Useful for re-running a pre-equilibrated
configuration from a clean time origin.
"""
function reset_time!(eng::SimulationEngine)
    eng.time[]       = zero(eng.dt)
    eng.step_count[] = 0
    return eng
end

"""
    set_timestep!(eng::SimulationEngine, new_dt) -> SimulationEngine

Update the integration timestep `engine.dt` to `new_dt` [s]. May be called
from within a callback to implement adaptive timestepping. No cache rebuild
is required; the new `dt` takes effect from the next `step!` call.

# Notes
- Changing `dt` changes the thermal noise amplitude (σ ∝ 1/√dt) and the
  Gillespie window size. Ensure `new_dt × k_off_max ≪ 1` for kinetic
  accuracy, and `new_dt × k_spring_max / γ_min ≪ 1` for mechanical stability.
"""
function set_timestep!(eng::SimulationEngine{D,T,N,AT}, new_dt::Real) where {D,T,N,AT}
    @assert new_dt > 0 "new_dt must be positive."
    eng.dt = T(new_dt)
    return eng
end

"""
    engine_summary(eng::SimulationEngine) -> String

Return a formatted multi-line summary string of the engine's current state,
suitable for logging or progress reporting.
"""
function engine_summary(eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    stats = collect_stats(eng)
    backend_str = string(typeof(KernelAbstractions.get_backend(eng.ps.positions[1])))
    io = IOBuffer()
    @printf(io, "═══════════════════════════════════════════════════════════\n")
    @printf(io, "  J-Cytosim Engine Summary\n")
    @printf(io, "  Backend : %s  |  D=%d  |  T=%s  |  N=%d\n", backend_str, D, T, N)
    @printf(io, "───────────────────────────────────────────────────────────\n")
    @printf(io, "  Time    : %.6e s (step %d)\n", stats.time, stats.step)
    @printf(io, "  dt      : %.3e s\n", eng.dt)
    @printf(io, "  Fibers  : %d active / %d capacity (stride=%d)\n",
            eng.fs.n_active, eng.fs.capacity, eng.fs.stride)
    @printf(io, "  Nodes   : %d active / %d capacity\n",
            eng.ps.n_active, eng.ps.capacity)
    @printf(io, "  Complexes: %d active / %d capacity (N=%d handles)\n",
            eng.cs.n_active, eng.cs.capacity, N)
    @printf(io, "───────────────────────────────────────────────────────────\n")
    @printf(io, "  Bound handles : %d\n", stats.n_bound_handles)
    @printf(io, "  Mean |v|      : %.4e μm/s\n", stats.mean_speed)
    @printf(io, "  Max Δx/step   : %.4e μm\n", stats.max_displacement)
    @printf(io, "  Elastic E     : %.4e pN·μm\n", stats.elastic_energy)
    @printf(io, "  KMC events Δt : %d\n", stats.n_kinetic_events)
    @printf(io, "───────────────────────────────────────────────────────────\n")
    @printf(io, "  Flags  : thermal=%s  steric=%s  kinetics=%s\n",
            eng.use_thermal_noise, eng.use_steric_forces, eng.use_kinetics)
    @printf(io, "═══════════════════════════════════════════════════════════\n")
    return String(take!(io))
end

# ============================================================================
# _print_progress — Internal Verbose Logger
# ============================================================================

"""
    _print_progress(eng::SimulationEngine)

Print a single-line progress update to stdout. Called by `run!` when
`verbose=true` every `verbose_interval` steps.
"""
function _print_progress(eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    v̄    = mean_node_speed(eng.ps)
    n_b  = count_bound_handles(eng.cs)
    @printf(
        "  [step %7d | t=%.4e s | |v̄|=%.3e μm/s | bound=%4d | events=%3d]\n",
        eng.step_count[], eng.time[], v̄, n_b, eng.last_n_events[]
    )
end

# ============================================================================
# equilibrate! — Deterministic Force Relaxation Convenience Function
# ============================================================================

"""
    equilibrate!(eng::SimulationEngine, n_steps::Int;
                 convergence_tol  :: Real = 1e-4,
                 check_interval   :: Int  = 200,
                 verbose          :: Bool = false) -> SimulationEngine

Run the engine in DETERMINISTIC mode (no thermal noise, no kinetics) for up
to `n_steps` steps to relax the initial configuration to a mechanical
equilibrium. Stops early when the mean node speed drops below
`convergence_tol` μm/s.

This is the standard pre-simulation equilibration protocol: set up initial
fiber positions (e.g. straight or randomly coiled), then call `equilibrate!`
before enabling thermal noise and kinetics for the production run.

# Arguments
- `n_steps`: Maximum number of relaxation steps.
- `convergence_tol`: Mean speed threshold [μm/s] for early stopping
  (default `1e-4` μm/s ≈ 0.1 nm/s).
- `check_interval`: Steps between convergence checks.
- `verbose`: Print convergence progress.

# Returns
`engine`, with `use_thermal_noise` and `use_kinetics` RESTORED to their
original values after equilibration completes.

# Notes
- This function TEMPORARILY sets `use_thermal_noise=false` and
  `use_kinetics=false`, runs, then restores the original flags.
- The `steric_forces` flag is preserved (steric equilibration is often
  physically important for the initial configuration).
- `engine.time` and `engine.step_count` are reset to zero after equilibration
  via [`reset_time!`](@ref), so the production run starts from a clean clock.
"""
function equilibrate!(
        eng              :: SimulationEngine,
        n_steps          :: Int;
        convergence_tol  :: Real = 1e-4,
        check_interval   :: Int  = 200,
        verbose          :: Bool = false,
)
    # Save and disable stochastic features.
    saved_thermal  = eng.use_thermal_noise
    saved_kinetics = eng.use_kinetics
    eng.use_thermal_noise = false
    eng.use_kinetics      = false

    converged = false
    s = 0
    while s < n_steps
        step!(eng)
        s += 1

        if s % check_interval == 0
            v̄ = mean_node_speed(eng.ps)
            if verbose
                @printf("  [equilibrate step %6d | |v̄|=%.4e μm/s]\n", eng.step_count[], v̄)
            end
            if v̄ < convergence_tol
                converged = true
                break
            end
        end
    end

    if verbose
        status = converged ? "converged" : "max steps reached"
        @printf("  Equilibration %s after %d steps (|v̄|=%.4e μm/s).\n",
                status, s, mean_node_speed(eng.ps))
    end

    # Restore stochastic feature flags.
    eng.use_thermal_noise = saved_thermal
    eng.use_kinetics      = saved_kinetics

    # Reset the simulation clock so production run starts from t=0.
    reset_time!(eng)

    return eng
end
