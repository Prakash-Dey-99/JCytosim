#=
================================================================================
 Mechanics/Solvers.jl  —  J-Cytosim Overdamped Langevin Integrator & Motor
                          Spring Force Assembly
================================================================================

 MODULE PURPOSE
 --------------
 This file implements the mechanical INTEGRATION stage of the J-Cytosim
 simulation loop (Blueprint §8, Steps 4–6). It is responsible for:

   1. MOTOR SPRING FORCES: Computing and accumulating the Hookean spring forces
      that bound motor/crosslinker handles exert on their attached fiber nodes
      (and the equal-and-opposite forces on the motor body).

   2. THERMAL NOISE INJECTION: Adding stochastic Brownian force fluctuations
      to every active fiber node, consistent with the Fluctuation-Dissipation
      theorem at temperature T (PhysicalConstants.kBT).

   3. OVERDAMPED EULER INTEGRATION: Advancing all fiber node positions and
      motor complex body positions by one timestep `dt` using the explicit
      Euler scheme for the overdamped Langevin equation.

   4. VELOCITY UPDATE: Writing the instantaneous velocity `v = F/γ` into
      `ps.velocities` for diagnostics and trajectory output.

 CALL ORDERING CONTRACT (Blueprint §8)
 ----------------------------------------
 The caller (Engine, Phase 6) is responsible for populating `ps.forces` with
 ALL non-solver force contributions BEFORE calling `overdamped_step!`:

   Phase 6 Engine sequence per timestep:
   ┌─────────────────────────────────────────────────────────────────────────┐
   │ 1. zero_forces!(ps)                      [Elasticity.jl utility]       │
   │ 2. compute_elastic_forces!(ps, fs, …)    [Elasticity.jl Phase 3A]      │
   │ 3. update_steric_system!(sc, ps, fs)                                   │
   │    compute_steric_forces!(ps, fs, sc, …) [Sterics.jl Phase 3B]        │
   │ 4. apply_boundary_forces!(ps, space, …)  [Spaces.jl Phase 2]          │
   │ 5. overdamped_step!(ps, cs, fs, …, dt)   [THIS FILE]                  │
   │       ↳ apply_motor_spring_forces!        (adds to ps.forces)          │
   │       ↳ add_thermal_forces!               (adds to ps.forces)          │
   │       ↳ integrate_positions!              (updates ps.positions, v)    │
   │       ↳ integrate_complex_positions!      (updates cs.positions)       │
   └─────────────────────────────────────────────────────────────────────────┘

 `overdamped_step!` is the ONLY function in this file that writes to
 `ps.positions`, `ps.velocities`, or `cs.positions`. It does NOT touch
 `ps.forces` directly — all force writes go through the two assembly helpers
 that it calls.

 PHYSICAL MODEL: OVERDAMPED LANGEVIN DYNAMICS
 ─────────────────────────────────────────────
 At the micrometer scale of cytoskeletal filaments, inertia is negligible
 (Reynolds number Re ≈ 10⁻⁴ to 10⁻⁵). The equation of motion for fiber
 node `i` reduces to the overdamped (first-order) Langevin equation:

     γᵢ · ẋᵢ = F_total(xᵢ, t) + ηᵢ(t)                      [pN]

 where:
     γᵢ    = translational drag coefficient of node i          [pN·s/μm]
     F_total = sum of ALL deterministic forces accumulated in
               ps.forces[d][i] at the start of this step       [pN]
     ηᵢ(t) = Gaussian white noise with zero mean and covariance:
               ⟨ηᵢ(t) ηᵢ(t')⟩ = 2 γᵢ kBT δ(t−t')          [pN²·s]

 Discretised by explicit Euler with timestep dt:

     xᵢ(t+dt) = xᵢ(t) + (F_total[i] / γᵢ) · dt
                        + √(2 γᵢ kBT / dt) · ξᵢ · dt / γᵢ   [μm]

                       = xᵢ(t) + (F_total[i] + √(2 γᵢ kBT / dt) · ξᵢ) · dt / γᵢ

 where ξᵢ ~ N(0, I_D) is a D-dimensional standard normal vector drawn fresh
 each timestep. The noise amplitude `σ = √(2 γ kBT / dt)` has units pN.

 DRAG COEFFICIENT MODEL
 ─────────────────────
 The drag coefficient per fiber node `γ_node` is an externally prescribed
 parameter stored in `FiberSolverParameters.drag_coefficient` [pN·s/μm].
 This design is intentional: users specify the physical drag directly,
 rather than deriving it from fiber geometry inside the solver kernel,
 which avoids per-step geometric computation in the hot loop.

 A convenience function [`sphere_drag`](@ref) is provided for users who
 wish to derive `γ_node` from effective sphere radius and viscosity. A
 slender-body drag helper [`slender_drag_per_segment`](@ref) is also
 provided for users who prefer to derive γ from fiber persistence length
 and viscosity using the standard slender-body theory formula.

 MOTOR SPRING MODEL (Hookean stalk spring)
 ──────────────────────────────────────────
 A bound handle (complex `i`, handle `k`) at fiber node `g` creates a
 Hookean (linear) spring between the motor body position `cs.positions[i]`
 and the fiber node position `ps.positions[g]`, with rest length ZERO
 (the motor head is assumed to bind DIRECTLY to the node) and stiffness
 `k_link` [pN/μm]:

     δ = pos_node - pos_anchor                [μm]  (body → node vector)
     F_on_node   = −k_link · δ               [pN]  (pulls node toward body)
     F_on_body   = +k_link · δ               [pN]  (pulls body toward node)

 The motor body moves under its own drag coefficient `γ_motor` with the
 net force from ALL bound handles:

     F_body_total = Σ_k [k_link · (pos_node[k] − pos_body)]     [pN]

 Motor bodies with NO bound handles (all handles == 0) are free-diffusing:
 they receive only thermal noise forces. Their spring force contribution is
 zero by construction (the sum over k is empty).

 SoA COMPLIANCE
 ──────────────
 All position and force reads/writes use the canonical SoA pattern:
   - Read:  `SVector{D,T}(ntuple(d -> arr[d][i], Val(D)))`
   - Write: `arr[d][i] += f[d]` or `arr[d][i] = x[d]`
 All inner loops are zero-allocation with `@inbounds` and `@inline` kernels.

 {D,T,AT} PARAMETRIZATION
 ─────────────────────────
 Fully parametric in dimension D ∈ {2,3}, precision T ∈ {Float32,Float64},
 and backend AT (Vector{T} or CuArray{T,1}). Phase 6 will lift the serial
 loops in `integrate_positions!` and `add_thermal_forces!` into
 KernelAbstractions.@kernel work-items, one per fiber node.

================================================================================
=#

using StaticArrays
using LinearAlgebra
using Random

# ============================================================================
# FiberSolverParameters{T} — Per-Species Drag Configuration
# ============================================================================

"""
    FiberSolverParameters{T<:AbstractFloat}

Immutable container holding the mechanical integration parameters for a single
species of fiber node: specifically the translational drag coefficient used in
the overdamped Euler step.

One `FiberSolverParameters{T}` instance is created per fiber species (actin,
microtubule, intermediate filament) at simulation initialization and stored
in a 1-based lookup array indexed by `fs.type_id[i]`.

# Type Parameters
- `T`: Numeric precision (`Float32` or `Float64`).

# Fields
- `drag_coefficient::T`: Translational drag coefficient `γ_node` of a single
  fiber node, in pN·s/μm. Governs the magnitude of the overdamped velocity
  `v = F / γ` and sets the mobility timescale `τ_mobility = γ / k_elastic`.

  For a spherical bead of radius `r` in a medium of viscosity `η`
  (Stokes drag): `γ = 6π η r`.

  For a fiber segment of rest length `h` and radius `r_fiber`, the slender-
  body drag per segment is approximately:
      `γ_⊥ = 4π η h / (ln(h/r_fiber) + 0.5)`   [pN·s/μm]
  (perpendicular drag dominates bending/lateral motion in cytoskeletal sims).

  A convenience constructor is provided in [`sphere_drag`](@ref) and
  [`slender_drag_per_segment`](@ref) for these common cases.

# Units
`drag_coefficient`: pN·s/μm.

# Examples
```julia
# Actin node drag in cytoplasm (η ≈ 0.01 pN·s/μm², r_eff ≈ 0.005 μm):
actin_drag  = FiberSolverParameters{Float64}(drag_coefficient = 6π * 0.01 * 0.005)

# Microtubule node drag (larger radius r ≈ 0.012 μm, longer segments h ≈ 0.1 μm):
mt_drag     = FiberSolverParameters{Float64}(drag_coefficient = 4π * 0.01 * 0.1 / (log(0.1/0.012) + 0.5))
```
"""
struct FiberSolverParameters{T<:AbstractFloat}
    drag_coefficient :: T   # γ_node  [pN·s/μm]
end

"""
    FiberSolverParameters{T}(; drag_coefficient) where {T}

Keyword constructor for [`FiberSolverParameters{T}`](@ref).
`drag_coefficient` must be strictly positive.
"""
function FiberSolverParameters{T}(; drag_coefficient::Real) where {T<:AbstractFloat}
    @assert drag_coefficient > 0 "drag_coefficient must be positive (got $drag_coefficient)."
    return FiberSolverParameters{T}(T(drag_coefficient))
end

function Base.show(io::IO, p::FiberSolverParameters{T}) where {T}
    print(io, "FiberSolverParameters{$T}(γ=$(p.drag_coefficient) pN·s/μm)")
end

# ============================================================================
# MotorSolverParameters{T} — Per-Species Motor Spring & Body Drag
# ============================================================================

"""
    MotorSolverParameters{T<:AbstractFloat}

Immutable container holding the mechanical parameters for a single species of
motor/crosslinker complex: the Hookean stalk spring stiffness and the motor
body drag coefficient.

# Type Parameters
- `T`: Numeric precision (`Float32` or `Float64`).

# Fields
- `link_stiffness::T`: Hookean spring constant `k_link` of the motor stalk
  [pN/μm]. Governs the magnitude of the restoring force between the motor
  body position (`cs.positions`) and each bound fiber node (`ps.positions[g]`)
  at rest-length zero. Typical kinesin stalk stiffness: 0.2–0.5 pN/μm.
  Passive crosslinker stiffness: 0.1–1 pN/μm.
- `drag_coefficient::T`: Translational drag coefficient `γ_motor` of the motor
  body (complex anchor point), in pN·s/μm. Governs the motor body's mobility
  under the spring forces from its bound handles. For an unbound motor freely
  diffusing in the cytoplasm, this sets the body's diffusion timescale.
  Typical: computed via `sphere_drag(r_motor_body, η)` for the motor's
  globular domain size.

# Units
`link_stiffness`: pN/μm. `drag_coefficient`: pN·s/μm.

# Examples
```julia
# Kinesin-like motor in Float64 (r_body ≈ 0.01 μm, η ≈ 0.01 pN·s/μm²):
kinesin_mech = MotorSolverParameters{Float64}(
    link_stiffness   = 0.3,                           # pN/μm
    drag_coefficient = 6π * 0.01 * 0.01,             # pN·s/μm ≈ 1.88e-3
)
```
"""
struct MotorSolverParameters{T<:AbstractFloat}
    link_stiffness   :: T   # k_link   [pN/μm]
    drag_coefficient :: T   # γ_motor  [pN·s/μm]
end

"""
    MotorSolverParameters{T}(; link_stiffness, drag_coefficient) where {T}

Keyword constructor for [`MotorSolverParameters{T}`](@ref).
Both fields must be strictly positive.
"""
function MotorSolverParameters{T}(;
        link_stiffness   :: Real,
        drag_coefficient :: Real,
) where {T<:AbstractFloat}
    @assert link_stiffness   > 0 "link_stiffness must be positive (got $link_stiffness)."
    @assert drag_coefficient > 0 "drag_coefficient must be positive (got $drag_coefficient)."
    return MotorSolverParameters{T}(T(link_stiffness), T(drag_coefficient))
end

function Base.show(io::IO, p::MotorSolverParameters{T}) where {T}
    print(io, "MotorSolverParameters{$T}(k_link=$(p.link_stiffness) pN/μm, γ=$(p.drag_coefficient) pN·s/μm)")
end

# ============================================================================
# SolverCache{D,T} — Pre-allocated Integration Working Buffers
# ============================================================================

"""
    SolverCache{D,T<:AbstractFloat}

Mutable container holding pre-allocated working buffers for the overdamped
Langevin integrator. Constructed once at simulation initialization via
[`build_solver_cache`](@ref) and reused across all integration steps.

# Type Parameters
- `D`: Spatial dimensionality (`2` or `3`).
- `T`: Numeric precision (`Float32` or `Float64`).

# Fields
- `rng::Random.AbstractRNG`: Random number generator for Brownian thermal
  force injection in [`add_thermal_forces!`](@ref). Default: `Xoshiro`
  (fast, high-quality, reproducible). A seeded `Xoshiro(seed)` gives fully
  reproducible simulations.
- `complex_forces::Vector{SVector{D,T}}`: Pre-allocated buffer of size
  `cs.capacity` holding the NET spring force on each motor complex body from
  all its bound handles, in pN. Computed during `apply_motor_spring_forces!`
  and consumed by `integrate_complex_positions!`. Stored here to avoid per-
  step heap allocation. Zeroed at the start of each `overdamped_step!` call.

# Notes
- `complex_forces[i]` is ONLY valid for `i ≤ cs.capacity` and is zero for
  inactive complexes. Active complexes with NO bound handles will have
  `complex_forces[i] = zero(SVector{D,T})` (no spring force, free diffusion).
- The `rng` is not shared: one `SolverCache` per CPU thread is required if
  `add_thermal_forces!` is parallelized (Phase 6 will assign per-block RNGs
  within the KernelAbstractions kernel).
"""
mutable struct SolverCache{D, T<:AbstractFloat}
    rng            :: Random.AbstractRNG
    complex_forces :: Vector{SVector{D,T}}   # [pN] per motor body; pre-alloc'd
end

function Base.show(io::IO, sc::SolverCache{D,T}) where {D,T}
    print(io, "SolverCache{$D,$T}(capacity=$(length(sc.complex_forces)), rng=$(typeof(sc.rng)))")
end

# ============================================================================
# build_solver_cache — SolverCache Constructor
# ============================================================================

"""
    build_solver_cache(D::Int, T::Type{<:AbstractFloat}, complex_capacity::Int;
                       seed::Integer = 0xcafe1234) -> SolverCache{D,T}

Construct a [`SolverCache{D,T}`](@ref) pre-allocated for up to
`complex_capacity` motor complex bodies, with a seeded Xoshiro RNG.

Call this once at simulation initialization. The `complex_forces` buffer
is reused (zeroed in-place) every integration step.

# Arguments
- `D`: Spatial dimension (`2` or `3`).
- `T`: Floating-point precision (`Float32` or `Float64`).
- `complex_capacity`: The `ComplexSystem.capacity` of the motor complex pool.
  Determines the length of `complex_forces`. If `ComplexSystem` is later
  resized via `resize_buffers!`, call [`resize_solver_cache!`](@ref) to
  grow `complex_forces` accordingly.
- `seed`: RNG seed for reproducible Brownian dynamics. Default `0xcafe1234`.

# Returns
A `SolverCache{D,T}` ready for use in `overdamped_step!`.

# Examples
```julia
sc = build_solver_cache(3, Float64, cs.capacity; seed=12345)
```
"""
function build_solver_cache(
        D                :: Int,
        ::Type{T},
        complex_capacity :: Int;
        seed             :: Integer = 0xcafe1234,
) where {T<:AbstractFloat}
    @assert D in (2, 3)           "D must be 2 or 3."
    @assert complex_capacity > 0  "complex_capacity must be positive."
    rng            = Random.Xoshiro(UInt64(seed))
    complex_forces = zeros(SVector{D,T}, complex_capacity)
    return SolverCache{D,T}(rng, complex_forces)
end

"""
    resize_solver_cache!(sc::SolverCache{D,T}, new_capacity::Int) where {D,T}

Grow the `complex_forces` buffer of `sc` to `new_capacity` entries,
preserving existing data and zero-initializing new slots. No-op if
`new_capacity <= length(sc.complex_forces)`.

Call after `resize_buffers!(cs, new_capacity)` to keep the `SolverCache`
aligned with the `ComplexSystem` size.
"""
function resize_solver_cache!(sc::SolverCache{D,T}, new_capacity::Int) where {D,T}
    old = length(sc.complex_forces)
    new_capacity <= old && return sc
    new_buf = zeros(SVector{D,T}, new_capacity)
    copyto!(new_buf, 1, sc.complex_forces, 1, old)
    sc.complex_forces = new_buf
    return sc
end

# ============================================================================
# Drag-Coefficient Convenience Constructors
# ============================================================================

"""
    sphere_drag(radius::Real, viscosity::Real) -> T

Compute the Stokes translational drag coefficient for a solid sphere of radius
`radius` (μm) in a fluid of dynamic viscosity `viscosity` (pN·s/μm²):

    γ = 6π × η × r      [pN·s/μm]

Use this to construct `FiberSolverParameters.drag_coefficient` or
`MotorSolverParameters.drag_coefficient` for globular motor domains or
coarse-grained beads.

# Arguments
- `radius`: Effective sphere radius in μm (e.g. `0.005` for a 5 nm globular
  domain, `0.010` for a 10 nm motor head).
- `viscosity`: Dynamic viscosity in pN·s/μm² (e.g. `0.001` for water-like
  cytoplasm; typical effective cytoplasmic viscosity `0.01–0.1` pN·s/μm²).

# Returns
Drag coefficient `γ` in pN·s/μm as a `Float64`.

# Examples
```julia
γ_head = sphere_drag(0.005, 0.01)   # ≈ 9.42e-4 pN·s/μm
```
"""
sphere_drag(radius::Real, viscosity::Real) = 6π * viscosity * radius

"""
    slender_drag_per_segment(segment_length::Real, fiber_radius::Real,
                              viscosity::Real) -> Float64

Compute the slender-body perpendicular drag coefficient per segment for a
slender cylindrical filament of length `segment_length` (μm) and radius
`fiber_radius` (μm), in fluid viscosity `viscosity` (pN·s/μm²):

    γ_⊥ = 4π η h / (ln(h / r) + 0.5)      [pN·s/μm]

This is the leading-order slender-body theory result (Lighthill 1976) for
the drag coefficient perpendicular to the fiber axis per segment of length h.
Lateral (transverse) motion of fiber segments is dominated by `γ_⊥`.

# Arguments
- `segment_length`: Rest length per segment `h` in μm. Typically `0.02–0.5` μm.
- `fiber_radius`: Outer radius of the filament cross-section in μm. Actin:
  `0.004` μm; microtubule: `0.012` μm.
- `viscosity`: Dynamic viscosity in pN·s/μm².

# Returns
Drag coefficient per segment in pN·s/μm as `Float64`.

# Examples
```julia
# Microtubule segment (h=0.1 μm, r=0.012 μm) in η=0.01 pN·s/μm² cytoplasm:
γ_mt = slender_drag_per_segment(0.1, 0.012, 0.01)   # ≈ 0.019 pN·s/μm
```
"""
function slender_drag_per_segment(segment_length::Real, fiber_radius::Real, viscosity::Real)
    h = segment_length
    r = fiber_radius
    η = viscosity
    return 4π * η * h / (log(h / r) + 0.5)
end

# ============================================================================
# Internal Helpers — @inline hot-path utilities
# ============================================================================

"""
    _read_position(arr::NTuple{D,AT}, i::Int) where {D,T,AT<:AbstractVector{T}}
        -> SVector{D,T}

Read the D-component position/force vector at index `i` from an SoA
`NTuple{D,AT}` as a zero-allocation stack `SVector{D,T}`. Used for both
`ps.positions`, `ps.forces`, and `cs.positions`.
"""
@inline function _read_position(arr::NTuple{D,AT}, i::Int) where {D, T, AT<:AbstractVector{T}}
    return SVector{D,T}(ntuple(@inline(d -> @inbounds(arr[d][i])), Val(D)))
end

"""
    _write_position!(arr::NTuple{D,AT}, i::Int, v::SVector{D,T}) where {D,T,AT}

Write the D-component vector `v` to index `i` of SoA `NTuple{D,AT}`.
Used to overwrite (=) position and velocity fields in the integration step.
"""
@inline function _write_position!(arr::NTuple{D,AT}, i::Int, v::SVector{D,T}) where {D, T, AT<:AbstractVector{T}}
    @inbounds for d in 1:D
        arr[d][i] = v[d]
    end
    return nothing
end

"""
    _accum_soa!(arr::NTuple{D,AT}, i::Int, v::SVector{D,T}) where {D,T,AT}

Accumulate (+=) the D-component vector `v` at index `i` of SoA `NTuple{D,AT}`.
Used for force accumulation into `ps.forces` and `cs.positions`-adjacent buffers.
"""
@inline function _accum_soa!(arr::NTuple{D,AT}, i::Int, v::SVector{D,T}) where {D, T, AT<:AbstractVector{T}}
    @inbounds for d in 1:D
        arr[d][i] += v[d]
    end
    return nothing
end

"""
    _drag_for_node(g::Int, fs::FiberSystem{D,T,AT},
                   fiber_params::AbstractVector{<:FiberSolverParameters{T}}) where {D,T,AT}
        -> T

Look up the drag coefficient [pN·s/μm] for the fiber node at global pool
index `g`, via the CSR stride arithmetic:
  1. Compute fiber slot: `fi = (g-1) ÷ stride + 1`
  2. Read species: `tid = fs.type_id[fi]`
  3. Return `fiber_params[tid].drag_coefficient`

# Performance
Two integer divisions + two array reads. Fully inline, zero allocation.
Result is a scalar `T` used directly in the integration step as a divisor.
"""
@inline function _drag_for_node(
        g            :: Int,
        fs           :: FiberSystem{D,T,AT},
        fiber_params :: AbstractVector{<:FiberSolverParameters{T}},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    fi  = (g - 1) ÷ fs.stride + 1           # 1-based fiber slot index
    tid = Int(@inbounds fs.type_id[fi])      # species type_id (1-based)
    return @inbounds fiber_params[tid].drag_coefficient   # [pN·s/μm]
end

# ============================================================================
# apply_motor_spring_forces! — Motor Stalk Hookean Spring Force Assembly
# ============================================================================

"""
    apply_motor_spring_forces!(ps::PointSystem{D,T,AT},
                               cs::ComplexSystem{D,T,N,AT},
                               fs::FiberSystem{D,T,AT},
                               sc::SolverCache{D,T},
                               motor_params::AbstractVector{<:MotorSolverParameters{T}},
                               type_ids::AbstractVector{<:Integer}) where {D,T,N,AT}

Compute and accumulate the Hookean stalk spring forces that motor complex bound
handles exert on their attached fiber nodes, into `ps.forces`. Simultaneously,
compute and store the equal-and-opposite forces on the motor bodies into
`sc.complex_forces`, which `integrate_complex_positions!` consumes later.

This function is called by `overdamped_step!` AFTER all other force-assembly
passes (`compute_elastic_forces!`, `compute_steric_forces!`,
`apply_boundary_forces!`) have already written into `ps.forces`.

# Motor Spring Physics
For each active complex `i`, handle `k` with `cs.handles[i][k] ≠ 0`:

    r_body = cs.positions[i]                      [μm] — motor anchor
    r_node = ps.positions[cs.handles[i][k]]       [μm] — bound fiber node
    δ      = r_node − r_body                      [μm] — body→node displacement

    F_on_node = −k_link · δ                       [pN] — pulls node toward body
    F_on_body = +k_link · δ                       [pN] — pulls body toward node

`F_on_node` is ACCUMULATED into `ps.forces[·][g]`. `F_on_body` is
ACCUMULATED into `sc.complex_forces[i]`.

# Arguments
- `ps`: `PointSystem{D,T,AT}`. `ps.forces` is ACCUMULATED (+=), not zeroed.
- `cs`: `ComplexSystem{D,T,N,AT}`. Positions read; handles read.
- `fs`: `FiberSystem{D,T,AT}`. Not used directly here; kept in signature for
  signature consistency with other force assembly functions.
- `sc`: `SolverCache{D,T}`. `sc.complex_forces` is zeroed at entry and then
  populated with motor body forces.
- `motor_params`: Per-species `MotorSolverParameters{T}` array, indexed by
  `type_ids[i]`.
- `type_ids`: 1-based species ID array for complex slots. Length ≥ `cs.capacity`.

# Returns
`nothing`. Mutates `ps.forces` and `sc.complex_forces` in-place.

# Units
`ps.forces` additions: pN. `sc.complex_forces` entries: pN.

# Performance
- Zero heap allocations.
- Outer loop: C complexes. Inner loop: N handles per complex.
- For most handles in biologically realistic configurations (sparse binding):
  inner branch is mostly `continue` (unbound handles), so the effective
  cost is O(N_bound_handles) per call.
"""
function apply_motor_spring_forces!(
        ps           :: PointSystem{D,T,AT},
        cs           :: ComplexSystem{D,T,N,AT},
        fs           :: FiberSystem{D,T,AT},
        sc           :: SolverCache{D,T},
        motor_params :: AbstractVector{<:MotorSolverParameters{T}},
        type_ids     :: AbstractVector{<:Integer},
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}

    # Zero the motor body force buffer for this step.
    # Only active slots will be written, but we zero ALL capacity to avoid
    # stale data from previous steps affecting inactive complexes.
    fill!(sc.complex_forces, zero(SVector{D,T}))

    ps_forces = ps.forces   # NTuple{D,AT} — accumulated, not zeroed here

    @inbounds for i in 1:cs.capacity
        cs.active[i] || continue

        # Per-species motor spring stiffness.
        tid    = Int(type_ids[i])
        k_link = motor_params[tid].link_stiffness   # [pN/μm]

        # Motor body (anchor) position.
        r_body = _read_position(cs.positions, i)    # SVector{D,T} [μm]

        # Accumulate spring forces from all N handle slots.
        body_force_accum = zero(SVector{D,T})       # [pN]

        handle_record = cs.handles[i]   # NTuple{N,Int32}

        for k in 1:N
            g = Int(handle_record[k])
            g == 0 && continue   # unbound handle — no spring force

            # Fiber node position.
            r_node = _read_position(ps.positions, g)   # SVector{D,T} [μm]

            # Displacement from motor body to bound fiber node.
            δ = r_node - r_body                        # [μm]

            # Spring force on the bound fiber node: F = −k_link · δ
            # (pulls node toward the motor body — restorative).
            F_on_node = (-k_link) * δ                  # [pN]

            # Spring force on the motor body: F = +k_link · δ (Newton's 3rd law).
            # Accumulated across all bound handles before writing to sc.complex_forces.
            body_force_accum += (k_link) * δ           # [pN]

            # Accumulate spring force on the fiber node into the SoA force buffer.
            for d in 1:D
                ps_forces[d][g] += F_on_node[d]
            end
        end   # handle loop

        # Store the net motor body spring force into the SolverCache buffer.
        # This will be used by integrate_complex_positions! to advance cs.positions.
        sc.complex_forces[i] = body_force_accum   # [pN]

    end   # complex loop

    return nothing
end

# ============================================================================
# add_thermal_forces! — Brownian Noise Injection
# ============================================================================

"""
    add_thermal_forces!(ps::PointSystem{D,T,AT},
                        fs::FiberSystem{D,T,AT},
                        fiber_params::AbstractVector{<:FiberSolverParameters{T}},
                        pc::PhysicalConstants{T},
                        dt::T,
                        rng::Random.AbstractRNG) where {D,T,AT}

Inject stochastic Brownian force fluctuations into `ps.forces` for all
active fiber nodes, consistent with the Fluctuation-Dissipation theorem at
temperature `pc.temperature` (characterized by `pc.kBT`).

# Fluctuation-Dissipation Theorem
For a node with drag coefficient `γ`, the magnitude of the thermal force
noise that must be added to satisfy the FDT at temperature T (kBT) with
timestep dt is:

    σ = √(2 γ kBT / dt)       [pN]

Each spatial component receives an INDEPENDENT Gaussian random force:

    F_thermal[d] ~ Normal(0, σ²) = σ · ξ_d,    ξ_d ~ N(0,1)

This is the correct Euler-Maruyama discretization of the Langevin equation:
the Brownian force variance scales as `1/dt` to maintain the correct power
spectral density of `2γkBT` independent of the timestep choice.

# Arguments
- `ps`: `PointSystem{D,T,AT}`. `ps.forces` is ACCUMULATED (+=): thermal
  forces are added on top of the deterministic mechanical forces already
  present from prior assembly passes.
- `fs`: `FiberSystem{D,T,AT}`. Used to identify active fiber slots and their
  live node ranges via `point_offset` + `n_points`.
- `fiber_params`: Per-species `FiberSolverParameters{T}` lookup array (1-based,
  indexed by `fs.type_id[i]`). Provides `drag_coefficient` for σ computation.
- `pc`: `PhysicalConstants{T}` providing `kBT` [pN·μm].
- `dt`: Integration timestep in seconds [s].
- `rng`: `Random.AbstractRNG` (from `SolverCache.rng`). Advances its state
  by `n_active × D` random draws per call.

# Returns
`nothing`. Mutates `ps.forces` in-place.

# Units
`pc.kBT`: pN·μm. `dt`: s. `fiber_params[·].drag_coefficient`: pN·s/μm.
Noise amplitude `σ = √(2γkBT/dt)`: pN. Added to `ps.forces` in pN.

# Performance
- Precomputes `2 kBT / dt` once (a per-step scalar), then computes `√(γ × C)`
  per fiber species (one `sqrt` per fiber rather than per node, since all
  nodes of a given fiber species share the same `γ`).
- However, since fibers of different species are interleaved in the loop,
  the per-species `sqrt` is precomputed per fiber slot `i` outside the
  inner node loop — O(N_fibers) sqrt calls + O(N_nodes × D) randn calls.
- Zero heap allocations: `randn(rng, T)` is a scalar draw from the RNG state.

# Notes on RNG Thread Safety
This function draws from `rng` sequentially in fiber-then-node-then-component
order. In Phase 6, this inner loop will be replaced by a
`KernelAbstractions.@kernel` that uses per-work-item sub-streams of a
parallel RNG (e.g. `CUDA.CURAND.curand_normal` on GPU), eliminating the
sequential RNG bottleneck.
"""
function add_thermal_forces!(
        ps           :: PointSystem{D,T,AT},
        fs           :: FiberSystem{D,T,AT},
        fiber_params :: AbstractVector{<:FiberSolverParameters{T}},
        pc           :: PhysicalConstants{T},
        dt           :: T,
        rng          :: Random.AbstractRNG,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    # Per-step thermal energy prefactor: 2kBT/dt  [pN²·s/μm² × s / s = pN²·s/μm²]
    # σ² = 2γkBT/dt → σ = √(γ × two_kBT_over_dt)
    # Precompute to avoid repeating the division inside the loop.
    two_kBT_over_dt = 2 * pc.kBT / dt   # [pN²·s/μm² × 1/(pN·s/μm) = pN/μm]... wait
    # Units check: [pN·μm / s] × [1/1] = [pN·μm·s⁻¹]
    # σ = √(γ [pN·s/μm] × 2kBT/dt [pN·μm/s]) = √[pN²] = pN ✓
    # So two_kBT_over_dt has units [pN·μm·s⁻¹] and γ has units [pN·s/μm]:
    # γ × two_kBT_over_dt = [pN·s/μm × pN·μm/s] = [pN²] ✓

    ps_forces = ps.forces   # NTuple{D,AT} — accumulated, not zeroed here

    @inbounds for i in 1:fs.capacity
        fs.active[i] || continue

        nₚ  = Int(fs.n_points[i])
        nₚ == 0 && continue

        # Per-species drag coefficient for this fiber's nodes.
        tid = Int(fs.type_id[i])
        γ   = fiber_params[tid].drag_coefficient   # [pN·s/μm]

        # Noise standard deviation for this species:
        # σ = √(γ × 2kBT/dt)   [pN]
        σ = sqrt(γ * two_kBT_over_dt)             # [pN]

        base = point_offset(fs, i)

        # Inner loop: add D independent Gaussian forces to each live node.
        for j in 0:(nₚ - 1)
            g = base + j   # global pool index (1-based)

            ps.active[g] || continue   # defensive skip for orphaned slots

            # D independent standard normal draws scaled by σ.
            for d in 1:D
                # randn(rng, T) draws one N(0,1) sample of type T from rng.
                ps_forces[d][g] += σ * randn(rng, T)   # [pN]
            end
        end

    end   # fiber loop

    return nothing
end

# ============================================================================
# integrate_positions! — Euler Step for Fiber Node Positions
# ============================================================================

"""
    integrate_positions!(ps::PointSystem{D,T,AT},
                         fs::FiberSystem{D,T,AT},
                         fiber_params::AbstractVector{<:FiberSolverParameters{T}},
                         dt::T) where {D,T,AT}

Advance all active fiber node positions by one explicit Euler step of the
overdamped Langevin equation, and simultaneously update `ps.velocities`:

    v[i]      = F_total[i] / γᵢ                       [μm/s]
    x[i](t+dt) = x[i](t) + v[i] · dt                  [μm]

where `F_total[i]` is the complete accumulated force in `ps.forces[·][i]`
(elastic + steric + boundary + motor spring + thermal noise, all added by
prior calls this step) and `γᵢ` is the per-node drag coefficient
[pN·s/μm].

# Arguments
- `ps`: `PointSystem{D,T,AT}`. `ps.positions` and `ps.velocities` are
  OVERWRITTEN (not accumulated). `ps.forces` is READ-ONLY here.
- `fs`: `FiberSystem{D,T,AT}`. Provides fiber activity, live node counts,
  and `type_id` for drag coefficient lookup.
- `fiber_params`: Per-species `FiberSolverParameters{T}`, indexed by
  `fs.type_id[i]`. Provides `drag_coefficient` for each fiber species.
- `dt`: Integration timestep in seconds [s]. Must be > 0.

# Returns
`nothing`. Mutates `ps.positions` and `ps.velocities` in-place.

# Units
`ps.forces`: pN. `fiber_params[·].drag_coefficient`: pN·s/μm. `dt`: s.
`ps.velocities` (updated): μm/s. `ps.positions` (updated): μm.

# Stability Condition
The explicit Euler timestep for the overdamped Langevin equation is stable
when:

    dt < γ / k_max                                  [s]

where `k_max` is the stiffest spring constant in the system (e.g.
`stretch_stiffness` for tightly bonded segments). For typical J-Cytosim
parameters:
    k_s = 1e5 pN/μm, γ = 1e-3 pN·s/μm → dt_max ≈ 1e-8 s

For stiffer springs, implicit or semi-implicit schemes (Phase 5 future work)
will be required. The current explicit Euler integrator is intended as the
reference implementation; see `IMPLICIT_SOLVER_ROADMAP` below for context.

# Notes
- Only ACTIVE points on ACTIVE fibers are integrated. Inactive pool slots
  are skipped (their position/velocity arrays retain stale values but
  are never read by any force kernel, since force kernels also mask by
  `fs.active` and `ps.active`).
- The velocity `v = F/γ` is the INSTANTANEOUS overdamped velocity, not a
  true mechanical velocity (inertia is absent). It is stored in
  `ps.velocities` primarily for visualization and trajectory output.
"""
function integrate_positions!(
        ps           :: PointSystem{D,T,AT},
        fs           :: FiberSystem{D,T,AT},
        fiber_params :: AbstractVector{<:FiberSolverParameters{T}},
        dt           :: T,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    ps_pos = ps.positions    # NTuple{D,AT} — positions, overwritten
    ps_vel = ps.velocities   # NTuple{D,AT} — velocities, overwritten
    ps_frc = ps.forces       # NTuple{D,AT} — total forces, read-only here

    @inbounds for i in 1:fs.capacity
        fs.active[i] || continue

        nₚ  = Int(fs.n_points[i])
        nₚ == 0 && continue

        tid = Int(fs.type_id[i])
        γ   = fiber_params[tid].drag_coefficient   # [pN·s/μm]

        # Precompute the mobility dt/γ once per fiber (same for all nodes on this fiber).
        # mobility × force = displacement [μm]
        mobility = dt / γ   # [μm/pN] (i.e. [s / (pN·s/μm)] = [μm/pN])

        base = point_offset(fs, i)

        for j in 0:(nₚ - 1)
            g = base + j

            ps.active[g] || continue

            # Read total force on this node: SVector{D,T} [pN]
            F = SVector{D,T}(ntuple(@inline(d -> ps_frc[d][g]), Val(D)))

            # Overdamped velocity: v = F / γ  [μm/s]
            v = (one(T) / γ) * F       # SVector{D,T} [μm/s]

            # Position update: x(t+dt) = x(t) + v·dt = x(t) + (F/γ)·dt
            Δx = mobility * F           # SVector{D,T} [μm]

            # Read current position.
            x = SVector{D,T}(ntuple(@inline(d -> ps_pos[d][g]), Val(D)))   # [μm]

            # Write back updated position and velocity (D scalar writes each).
            for d in 1:D
                ps_pos[d][g] = x[d] + Δx[d]   # [μm]
                ps_vel[d][g] = v[d]             # [μm/s]
            end
        end   # node loop

    end   # fiber loop

    return nothing
end

# ============================================================================
# integrate_complex_positions! — Euler Step for Motor Body Positions
# ============================================================================

"""
    integrate_complex_positions!(cs::ComplexSystem{D,T,N,AT},
                                 sc::SolverCache{D,T},
                                 motor_params::AbstractVector{<:MotorSolverParameters{T}},
                                 type_ids::AbstractVector{<:Integer},
                                 pc::PhysicalConstants{T},
                                 dt::T,
                                 use_thermal_noise::Bool = true) where {D,T,N,AT}

Advance all active motor complex body positions by one overdamped Euler step,
using the net spring forces accumulated in `sc.complex_forces` by the
preceding call to `apply_motor_spring_forces!`, plus optional Brownian noise
on the complex body.

For complex `i` with net spring force `F_body` (from `sc.complex_forces[i]`)
and body drag `γ_motor`:

    F_thermal = √(2 γ_motor kBT / dt) · ξ    (if use_thermal_noise)
    F_total   = F_body + F_thermal             [pN]
    Δr_body   = F_total · dt / γ_motor        [μm]
    cs.positions[i] += Δr_body                [μm]

Complexes with NO bound handles (sc.complex_forces[i] == 0) are free-
diffusing: they move only under Brownian noise (if enabled).

# Arguments
- `cs`: `ComplexSystem{D,T,N,AT}`. `cs.positions` is OVERWRITTEN in-place.
- `sc`: `SolverCache{D,T}`. Reads `sc.complex_forces[i]` (set by
  `apply_motor_spring_forces!`) and draws from `sc.rng` for thermal noise.
- `motor_params`: Per-species `MotorSolverParameters{T}` lookup. Provides
  `drag_coefficient` (`γ_motor`) for each complex species.
- `type_ids`: 1-based species ID array for complex slots.
- `pc`: `PhysicalConstants{T}` providing `kBT` for thermal noise amplitude.
- `dt`: Integration timestep in seconds [s].
- `use_thermal_noise`: If `true` (default), Brownian noise is added to the
  complex body motion. Set `false` for deterministic validation/testing.

# Returns
`nothing`. Mutates `cs.positions` in-place.

# Units
`sc.complex_forces`: pN. `motor_params[·].drag_coefficient`: pN·s/μm.
`dt`: s. `cs.positions` (updated): μm.
"""
function integrate_complex_positions!(
        cs                :: ComplexSystem{D,T,N,AT},
        sc                :: SolverCache{D,T},
        motor_params      :: AbstractVector{<:MotorSolverParameters{T}},
        type_ids          :: AbstractVector{<:Integer},
        pc                :: PhysicalConstants{T},
        dt                :: T,
        use_thermal_noise :: Bool = true,
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}

    # Precompute shared thermal prefactor.
    two_kBT_over_dt = 2 * pc.kBT / dt   # [pN²·s/μm² ... same unit analysis as above]
    rng             = sc.rng

    cs_pos = cs.positions   # NTuple{D,AT} — overwritten in-place

    @inbounds for i in 1:cs.capacity
        cs.active[i] || continue

        tid    = Int(type_ids[i])
        γ_mot  = motor_params[tid].drag_coefficient   # [pN·s/μm]

        # Net spring force on this complex body from all bound handles [pN].
        F_spring = sc.complex_forces[i]   # SVector{D,T}

        # Thermal noise force [pN] (optional).
        F_total = if use_thermal_noise
            σ_mot = sqrt(γ_mot * two_kBT_over_dt)   # [pN]
            noise = SVector{D,T}(ntuple(@inline(_ -> σ_mot * randn(rng, T)), Val(D)))
            F_spring + noise
        else
            F_spring
        end

        # Overdamped Euler displacement: Δr = F_total / γ_motor × dt [μm]
        mobility = dt / γ_mot   # [μm/pN]

        Δr = mobility * F_total   # SVector{D,T} [μm]

        # Read current complex body position.
        r = SVector{D,T}(ntuple(@inline(d -> cs_pos[d][i]), Val(D)))   # [μm]

        # Write back updated body position.
        for d in 1:D
            cs_pos[d][i] = r[d] + Δr[d]   # [μm]
        end

    end   # complex loop

    return nothing
end

# ============================================================================
# overdamped_step! — Top-Level Integration Driver
# ============================================================================

"""
    overdamped_step!(ps::PointSystem{D,T,AT},
                     cs::ComplexSystem{D,T,N,AT},
                     fs::FiberSystem{D,T,AT},
                     sc::SolverCache{D,T},
                     fiber_params::AbstractVector{<:FiberSolverParameters{T}},
                     motor_params::AbstractVector{<:MotorSolverParameters{T}},
                     pc::PhysicalConstants{T},
                     type_ids_complex::AbstractVector{<:Integer},
                     dt::T;
                     use_thermal_noise::Bool = true) where {D,T,N,AT}

Top-level overdamped Langevin integration driver for one timestep `dt`.
Sequences all solver sub-passes in the correct order:

    Step A: apply_motor_spring_forces!(ps, cs, fs, sc, motor_params, type_ids_complex)
            → adds motor spring forces to ps.forces
            → stores motor body net forces in sc.complex_forces

    Step B: add_thermal_forces!(ps, fs, fiber_params, pc, dt, sc.rng)
            → adds Brownian noise to ps.forces (if use_thermal_noise)

    Step C: integrate_positions!(ps, fs, fiber_params, dt)
            → x += (F_total/γ)·dt for all active fiber nodes
            → writes ps.velocities = F_total/γ

    Step D: integrate_complex_positions!(cs, sc, motor_params, type_ids_complex, pc, dt, use_thermal_noise)
            → r_body += (F_body/γ_motor)·dt for all active motor complexes

# PRECONDITION
`ps.forces` must already contain the accumulated elastic + steric + boundary
forces from the current timestep BEFORE `overdamped_step!` is called. The
Engine (Phase 6) is responsible for calling:
    `zero_forces!(ps)` → `compute_elastic_forces!` → `compute_steric_forces!` →
    `apply_boundary_forces!` → **`overdamped_step!`**
in this exact order each integration step.

# Arguments
- `ps`: `PointSystem{D,T,AT}`. `ps.forces` partially populated (by the Engine).
  This function ADDS to `ps.forces` (motor springs, thermal), then READS it
  for integration. `ps.positions` and `ps.velocities` are OVERWRITTEN.
- `cs`: `ComplexSystem{D,T,N,AT}`. Handles read; body positions overwritten.
- `fs`: `FiberSystem{D,T,AT}`. Fiber metadata read (activity, counts, types).
- `sc`: `SolverCache{D,T}`. Provides RNG and complex-body force buffer.
- `fiber_params`: Per-species `FiberSolverParameters{T}`, indexed by
  `fs.type_id[i]`.
- `motor_params`: Per-species `MotorSolverParameters{T}`, indexed by
  `type_ids_complex[i]`.
- `pc`: `PhysicalConstants{T}`. Provides `kBT` for thermal noise.
- `type_ids_complex`: 1-based species ID array for `ComplexSystem` slots.
  Length ≥ `cs.capacity`.
- `dt`: Integration timestep in seconds [s]. Must be > 0.
- `use_thermal_noise`: If `true` (default), Brownian fluctuations are injected
  in both fiber node (Step B) and motor body (Step D) integration. Set `false`
  for deterministic force-balance tests.

# Returns
`nothing`. Mutates `ps.positions`, `ps.velocities`, `ps.forces` (Steps A–B),
and `cs.positions`.

# Units
All inputs in J-Cytosim unit system: positions [μm], forces [pN], time [s],
energies [pN·μm]. See `PhysicalConstants{T}` docstring.

# Timestep Selection
The explicit Euler scheme requires `dt ≪ γ / k_stiffest` for stability.
As a practical guide:

    k_bend  ≈ κ/h² ≈ 70 pN/μm² × ... → dt < ~10⁻⁶ s (microtubule bending)
    k_stiff ≈ 1e5 pN/μm              → dt < ~10⁻⁸ s (inextensible fiber)

In practice, `dt = 1e-5 s` is standard for bead-spring actin networks;
`dt = 1e-6 s` for stiffer microtubule systems.

# Examples
```julia
D, T, AT = 3, Float64, Vector{Float64}
ps  = PointSystem{D,T,AT}(n_fibers * stride)
cs  = ComplexSystem{D,T,2,AT}(n_motors)
fs  = FiberSystem{D,T,AT}(n_fibers, stride)
sc  = build_solver_cache(D, T, n_motors; seed=42)
pc  = PhysicalConstants{T}()

fiber_params  = [FiberSolverParameters{T}(drag_coefficient=1e-3)]
motor_params  = [MotorSolverParameters{T}(link_stiffness=0.3, drag_coefficient=2e-3)]
type_ids_cs   = fill(1, n_motors)
dt            = 1e-5   # s

# ... (populate ps, cs, fs; assemble forces) ...

overdamped_step!(ps, cs, fs, sc, fiber_params, motor_params, pc, type_ids_cs, T(dt))
```

# IMPLICIT SOLVER ROADMAP
The current explicit Euler integrator becomes unstable for very stiff springs
(`k_s → ∞` in the inextensibility limit). Future work (planned for a Phase 5B
release) will add a semi-implicit Crank-Nicolson scheme for the elastic forces:

    (γI + dt × K) · x(t+dt) = γ · x(t) + dt · F_non_elastic(t)

where K is the elastic stiffness matrix assembled from the bending and
stretching Jacobians. This requires a linear solve per step (PCG with
diagonal preconditioning), which Phase 5B will implement using a sparse
system built from `Elasticity.jl`'s force Jacobians. The `SolverCache` is
designed to accommodate the additional per-step solver workspace.
"""
function overdamped_step!(
        ps                :: PointSystem{D,T,AT},
        cs                :: ComplexSystem{D,T,N,AT},
        fs                :: FiberSystem{D,T,AT},
        sc                :: SolverCache{D,T},
        fiber_params      :: AbstractVector{<:FiberSolverParameters{T}},
        motor_params      :: AbstractVector{<:MotorSolverParameters{T}},
        pc                :: PhysicalConstants{T},
        type_ids_complex  :: AbstractVector{<:Integer},
        dt                :: T;
        use_thermal_noise :: Bool = true,
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}

    # ── Step A: Motor spring forces ──────────────────────────────────────────
    # Accumulates motor stalk forces into ps.forces AND populates sc.complex_forces.
    apply_motor_spring_forces!(ps, cs, fs, sc, motor_params, type_ids_complex)

    # ── Step B: Thermal Brownian forces ──────────────────────────────────────
    # Adds √(2γkBT/dt) · N(0,1) noise to ps.forces for each active node.
    # Skipped entirely if use_thermal_noise = false (deterministic mode).
    if use_thermal_noise
        add_thermal_forces!(ps, fs, fiber_params, pc, dt, sc.rng)
    end

    # ── Step C: Fiber node position integration ───────────────────────────────
    # x_i(t+dt) = x_i(t) + (F_total[i] / γ_i) · dt
    # v_i       = F_total[i] / γ_i
    # ps.forces is READ-ONLY in this step; only ps.positions and ps.velocities change.
    integrate_positions!(ps, fs, fiber_params, dt)

    # ── Step D: Motor body position integration ───────────────────────────────
    # r_body(t+dt) = r_body(t) + (F_spring + F_thermal) / γ_motor · dt
    integrate_complex_positions!(cs, sc, motor_params, type_ids_complex, pc, dt, use_thermal_noise)

    return nothing
end

# ============================================================================
# Diagnostic Utilities
# ============================================================================

"""
    mean_node_speed(ps::PointSystem{D,T,AT}) where {D,T,AT} -> T

Compute the mean speed `⟨‖v‖⟩` across all active nodes from `ps.velocities`,
in μm/s. Useful for monitoring convergence (speed should approach zero at
mechanical equilibrium in a deterministic simulation) and for adaptive
timestep control (large speeds may indicate numerical instability).

# Returns
Mean speed in μm/s. Returns `zero(T)` if no nodes are active.

# Units: μm/s.
"""
function mean_node_speed(ps::PointSystem{D,T,AT}) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    total_speed = zero(T)
    n = 0
    @inbounds for g in 1:ps.capacity
        ps.active[g] || continue
        v = SVector{D,T}(ntuple(d -> ps.velocities[d][g], Val(D)))
        total_speed += norm(v)
        n += 1
    end
    return n > 0 ? total_speed / T(n) : zero(T)
end

"""
    max_node_displacement(ps::PointSystem{D,T,AT}, dt::T) where {D,T,AT} -> T

Compute the maximum node displacement `max_i ‖v_i‖ × dt` that would occur in
one timestep `dt`, in μm. Used for stability monitoring: if `max_displacement`
is a significant fraction of the segment rest length `h`, the timestep should
be reduced.

# Returns
Maximum displacement in μm across all active nodes.
"""
function max_node_displacement(
        ps :: PointSystem{D,T,AT},
        dt :: T,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    max_disp = zero(T)
    @inbounds for g in 1:ps.capacity
        ps.active[g] || continue
        v    = SVector{D,T}(ntuple(d -> ps.velocities[d][g], Val(D)))
        disp = norm(v) * dt
        max_disp = max(max_disp, disp)
    end
    return max_disp
end

"""
    kinetic_energy(ps::PointSystem{D,T,AT},
                   fs::FiberSystem{D,T,AT},
                   fiber_params::AbstractVector{<:FiberSolverParameters{T}}) where {D,T,AT}
        -> T

Compute a proxy kinetic-like energy:

    E_kin = (1/2) Σᵢ γᵢ ‖vᵢ‖²      [pN·μm/s]

This is NOT the true kinetic energy (which is `(1/2) m v²`, absent in the
overdamped limit), but the viscous dissipation rate per unit time:

    Ẇ_dissipation = Σᵢ γᵢ ‖vᵢ‖²    [pN·μm/s]

which equals the total mechanical power at steady state and provides a
useful measure of how far the system is from equilibrium. Returns 0 at
mechanical equilibrium (all vᵢ = 0 in deterministic mode).

# Units: pN·μm/s (power).
"""
function kinetic_energy(
        ps           :: PointSystem{D,T,AT},
        fs           :: FiberSystem{D,T,AT},
        fiber_params :: AbstractVector{<:FiberSolverParameters{T}},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    total = zero(T)
    @inbounds for i in 1:fs.capacity
        fs.active[i] || continue
        tid = Int(fs.type_id[i])
        γ   = fiber_params[tid].drag_coefficient
        base = point_offset(fs, i)
        nₚ  = Int(fs.n_points[i])
        for j in 0:(nₚ - 1)
            g = base + j
            ps.active[g] || continue
            v    = SVector{D,T}(ntuple(d -> ps.velocities[d][g], Val(D)))
            total += γ * dot(v, v)
        end
    end
    return total / 2
end
