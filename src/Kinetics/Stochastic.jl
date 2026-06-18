#=
================================================================================
 Kinetics/Stochastic.jl  —  J-Cytosim Kinetic Monte Carlo (KMC) Engine
================================================================================

 MODULE PURPOSE
 --------------
 This file implements the stochastic kinetic event engine for all protein
 complex interactions: motor binding, force-dependent unbinding, and directed
 stepping. It governs the DISCRETE, PROBABILISTIC transitions between chemical
 states (unbound ↔ bound, position j → position j±1) that occur in the
 cytoskeletal simulation alongside the CONTINUOUS mechanical evolution handled
 by Mechanics/ and Solvers/.

 This module consumes:
   - `ComplexSystem{D,T,N,AT}` (Types.jl §6.3): motor/crosslinker positions
     and handle binding states.
   - `PointSystem{D,T,AT}` (Types.jl §2.1): fiber node positions and forces.
   - `FiberSystem{D,T,AT}` (Types.jl §2.1): fiber CSR metadata and type_ids.
   - `PhysicalConstants{T}` (Types.jl §2.0): kBT for thermal energy scaling.

 It produces:
   - Mutations to `ComplexSystem.handles`: binding targets are set on BIND,
     cleared on UNBIND, and advanced by one node on STEP.
   - Time advancement: `advance_kinetics!` returns the total simulated time
     consumed by kinetic events within the mechanical timestep dt.

 The module has ZERO knowledge of:
   - Matrix assembly, solver strategies, or integration schemes (Phase 5).
   - Steric geometry beyond using fiber node positions for proximity search.
   - Motor identity beyond what is encoded in `MotorKineticParameters{T}`.


 BIOPHYSICAL MODELS
 -------------------
 Three elementary stochastic processes are modelled:

 1. BINDING (BIND_EVENT)
    ────────────────────
    A free (unbound, handle == 0) motor handle stochastically acquires a
    binding to a nearby fiber node. The binding search is governed by a
    capture radius `r_bind` (μm). Within this radius, each accessible fiber
    node `g` constitutes a separate binding target.

    The per-site binding rate is simply `k_on` [s⁻¹], the first-order rate
    constant (encoding both diffusional and chemical activation steps). This is
    a concentration-independent rate because in coarse-grained Cytosim-style
    simulations, a motor is always "close" to the fiber it is anchored near
    — the spatial search over nodes within r_bind replaces the explicit
    concentration × diffusion calculation.

        Rate(BIND to node g) = k_on    [s⁻¹]   if ‖pos_complex − pos_g‖ ≤ r_bind

 2. UNBINDING (UNBIND_EVENT) — Bell Model
    ──────────────────────────────────────
    A bound handle (handle ≠ 0) stochastically releases from the fiber under
    thermal fluctuations, with a rate that increases exponentially with the
    load force according to the BELL MODEL (Bell 1978, Science):

        k_off(F) = k_off_0 * exp(|F| / F_detach)       [s⁻¹]

    where:
        k_off_0  = zero-force detachment rate            [s⁻¹]
        F        = ‖ps.forces[bound_node]‖               [pN] — scalar load magnitude
        F_detach = characteristic detachment force       [pN]

    At F = 0: k_off = k_off_0 (baseline thermal unbinding).
    At F = F_detach: k_off = e * k_off_0 ≈ 2.7 * k_off_0.
    At F >> F_detach: k_off grows rapidly (slip-bond behavior, catch-bonds
    are NOT implemented here but can be added by replacing the Bell formula
    with the Dembo catch-bond model in `_bell_off_rate`).

    The force `|F|` is the MAGNITUDE of the total mechanical force accumulated
    on the bound point during the preceding Force Assembly pass. It approximates
    the tension in the motor stalk (the load the fiber exerts on the motor).

 3. STEPPING (STEP_EVENT) — Load-Dependent Rate
    ─────────────────────────────────────────────
    A bound handle advances by ±1 node along the fiber (in the direction
    given by `MotorKineticParameters.directionality`) with a rate that
    decreases linearly with the opposing load force:

        k_step(F_load) = k_step_0 * max(0, 1 − F_load / F_stall)   [s⁻¹]

    where:
        k_step_0 = zero-load stepping rate               [s⁻¹]
        F_load   = opposing load force component         [pN]
        F_stall  = stall force (k_step → 0)              [pN]

    The "load force" is the component of `ps.forces[bound_node]` along the
    direction OPPOSING the step: if the motor steps toward the plus end
    (directionality = +1), the load is the force component along the minus
    direction of the fiber tangent. For simplicity in the reference
    implementation, we use |F| as the load (maximum opposition approximation),
    giving a conservative estimate of the stepping rate under load.

    Stepping is suppressed at the fiber end: a plus-end-directed motor at the
    last node (local_idx == n_points[fiber]) has no valid step target and
    the STEP event is omitted from the rate table.


 GILLESPIE FIRST-REACTION METHOD (FRM)
 ───────────────────────────────────────
 The stochastic kinetics are simulated using the exact Gillespie First-
 Reaction Method (Gillespie 1977, J. Phys. Chem.), which handles an
 arbitrary number of concurrent exponential processes exactly:

   1. Enumerate ALL possible events across ALL active complexes and handles,
      computing their individual rates → events[1:n_events], R_total = Σ rates.

   2. Draw the waiting time to the NEXT event:
          τ = −log(u₁) / R_total,   u₁ ~ Uniform(0, 1)

   3. Select WHICH event fires: find event m such that
          cumsum[m−1] < u₂ * R_total ≤ cumsum[m],   u₂ ~ Uniform(0, 1)

   4. Execute event m; advance simulation time by τ.

   5. If remaining time budget > 0, repeat from step 1 (rates may have
      changed after the event mutated the system).

 This is EXACT for Markovian processes with exponentially distributed waiting
 times. The approximation `P ≈ rate * dt` (common in Cytosim's original
 implementation) is first-order in dt and overestimates rates for large dt;
 the FRM avoids this bias entirely.

 HYBRID MECHANICAL-KINETIC COUPLING
 ────────────────────────────────────
 The Integration Loop (Blueprint §8) alternates between:
   - Mechanical phase: compute forces → solve for new positions (Δt fixed).
   - Kinetic phase: advance_kinetics!(…; dt=Δt) — consumes up to Δt of
     kinetic time within the FIXED mechanical timestep.

 Forces used for the Bell model and step-rate calculation are SNAPSHOTS from
 the end of the preceding mechanical phase (`ps.forces` after zero_forces! +
 all force accumulations). They are stale by τ (the kinetic waiting time), but
 since τ is typically ≪ the mechanical relaxation timescale for stiff fibers,
 this is an excellent approximation. The motor force contribution to `ps.forces`
 is handled by the motor spring model in Mechanics/Solvers.jl (Phase 5).

 IDENTITY-BLIND BINDING SEARCH
 ──────────────────────────────
 Per locked design decision B3, this module operates on GEOMETRIC PRIMITIVES:
 motors and crosslinker anchors are represented as positions in space with a
 binding radius — not as typed biophysical objects. The `MotorKineticParameters`
 struct carries all species-specific kinetic constants; the data structures
 (`ComplexSystem`) carry the binding state and position. The coupling between
 the two is entirely mediated by integer index arithmetic on handle arrays.

 THREAD SAFETY
 ─────────────
 The reference implementation in this file is single-threaded: a single
 `KineticCache` owns one RNG and processes all complexes serially in
 `compute_rates!`. Phase 6 (`Core/Kernels.jl`) will parallelize:
   - `compute_rates!` → one KA work-item per complex, writing to thread-local
     event sub-buffers.
   - `execute_event!` → serialized (events are sorted by complex index,
     and only one event per complex can fire per KMC step to avoid conflicts).

================================================================================
=#

using StaticArrays
using LinearAlgebra
using Random

# ============================================================================
# Event Type Constants — isbits-compatible Int8 tags
# ============================================================================

#=
 Event type identifiers for KineticEvent. Using Int8 constants rather than an
 `@enum` keeps `KineticEvent{T}` as a pure `isbits` struct (no pointer tags
 from enum boxing), which is essential for GPU compatibility in Phase 6.
=#

"""
    BIND_EVENT :: Int8 = 1

Event type tag for a motor handle BINDING to a fiber node.
Set `cs.handles[complex_idx][handle_idx] = target_node` on execution.
"""
const BIND_EVENT = Int8(1)

"""
    UNBIND_EVENT :: Int8 = 2

Event type tag for a motor handle UNBINDING from its current fiber node.
Set `cs.handles[complex_idx][handle_idx] = 0` on execution.
"""
const UNBIND_EVENT = Int8(2)

"""
    STEP_EVENT :: Int8 = 3

Event type tag for a motor handle STEPPING to the adjacent fiber node
in the direction specified by `MotorKineticParameters.directionality`.
"""
const STEP_EVENT = Int8(3)

# ============================================================================
# MotorKineticParameters{T} — Per-Species Stochastic Rate Constants
# ============================================================================

"""
    MotorKineticParameters{T<:AbstractFloat}

Immutable container holding all stochastic kinetic rate constants and
geometric parameters for a single species of protein complex (motor, passive
crosslinker, or end-binding protein). One instance per species, constructed
at simulation initialization and looked up by `cs.type_id` during rate
enumeration.

# Type Parameters
- `T`: Numeric precision (`Float32` or `Float64`), matching the associated
  `ComplexSystem{D,T,N,AT}` and `PointSystem{D,T,AT}`.

# Fields
- `k_on::T`: Per-site first-order binding rate constant, in s⁻¹. Applied
  independently to each accessible fiber node within `binding_radius`. A
  node is "accessible" if its position is within `binding_radius` μm of the
  complex anchor position. The total binding rate from an unbound handle is
  `k_on * N_accessible_nodes`.
- `k_off_0::T`: Zero-force unbinding rate constant, in s⁻¹ (Bell model
  baseline). At zero mechanical load, a bound handle detaches at this rate.
  Typical values: passive crosslinkers ≈ 0.1–10 s⁻¹; motor heads ≈ 1–100 s⁻¹
  (fast turnover enables processivity via two-head coordination).
- `k_step_0::T`: Zero-load stepping rate, in s⁻¹. The maximum velocity is
  `k_step_0 * step_size` (μm/s). Set to `0.0` for non-processive crosslinkers.
  Typical kinesin: ≈ 100 s⁻¹ (800 nm/s ÷ 8 nm per step).
- `F_detach::T`: Characteristic Bell-model detachment force, in pN. The
  unbinding rate doubles at `F ≈ 0.69 * F_detach`. Typical values: kinesin
  ≈ 2–3 pN; NCD ≈ 5 pN; passive crosslinker ≈ 1–10 pN.
- `F_stall::T`: Stall force, in pN. The stepping rate reaches zero at this
  load. For a plus-end-directed motor, this is the force required to halt
  forward motion. Typical kinesin stall: ≈ 5–7 pN. Set to `Inf` for
  force-independent binding (crosslinkers). Zero `F_stall` would make all
  steps immediately suppressed — disallowed by the constructor.
- `step_size::T`: Physical distance advanced per step, in μm. This is the
  arc-length displacement along the fiber per STEP event. For motors using
  node-to-node stepping (as implemented here), this is approximately the
  segment rest length `h`. For sub-segment stepping, it is `h / n_substeps`.
  Typical kinesin: 0.008 μm (8 nm).
- `binding_radius::T`: Spatial search radius for binding events, in μm. An
  unbound handle can bind to any fiber node within this distance of the
  complex anchor position `cs.positions[·][i]`. Typical: 0.02–0.10 μm.
- `directionality::Int8`: Step direction along the fiber's node ordering.
  `+1` = plus-end directed (node index increases: toward tail of array),
  `-1` = minus-end directed (node index decreases: toward head of array).
  By J-Cytosim convention, fiber node 1 is the minus end and node `n_points`
  is the plus end.

# Units
`k_on`, `k_off_0`, `k_step_0`: s⁻¹. `F_detach`, `F_stall`: pN.
`step_size`, `binding_radius`: μm. `directionality`: dimensionless ±1.

# Examples
```julia
# Processive plus-end-directed motor (kinesin-like), Float64:
kinesin = MotorKineticParameters{Float64}(
    k_on           = 5.0,       # s⁻¹
    k_off_0        = 1.0,       # s⁻¹
    k_step_0       = 100.0,     # s⁻¹  (~800 nm/s at 8 nm steps)
    F_detach       = 3.0,       # pN
    F_stall        = 6.0,       # pN
    step_size      = 0.008,     # μm (8 nm)
    binding_radius = 0.05,      # μm
    directionality = Int8(1),   # plus-end directed
)

# Passive crosslinker (no stepping), Float32:
crosslinker = MotorKineticParameters{Float32}(
    k_on           = 10.0f0,
    k_off_0        = 1.0f0,
    k_step_0       = 0.0f0,    # no stepping
    F_detach       = 2.0f0,
    F_stall        = Inf32,    # stall force irrelevant (k_step_0 = 0)
    step_size      = 0.01f0,
    binding_radius = 0.05f0,
    directionality = Int8(0),  # non-directional
)
```
"""
struct MotorKineticParameters{T<:AbstractFloat}
    k_on           :: T      # [s⁻¹] — per-site binding rate
    k_off_0        :: T      # [s⁻¹] — zero-force unbinding rate (Bell baseline)
    k_step_0       :: T      # [s⁻¹] — zero-load stepping rate
    F_detach       :: T      # [pN]  — Bell detachment force scale
    F_stall        :: T      # [pN]  — stall force (stepping rate → 0)
    step_size      :: T      # [μm]  — arc-length per step
    binding_radius :: T      # [μm]  — spatial capture radius for binding
    directionality :: Int8   # ±1    — plus (+1) or minus (−1) end directed
end

"""
    MotorKineticParameters{T}(; k_on, k_off_0, k_step_0, F_detach, F_stall,
                                 step_size, binding_radius, directionality=1) where {T}

Keyword constructor for [`MotorKineticParameters{T}`](@ref) with input
validation. All `Real` arguments are converted to type `T`.

# Keyword Arguments
See [`MotorKineticParameters{T}`](@ref) field documentation for units and
physical meaning. All arguments are required except `directionality` (default
`Int8(1)` = plus-end directed).

# Throws
- `AssertionError` if any rate or length is negative, if `F_detach ≤ 0`,
  or if `directionality ∉ {-1, 0, 1}`.
"""
function MotorKineticParameters{T}(;
        k_on           :: Real,
        k_off_0        :: Real,
        k_step_0       :: Real,
        F_detach       :: Real,
        F_stall        :: Real,
        step_size      :: Real,
        binding_radius :: Real,
        directionality :: Integer = 1,
) where {T<:AbstractFloat}
    @assert k_on           >= 0  "k_on must be non-negative (got $k_on)."
    @assert k_off_0        >= 0  "k_off_0 must be non-negative (got $k_off_0)."
    @assert k_step_0       >= 0  "k_step_0 must be non-negative (got $k_step_0)."
    @assert F_detach        > 0  "F_detach must be positive (got $F_detach)."
    @assert F_stall         > 0  "F_stall must be positive (got $F_stall)."
    @assert step_size       > 0  "step_size must be positive (got $step_size)."
    @assert binding_radius  > 0  "binding_radius must be positive (got $binding_radius)."
    @assert directionality in (-1, 0, 1) "directionality must be -1, 0, or 1 (got $directionality)."
    return MotorKineticParameters{T}(
        T(k_on), T(k_off_0), T(k_step_0),
        T(F_detach), T(F_stall),
        T(step_size), T(binding_radius),
        Int8(directionality),
    )
end

function Base.show(io::IO, p::MotorKineticParameters{T}) where {T}
    dir_str = p.directionality == Int8(1) ? "(+end)" :
              p.directionality == Int8(-1) ? "(−end)" : "(non-dir)"
    print(io,
        "MotorKineticParameters{$T}(",
        "k_on=$(p.k_on) s⁻¹, k_off_0=$(p.k_off_0) s⁻¹, ",
        "k_step_0=$(p.k_step_0) s⁻¹, F_d=$(p.F_detach) pN, ",
        "F_s=$(p.F_stall) pN $dir_str)"
    )
end

# ============================================================================
# KineticEvent{T} — Immutable Single-Event Record
# ============================================================================

"""
    KineticEvent{T<:AbstractFloat}

Immutable, `isbits` record describing a single pending stochastic kinetic
event: which complex, which handle, what type of transition, where it leads,
and at what rate.

`KineticEvent` records are produced by [`compute_rates!`](@ref) and stored in
the `KineticCache.events` buffer. The Gillespie selection step picks one;
[`execute_event!`](@ref) enacts it.

# Type Parameters
- `T`: Numeric precision for the `rate` field.

# Fields
- `complex_idx::Int32`: 1-based index of the motor complex in `ComplexSystem`
  that this event affects.
- `handle_idx::Int8`: 1-based index of the specific handle within the
  complex's `NTuple{N,Int32}` handle record that changes state.
- `event_type::Int8`: One of [`BIND_EVENT`](@ref), [`UNBIND_EVENT`](@ref),
  [`STEP_EVENT`](@ref).
- `target_node::Int32`: For `BIND_EVENT` and `STEP_EVENT`: the 1-based
  `PointSystem` index of the destination node. For `UNBIND_EVENT`: `0`
  (the unbound sentinel; the value is unused during execution but set for
  uniformity).
- `rate::T`: The first-order rate constant for this event, in s⁻¹. Used to
  build the cumulative rate table for Gillespie selection.

# isbits Guarantee
All fields are either `Int32`, `Int8`, or `T<:AbstractFloat`, making
`KineticEvent{T}` fully `isbits`. This is necessary for GPU-resident event
buffers in Phase 6.

# Examples
```julia
# An unbinding event for handle 1 of complex 3, at 2.7 s⁻¹:
ev = KineticEvent{Float64}(Int32(3), Int8(1), UNBIND_EVENT, Int32(0), 2.718)
```
"""
struct KineticEvent{T<:AbstractFloat}
    complex_idx :: Int32
    handle_idx  :: Int8
    event_type  :: Int8
    target_node :: Int32
    rate        :: T
end

function Base.show(io::IO, ev::KineticEvent{T}) where {T}
    type_str = ev.event_type == BIND_EVENT   ? "BIND"   :
               ev.event_type == UNBIND_EVENT ? "UNBIND" : "STEP"
    print(io,
        "KineticEvent{$T}(cx=$(ev.complex_idx), h=$(ev.handle_idx), ",
        "$type_str→$(ev.target_node), rate=$(ev.rate) s⁻¹)"
    )
end

# ============================================================================
# KineticCache{T} — KMC Working Buffers
# ============================================================================

"""
    KineticCache{T<:AbstractFloat}

Mutable container holding all pre-allocated working buffers for the Gillespie
First-Reaction Method KMC engine. Constructed once at simulation initialization
via [`build_kinetic_cache`](@ref) and reused (with in-place updates) every
integration step.

# Type Parameters
- `T`: Numeric precision (`Float32` or `Float64`).

# Fields
- `events::Vector{KineticEvent{T}}`: Pre-allocated event list. Populated by
  [`compute_rates!`](@ref) on each KMC call. The first `n_events` entries are
  valid; entries beyond `n_events` are stale from previous steps and must not
  be read. The buffer grows automatically if the number of events exceeds the
  initial capacity (via amortized `push!`), incurring a one-time allocation
  cost only when new capacity is needed.
- `cumulative_rates::Vector{T}`: Pre-allocated cumulative rate sum array,
  sized to match `events`. Entry `k` holds `Σᵢ₌₁ᵏ events[i].rate` [s⁻¹].
  Built by [`_build_cumulative_rates!`](@ref) and used by
  [`draw_next_event`](@ref) to select the firing event via binary search.
- `n_events::Int`: Number of valid entries in `events` and `cumulative_rates`
  after the most recent `compute_rates!` call.
- `rng::Random.AbstractRNG`: The random number generator used for all
  Gillespie draws within this cache. Default: `Random.Xoshiro` for high-
  quality, reproducible, thread-local random streams. Seeded at construction.
  For reproducible simulations, pass a seeded `Xoshiro(seed)`.

# Notes
- A single `KineticCache` is NOT thread-safe if shared across threads.
  In Phase 6, each KernelAbstractions thread will own its own sub-cache.
- `events` and `cumulative_rates` are grown together: if one is resized, the
  other is resized to match in the same operation.
"""
mutable struct KineticCache{T<:AbstractFloat}
    events           :: Vector{KineticEvent{T}}
    cumulative_rates :: Vector{T}
    n_events         :: Int
    rng              :: Random.AbstractRNG
end

function Base.show(io::IO, kc::KineticCache{T}) where {T}
    print(io,
        "KineticCache{$T}(",
        "n_events=$(kc.n_events)/$(length(kc.events)), ",
        "rng=$(typeof(kc.rng)))"
    )
end

# ============================================================================
# build_kinetic_cache — Constructor
# ============================================================================

"""
    build_kinetic_cache(T::Type{<:AbstractFloat};
                        initial_capacity::Int = 1024,
                        seed::Integer = 0xdeadbeef) -> KineticCache{T}

Construct a [`KineticCache{T}`](@ref) with pre-allocated event and rate
buffers of size `initial_capacity`, and a seeded Xoshiro RNG.

Call this once at simulation initialization. The cache is reused across all
subsequent `advance_kinetics!` calls. The event buffer grows automatically
(amortized O(1) per push) if the number of concurrent events in a step
exceeds `initial_capacity`.

# Arguments
- `T`: The floating-point precision type (`Float32` or `Float64`).
- `initial_capacity`: Initial size of the `events` and `cumulative_rates`
  buffers. Choose ≈ 3 × (expected max simultaneous events) to minimize
  mid-simulation growth. Default: `1024` events (adequate for systems with
  up to ~300 motor complexes, each with ~1 unbound handle and ~2 nearby nodes).
- `seed`: RNG seed for reproducibility. Default `0xdeadbeef`.

# Returns
A `KineticCache{T}` with `n_events = 0` and an initialized Xoshiro RNG.

# Examples
```julia
kc = build_kinetic_cache(Float64; initial_capacity=2048, seed=42)
```
"""
function build_kinetic_cache(
        ::Type{T};
        initial_capacity :: Int     = 1024,
        seed             :: Integer = 0xdeadbeef,
) where {T<:AbstractFloat}
    events           = Vector{KineticEvent{T}}(undef, initial_capacity)
    cumulative_rates = Vector{T}(undef, initial_capacity)
    rng              = Random.Xoshiro(UInt64(seed))
    return KineticCache{T}(events, cumulative_rates, 0, rng)
end

# ============================================================================
# Rate Computation Primitives — @inline hot-path kernels
# ============================================================================

"""
    _bell_off_rate(k_off_0::T, F_mag::T, F_detach::T) where {T} -> T

Compute the Bell-model force-dependent unbinding rate for a motor handle
under scalar load `F_mag`:

    k_off(F) = k_off_0 * exp(F_mag / F_detach)           [s⁻¹]

# Arguments
- `k_off_0`: Zero-force detachment rate in s⁻¹.
- `F_mag`: Magnitude of the force on the bound node, `‖ps.forces[g]‖`, in pN.
  Must be ≥ 0.
- `F_detach`: Characteristic force scale in pN. Must be > 0 (ensured by
  `MotorKineticParameters` constructor).

# Returns
The load-enhanced unbinding rate in s⁻¹. Always ≥ `k_off_0`.

# Performance
Three FLOPs: one division, one `exp`, one multiply. Fully inline.

# Units
`k_off_0`: s⁻¹. `F_mag`, `F_detach`: pN. Return: s⁻¹.
"""
@inline function _bell_off_rate(k_off_0::T, F_mag::T, F_detach::T) where {T<:AbstractFloat}
    # exp(F/F_detach): exponential amplification of detachment rate under load.
    return k_off_0 * exp(F_mag / F_detach)
end

"""
    _load_step_rate(k_step_0::T, F_mag::T, F_stall::T) where {T} -> T

Compute the load-dependent stepping rate under scalar opposition force `F_mag`:

    k_step(F) = k_step_0 * max(0, 1 − F_mag / F_stall)   [s⁻¹]

This is the linear (Finer–Simmons) force-velocity relationship: the rate
decreases linearly from `k_step_0` at zero load to `0` at the stall force.
The `max(0, ...)` clamp prevents the rate from going negative for supra-stall
loads (which can occur transiently in multi-motor systems).

# Arguments
- `k_step_0`: Zero-load stepping rate in s⁻¹.
- `F_mag`: Magnitude of the opposing force, in pN. Must be ≥ 0.
- `F_stall`: Stall force in pN. Must be > 0 (ensured by constructor).

# Returns
The load-dependent stepping rate in s⁻¹ ∈ [0, k_step_0].

# Performance
Two FLOPs plus a `max` — fully inline, SIMD-transparent.

# Units
`k_step_0`: s⁻¹. `F_mag`, `F_stall`: pN. Return: s⁻¹.
"""
@inline function _load_step_rate(k_step_0::T, F_mag::T, F_stall::T) where {T<:AbstractFloat}
    # Linear force-velocity: k_step goes to 0 at stall force.
    return k_step_0 * max(zero(T), one(T) - F_mag / F_stall)
end

"""
    _force_magnitude_at_node(ps::PointSystem{D,T,AT}, g::Int) where {D,T,AT} -> T

Return the scalar magnitude of the accumulated mechanical force at global
point pool index `g`, in pN.

Reads all `D` components of `ps.forces[·][g]` and computes their Euclidean
norm. Used to supply the load force for both `_bell_off_rate` and
`_load_step_rate` in the rate enumeration pass.

# Arguments
- `ps`: The `PointSystem` providing the force buffer.
- `g`: 1-based global point pool index of the bound node.

# Returns
`‖ps.forces[g]‖` in pN. Zero if the point has no accumulated force.

# Performance
D scalar reads + 1 `norm` via `SVector`. Fully inline, zero allocation.
"""
@inline function _force_magnitude_at_node(
        ps :: PointSystem{D,T,AT},
        g  :: Int,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    # Read D force components into a stack-allocated SVector.
    F_vec = SVector{D,T}(ntuple(@inline(d -> @inbounds(ps.forces[d][g])), Val(D)))
    return norm(F_vec)   # [pN]
end

"""
    _complex_position(cs::ComplexSystem{D,T,N,AT}, i::Int) where {D,T,N,AT}
        -> SVector{D,T}

Extract the anchor position of complex slot `i` as a stack-allocated
`SVector{D,T}`, in μm.

# Arguments
- `cs`: The `ComplexSystem` providing position arrays.
- `i`: 1-based complex slot index.

# Returns
`SVector{D,T}` of the complex anchor position in μm.
"""
@inline function _complex_position(
        cs :: ComplexSystem{D,T,N,AT},
        i  :: Int,
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}
    return SVector{D,T}(ntuple(@inline(d -> @inbounds(cs.positions[d][i])), Val(D)))
end

"""
    _node_position(ps::PointSystem{D,T,AT}, g::Int) where {D,T,AT} -> SVector{D,T}

Extract the position of fiber node at global pool index `g` as a
stack-allocated `SVector{D,T}`, in μm.
"""
@inline function _node_position(
        ps :: PointSystem{D,T,AT},
        g  :: Int,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    return SVector{D,T}(ntuple(@inline(d -> @inbounds(ps.positions[d][g])), Val(D)))
end

# ============================================================================
# _step_target_node — CSR-Based Directional Step Target Lookup
# ============================================================================

"""
    _step_target_node(g::Int, fs::FiberSystem, directionality::Int8) -> Int

Given a bound node at global pool index `g` and a motor directionality,
return the global pool index of the NEXT node along the fiber in the stepping
direction, or `0` if stepping is impossible (fiber end reached).

Uses the fixed-stride CSR arithmetic to:
  1. Identify which fiber `i` owns node `g` and what its local offset is.
  2. Compute the proposed new local offset (±1).
  3. Validate: the new local offset must be in `[1, n_points[i]]`.
  4. Return the corresponding global pool index, or `0` if out of bounds.

# Arguments
- `g`: 1-based global pool index of the current bound node.
- `fs`: `FiberSystem` providing `stride`, `n_points`.
- `directionality`: `+1` for plus-end stepping, `-1` for minus-end stepping.

# Returns
The 1-based global pool index of the step target, or `0` if at the fiber end.

# Performance
Pure integer arithmetic + 1 array read (`fs.n_points[i]`). Fully inline.
"""
@inline function _step_target_node(
        g             :: Int,
        fs            :: FiberSystem,
        directionality :: Int8,
) :: Int
    stride = fs.stride

    # 0-based offset arithmetic for clarity.
    g0 = g - 1                   # 0-based global index
    fiber_i  = g0 ÷ stride       # 0-based fiber slot index
    local_i0 = g0 % stride       # 0-based local position within fiber block

    # Proposed new local offset (0-based) after one step.
    new_local_i0 = local_i0 + Int(directionality)

    # Validate: must be within [0, n_points[fiber_i+1] − 1] (0-based bounds).
    nₚ = Int(@inbounds fs.n_points[fiber_i + 1])   # 1-based fiber index
    (new_local_i0 < 0 || new_local_i0 >= nₚ) && return 0

    # Convert back to 1-based global pool index.
    return fiber_i * stride + new_local_i0 + 1
end

# ============================================================================
# _push_event! — Amortized Event Buffer Appender
# ============================================================================

"""
    _push_event!(kc::KineticCache{T}, ev::KineticEvent{T}) where {T}

Append a new `KineticEvent` to `kc.events` and increment `kc.n_events`.
If the current buffer is full, the `Vector` grows automatically (Julia's
amortized doubling strategy), incurring O(n) cost only on capacity doublings.

Separate `cumulative_rates` resizing is deferred to `_build_cumulative_rates!`.

# Arguments
- `kc`: The `KineticCache` to append into.
- `ev`: The `KineticEvent{T}` to add.
"""
@inline function _push_event!(kc::KineticCache{T}, ev::KineticEvent{T}) where {T}
    kc.n_events += 1
    n = kc.n_events
    if n <= length(kc.events)
        @inbounds kc.events[n] = ev
    else
        # Buffer exhausted: grow with Julia's standard amortized-doubling push.
        push!(kc.events, ev)
    end
end

# ============================================================================
# _build_cumulative_rates! — Gillespie Cumulative Sum Builder
# ============================================================================

"""
    _build_cumulative_rates!(kc::KineticCache{T}) where {T} -> T

Build the prefix-sum (cumulative rate) array from `kc.events[1:n_events]`
and return the total rate `R_total = Σᵢ events[i].rate` in s⁻¹.

The cumulative rate array `kc.cumulative_rates[k] = Σᵢ₌₁ᵏ events[i].rate`
is used by [`draw_next_event`](@ref) for O(log N) event selection via binary
search on a sorted array.

Resizes `kc.cumulative_rates` to `kc.n_events` if necessary.

# Returns
`R_total` — the total stochastic event rate in s⁻¹. Returns `0.0` if
`n_events == 0`.
"""
function _build_cumulative_rates!(kc::KineticCache{T}) where {T<:AbstractFloat}
    n = kc.n_events
    n == 0 && return zero(T)

    # Grow cumulative rate buffer if needed.
    if length(kc.cumulative_rates) < n
        resize!(kc.cumulative_rates, n)
    end

    running = zero(T)
    @inbounds for k in 1:n
        running += kc.events[k].rate
        kc.cumulative_rates[k] = running
    end

    return running   # R_total [s⁻¹]
end

# ============================================================================
# compute_rates! — Enumerate All Possible Events and Their Rates
# ============================================================================

"""
    compute_rates!(kc::KineticCache{T},
                   cs::ComplexSystem{D,T,N,AT},
                   ps::PointSystem{D,T,AT},
                   fs::FiberSystem{D,T,AT},
                   motor_params::AbstractVector{<:MotorKineticParameters{T}};
                   type_ids::AbstractVector{<:Integer}) where {D,T,N,AT}
        -> T

Enumerate ALL possible stochastic kinetic events across ALL active motor
complexes and ALL their handles, populating `kc.events[1:kc.n_events]` with
`KineticEvent` records and returning the total event rate `R_total` (s⁻¹).

This is the O(C × N × M) rate assembly pass where C = number of active
complexes, N = valence, M = mean accessible nodes per binding search.

# Algorithm (per active complex `i`, per handle `k` in `1:N`)

## Case 1: Handle `k` is UNBOUND (`cs.handles[i][k] == 0`)
Scan all active fiber nodes `g` within `binding_radius` of `cs.positions[i]`:
   → Push `KineticEvent(i, k, BIND_EVENT, g, k_on)` for each such node.

## Case 2: Handle `k` is BOUND (`cs.handles[i][k] != 0`)
Let `g = cs.handles[i][k]` (the bound PointSystem node index).

  (a) UNBIND event: rate = Bell model k_off(F) = k_off_0 * exp(|F_g| / F_d)
      → Push `KineticEvent(i, k, UNBIND_EVENT, 0, k_off(F))`.

  (b) STEP event (if k_step_0 > 0 and a valid step target exists):
      - Compute step target `g_next = _step_target_node(g, fs, directionality)`.
      - If `g_next != 0` (not at fiber end): compute load-dependent step rate.
      - Push `KineticEvent(i, k, STEP_EVENT, g_next, k_step(F))`.

# Arguments
- `kc`: The [`KineticCache{T}`](@ref) to populate. `kc.n_events` is reset to
  `0` at the start of each call.
- `cs`: The `ComplexSystem{D,T,N,AT}` providing complex positions and handle
  binding states.
- `ps`: The `PointSystem{D,T,AT}` providing node positions (for binding
  search) and forces (for Bell model and step rate).
- `fs`: The `FiberSystem{D,T,AT}` providing fiber CSR metadata (for step
  target calculation and per-fiber node enumeration).
- `motor_params`: A 1-based lookup array of `MotorKineticParameters{T}`, one
  per complex species. Indexed by `type_ids[i]` for complex `i`.
- `type_ids`: A 1-based integer array mapping complex slot `i` to its kinetic
  species index into `motor_params`. Must have length ≥ `cs.capacity`.

# Returns
`R_total` — the total rate of all enumerated events, in s⁻¹.

# Notes
- The force snapshot in `ps.forces` must reflect the mechanical state at the
  END of the preceding integration step (i.e. `ps.forces` must NOT have been
  zeroed by `zero_forces!` yet for the current step). The Engine (Phase 6)
  is responsible for the correct call ordering.
- The binding search is a NAÏVE LINEAR SCAN over all active fiber nodes —
  O(N_fibers × stride) per complex. For large systems, Phase 6 will replace
  this with a cell-list accelerated lookup.
- `kc.n_events` is reset to `0` at the very beginning. The caller does not
  need to clear it manually before calling `compute_rates!`.

# Units
Forces from `ps.forces`: pN. `motor_params.*`: see `MotorKineticParameters`.
Return: s⁻¹.
"""
function compute_rates!(
        kc           :: KineticCache{T},
        cs           :: ComplexSystem{D,T,N,AT},
        ps           :: PointSystem{D,T,AT},
        fs           :: FiberSystem{D,T,AT},
        motor_params :: AbstractVector{<:MotorKineticParameters{T}},
        type_ids     :: AbstractVector{<:Integer},
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}

    # Reset the event counter — all previous events are stale.
    kc.n_events = 0

    @inbounds for i in 1:cs.capacity
        cs.active[i] || continue   # skip inactive complex slots

        # Kinetic parameters for this complex's species.
        tid    = Int(type_ids[i])
        params = motor_params[tid]

        # Complex anchor position: used for binding radius search.
        p_cx = _complex_position(cs, i)   # SVector{D,T} [μm]

        # Retrieve this complex's handle record: NTuple{N,Int32}.
        handle_record = cs.handles[i]

        # ── Loop over all N handles ────────────────────────────────────────
        for k in 1:N
            bound_node = Int(handle_record[k])   # 0 = unbound, >0 = bound

            if bound_node == 0
                # ──────────────────────────────────────────────────────────
                # UNBOUND HANDLE: enumerate BIND events to nearby fiber nodes.
                # Binding search: linear scan over all active fiber nodes
                # within params.binding_radius of p_cx.
                # ──────────────────────────────────────────────────────────
                r_bind_sq = params.binding_radius * params.binding_radius  # [μm²]

                for fi in 1:fs.capacity
                    fs.active[fi] || continue

                    nₚ   = Int(fs.n_points[fi])
                    base = point_offset(fs, fi)

                    for j in 0:(nₚ - 1)
                        g = base + j   # global pool index of fiber node [1-based]

                        # Check node activity (defensive).
                        ps.active[g] || continue

                        # Squared distance from complex anchor to this node.
                        p_g   = _node_position(ps, g)       # [μm]
                        δ     = p_g - p_cx                  # [μm]
                        dist² = dot(δ, δ)                   # [μm²]

                        dist² > r_bind_sq && continue   # outside binding radius

                        # Within binding radius: push a BIND event.
                        _push_event!(kc, KineticEvent{T}(
                            Int32(i),
                            Int8(k),
                            BIND_EVENT,
                            Int32(g),
                            params.k_on,       # [s⁻¹]
                        ))
                    end   # node loop
                end   # fiber loop

            else
                # ──────────────────────────────────────────────────────────
                # BOUND HANDLE: enumerate UNBIND and (possibly) STEP events.
                # ──────────────────────────────────────────────────────────
                g = bound_node   # global pool index of bound node

                # Scalar force magnitude at the bound node [pN].
                F_mag = _force_magnitude_at_node(ps, g)

                # (a) UNBIND event — Bell model.
                k_off = _bell_off_rate(params.k_off_0, F_mag, params.F_detach)

                _push_event!(kc, KineticEvent{T}(
                    Int32(i),
                    Int8(k),
                    UNBIND_EVENT,
                    Int32(0),
                    k_off,          # [s⁻¹], ≥ k_off_0
                ))

                # (b) STEP event — only for processive motors with k_step_0 > 0
                #     and a valid step direction.
                if params.k_step_0 > zero(T) && params.directionality != Int8(0)
                    g_next = _step_target_node(g, fs, params.directionality)

                    if g_next != 0   # valid step target (not at fiber end)
                        k_step = _load_step_rate(params.k_step_0, F_mag, params.F_stall)

                        if k_step > zero(T)   # skip zero-rate events (stall/post-stall)
                            _push_event!(kc, KineticEvent{T}(
                                Int32(i),
                                Int8(k),
                                STEP_EVENT,
                                Int32(g_next),
                                k_step,        # [s⁻¹]
                            ))
                        end
                    end
                end   # stepping block

            end   # unbound/bound branch
        end   # handle loop k
    end   # complex loop i

    # Build the cumulative rate array and return R_total.
    return _build_cumulative_rates!(kc)
end

# ============================================================================
# draw_next_event — Gillespie Event Time and Selection
# ============================================================================

"""
    draw_next_event(kc::KineticCache{T}, R_total::T) where {T}
        -> Tuple{T, Int}

Draw the Gillespie waiting time `τ` to the next stochastic event and select
the index `m` of that event from `kc.events[1:n_events]`.

# Algorithm (Gillespie Direct Method)
1. Draw `u₁, u₂ ~ Uniform(0, 1)` from `kc.rng`.
2. Waiting time: `τ = −log(u₁) / R_total` [s]. Exponentially distributed
   with mean `1 / R_total`.
3. Event selection: find first `m` such that `cumulative_rates[m] ≥ u₂ * R_total`.
   Implemented via binary search (`searchsortedfirst`) in O(log N_events).

# Arguments
- `kc`: The `KineticCache{T}` with a populated `cumulative_rates` array.
- `R_total`: Total event rate in s⁻¹ (returned by `compute_rates!` or
  `_build_cumulative_rates!`). Must be > 0.

# Returns
`(τ, m)` where `τ` is the waiting time in seconds and `m` is the 1-based
index into `kc.events` of the selected firing event.

# Preconditions
- `kc.n_events > 0` and `R_total > 0`. If `n_events == 0` or `R_total == 0`,
  callers should bypass this function and return `(Inf, 0)` directly.

# Performance
Two `rand` calls (SIMD-friendly Xoshiro) + one `searchsortedfirst` on the
cumulative rates subarray. No heap allocations.
"""
function draw_next_event(kc::KineticCache{T}, R_total::T) where {T<:AbstractFloat}
    # u₁: determines waiting time τ via the exponential CDF inverse.
    u₁ = rand(kc.rng, T)
    τ  = -log(u₁) / R_total   # [s] — time to next event

    # u₂: determines WHICH event fires.
    u₂       = rand(kc.rng, T)
    threshold = u₂ * R_total   # [s⁻¹] — threshold in cumulative rate space

    # Binary search on the cumulative rate prefix of length kc.n_events.
    # `searchsortedfirst` returns the first index m where cumulative_rates[m] ≥ threshold.
    cum_view = @inbounds view(kc.cumulative_rates, 1:kc.n_events)
    m = searchsortedfirst(cum_view, threshold)

    # Guard: clamp to valid range (numerical rounding can push m just past n_events).
    m = min(m, kc.n_events)

    return (τ, m)
end

# ============================================================================
# execute_event! — Mutate ComplexSystem Based on Fired Event
# ============================================================================

"""
    execute_event!(cs::ComplexSystem{D,T,N,AT},
                   ev::KineticEvent{T}) where {D,T,N,AT}

Apply the stochastic event `ev` to `cs` by mutating the relevant handle
binding state. This is the single-point-of-truth for all kinetic state changes.

# Mutations by Event Type

**`BIND_EVENT`** (`ev.event_type == BIND_EVENT`):
    Sets handle `ev.handle_idx` of complex `ev.complex_idx` to `ev.target_node`.
    After execution: `cs.handles[ev.complex_idx][ev.handle_idx] = ev.target_node`.
    The handle transitions from UNBOUND (0) → BOUND (target_node > 0).

**`UNBIND_EVENT`** (`ev.event_type == UNBIND_EVENT`):
    Clears handle `ev.handle_idx` of complex `ev.complex_idx` to the
    inactive sentinel `Int32(0)`.
    The handle transitions from BOUND → UNBOUND.

**`STEP_EVENT`** (`ev.event_type == STEP_EVENT`):
    Advances handle `ev.handle_idx` from its current node to `ev.target_node`
    (the adjacent fiber node in the stepping direction).
    The handle transitions BOUND(old_g) → BOUND(new_g).

# NTuple Mutation Pattern
Since `cs.handles` stores `NTuple{N,Int32}` (immutable tuples), mutation is
accomplished via `Base.setindex(old_tuple, new_val, k)`, which constructs a
new NTuple with only position `k` changed, and writes it back to
`cs.handles[ev.complex_idx]`. This is a pointer-level write — the new tuple
is allocated ON THE STACK (it is `isbits`) and written directly into the
backing array, with no heap allocation.

# Arguments
- `cs`: The `ComplexSystem{D,T,N,AT}` to mutate. All other simulation data
  structures are UNMODIFIED by this function; force updates and position
  updates are deferred to the next mechanical integration step.
- `ev`: The `KineticEvent{T}` specifying what to do and to which handle.

# Returns
`nothing`. `cs.handles[ev.complex_idx]` is mutated in-place.

# Notes
- No validity checks are performed inside `execute_event!` for performance.
  Callers must guarantee that `ev.complex_idx` is within `1:cs.capacity`,
  `ev.handle_idx` is within `1:N`, and `ev.target_node` is a valid
  `PointSystem` index (> 0 for BIND/STEP, 0 for UNBIND).
- The position of the complex anchor (`cs.positions[·][i]`) is NOT updated
  here. Complex body positions are updated by the Mechanical Solver (Phase 5)
  based on the spring forces exerted by bound handles.
"""
function execute_event!(
        cs :: ComplexSystem{D,T,N,AT},
        ev :: KineticEvent{T},
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}

    i = Int(ev.complex_idx)   # 1-based complex slot
    k = Int(ev.handle_idx)    # 1-based handle index within NTuple{N,Int32}

    # Read the current handle record (immutable NTuple{N,Int32}).
    old_record = @inbounds cs.handles[i]

    if ev.event_type == BIND_EVENT
        # BIND: set handle k from 0 → target_node.
        # Base.setindex creates a new NTuple with only slot k changed.
        new_record = Base.setindex(old_record, Int32(ev.target_node), k)

    elseif ev.event_type == UNBIND_EVENT
        # UNBIND: set handle k from bound_node → 0 (inactive sentinel).
        new_record = Base.setindex(old_record, Int32(0), k)

    else  # STEP_EVENT
        # STEP: advance handle k from current node → adjacent node.
        new_record = Base.setindex(old_record, Int32(ev.target_node), k)
    end

    # Write the updated record back into the SoA handle array.
    @inbounds cs.handles[i] = new_record

    return nothing
end

# ============================================================================
# advance_kinetics! — Top-Level KMC Integration Step Driver
# ============================================================================

"""
    advance_kinetics!(kc::KineticCache{T},
                      cs::ComplexSystem{D,T,N,AT},
                      ps::PointSystem{D,T,AT},
                      fs::FiberSystem{D,T,AT},
                      motor_params::AbstractVector{<:MotorKineticParameters{T}},
                      type_ids::AbstractVector{<:Integer},
                      dt::T) where {D,T,N,AT}
        -> Tuple{Int, T}

Top-level KMC driver. Execute ALL stochastic kinetic events within the
mechanical timestep window `[0, dt]` using the exact Gillespie First-Reaction
Method. Iterates the full Gillespie loop (enumerate → draw → execute) until
either the time budget `dt` is exhausted or the system has no possible events.

# Algorithm: Gillespie FRM Loop
```
t_remaining = dt
n_fired     = 0

while t_remaining > 0:
    R_total = compute_rates!(kc, cs, ps, fs, motor_params, type_ids)
    R_total == 0 → break (no events possible)

    (τ, m) = draw_next_event(kc, R_total)
    τ > t_remaining → break (next event is after the window closes)

    execute_event!(cs, kc.events[m])
    t_remaining -= τ
    n_fired     += 1
```

This loop runs until one of two termination conditions:
  1. **Time budget exhausted**: `τ > t_remaining` — the next event falls
     after the mechanical timestep boundary. No event fires, and the
     simulation correctly proceeds to the next mechanical step.
  2. **Rate depletion**: `R_total == 0` — all handles are either unbound with
     no accessible nodes, or the system has converged to a state with no
     possible transitions. Rare in active biological networks but correctly
     handled.

# Arguments
- `kc`: [`KineticCache{T}`](@ref) providing working buffers and RNG.
- `cs`: [`ComplexSystem{D,T,N,AT}`](@ref) — the motor complex pool. MUTATED
  by each `execute_event!` call.
- `ps`: [`PointSystem{D,T,AT}`](@ref) — node positions and forces. READ-ONLY
  within this function (no force modifications).
- `fs`: [`FiberSystem{D,T,AT}`](@ref) — fiber CSR metadata. READ-ONLY.
- `motor_params`: Per-species [`MotorKineticParameters{T}`](@ref) array.
- `type_ids`: 1-based species ID array for each complex slot. Length ≥
  `cs.capacity`.
- `dt`: Mechanical timestep duration in seconds. All kinetic events within
  `[0, dt]` are executed; the first event past the window is not.

# Returns
`(n_fired, R_total_last)`:
  - `n_fired::Int`: Number of stochastic events executed in this step.
    Useful for diagnostics and for adjusting dt if too many events fire.
  - `R_total_last::T`: The total event rate (s⁻¹) at the start of the LAST
    Gillespie iteration (before termination). Useful for monitoring system
    activity and for adaptive timestep control: if `R_total_last * dt ≫ 1`,
    the simulation is in a kinetically fast regime and a smaller dt is
    recommended to preserve Gillespie exactness.

# Units
`dt`: s. `R_total_last`: s⁻¹.

# Performance Notes
- Each iteration of the Gillespie loop calls `compute_rates!`, which is
  O(C × N × M) where C = active complexes, N = valence, M = mean accessible
  nodes per binding search. For large systems with many simultaneous events,
  this loop may dominate wall-clock time. Phase 6 (Core/Kernels.jl) will
  parallelise `compute_rates!` via KernelAbstractions.
- For systems where `R_total * dt ≪ 1` (rare events per step), this loop
  almost always executes ZERO times (τ > dt on the first draw), making the
  KMC overhead effectively two `rand` calls + one `compute_rates!` pass.
- For high-rate systems (e.g. many fast crosslinkers), multiple iterations
  may occur per dt. Monitor `n_fired` and keep `n_fired < 10` for
  computational efficiency.

# Examples
```julia
kc = build_kinetic_cache(Float64; seed=1234)
type_ids = fill(1, cs.capacity)

n_fired, R = advance_kinetics!(kc, cs, ps, fs, [kinesin_params], type_ids, 1e-5)
println("Fired \$n_fired events at R=\$R s⁻¹")
```
"""
function advance_kinetics!(
        kc           :: KineticCache{T},
        cs           :: ComplexSystem{D,T,N,AT},
        ps           :: PointSystem{D,T,AT},
        fs           :: FiberSystem{D,T,AT},
        motor_params :: AbstractVector{<:MotorKineticParameters{T}},
        type_ids     :: AbstractVector{<:Integer},
        dt           :: T,
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}

    t_remaining  = dt     # [s] — time budget for kinetic events this step
    n_fired      = 0      # running count of events executed
    R_total_last = zero(T)

    while t_remaining > zero(T)

        # ── Step 1: Enumerate all events and compute total rate ────────────
        R_total = compute_rates!(kc, cs, ps, fs, motor_params, type_ids)
        R_total_last = R_total

        # If no events are possible (all handles in states with zero rates),
        # break immediately — nothing can fire.
        (kc.n_events == 0 || R_total <= zero(T)) && break

        # ── Step 2: Draw waiting time and select event ─────────────────────
        (τ, m) = draw_next_event(kc, R_total)

        # If the next event falls AFTER the mechanical timestep window, stop.
        # No event fires in this integration step for this remaining budget.
        τ > t_remaining && break

        # ── Step 3: Execute the selected event ────────────────────────────
        @inbounds execute_event!(cs, kc.events[m])

        # Advance the kinetic clock and accumulate the event count.
        t_remaining -= τ
        n_fired     += 1

        # ── Loop: re-enumerate rates with the updated system state. ────────
        # Rates change after every event (a newly bound handle contributes
        # UNBIND and STEP events; a newly unbound handle contributes BIND
        # events to nearby nodes). We therefore call compute_rates! fresh at
        # the top of each iteration rather than doing a partial update.
        #
        # For the rare case where MANY events fire per dt (high-rate regime),
        # this full re-enumeration dominates cost. Phase 6 will add an
        # incremental rate-update variant that modifies only the rates
        # affected by the most recent event.

    end   # Gillespie FRM loop

    return (n_fired, R_total_last)
end

# ============================================================================
# Diagnostic Utilities
# ============================================================================

"""
    count_bound_handles(cs::ComplexSystem{D,T,N,AT}) where {D,T,N,AT} -> Int

Return the total number of BOUND handles across all active motor complexes,
i.e. the number of `(i, k)` pairs where `cs.handles[i][k] ≠ 0` and
`cs.active[i] == true`.

Intended for diagnostics: monitoring binding occupancy during equilibration,
and for sanity-checking that unbinding rates are correctly computed.

# Returns
Total bound handle count as an `Int`. O(C × N) scan.

# Examples
```julia
n_bound = count_bound_handles(cs)
occupancy = n_bound / (cs.n_active * N)
println("Binding occupancy: \$(round(100*occupancy, digits=1))%")
```
"""
function count_bound_handles(
        cs :: ComplexSystem{D,T,N,AT},
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}
    count = 0
    @inbounds for i in 1:cs.capacity
        cs.active[i] || continue
        rec = cs.handles[i]
        for k in 1:N
            count += (rec[k] != Int32(0)) ? 1 : 0
        end
    end
    return count
end

"""
    mean_off_rate(cs::ComplexSystem{D,T,N,AT},
                  ps::PointSystem{D,T,AT},
                  motor_params::AbstractVector{<:MotorKineticParameters{T}},
                  type_ids::AbstractVector{<:Integer}) where {D,T,N,AT} -> T

Compute the mean Bell-model unbinding rate across all currently BOUND handles,
in s⁻¹. Useful for estimating the average bond lifetime `τ_bond = 1 / k_off_mean`
and for validating that force loading is within the expected range.

# Returns
The arithmetic mean of `k_off(F)` over all bound handles. Returns `zero(T)`
if no handles are currently bound.

# Units: s⁻¹.
"""
function mean_off_rate(
        cs           :: ComplexSystem{D,T,N,AT},
        ps           :: PointSystem{D,T,AT},
        motor_params :: AbstractVector{<:MotorKineticParameters{T}},
        type_ids     :: AbstractVector{<:Integer},
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}

    total_rate = zero(T)
    n_bound    = 0

    @inbounds for i in 1:cs.capacity
        cs.active[i] || continue
        tid    = Int(type_ids[i])
        params = motor_params[tid]
        rec    = cs.handles[i]

        for k in 1:N
            g = Int(rec[k])
            g == 0 && continue   # unbound handle

            F_mag    = _force_magnitude_at_node(ps, g)
            k_off    = _bell_off_rate(params.k_off_0, F_mag, params.F_detach)
            total_rate += k_off
            n_bound    += 1
        end
    end

    return n_bound > 0 ? total_rate / T(n_bound) : zero(T)
end

"""
    equilibrium_occupancy(k_on::T, k_off_0::T, n_sites::Int) where {T} -> T

Compute the theoretical steady-state binding occupancy for a single handle
in a well-mixed system with `n_sites` accessible binding sites, at zero force:

    occupancy = (k_on * n_sites) / (k_on * n_sites + k_off_0)

This is the fraction of time the handle spends in the bound state at
equilibrium. Useful for choosing `k_on` and `k_off_0` to achieve a target
occupancy given the typical number of accessible nodes per motor.

# Arguments
- `k_on`: Per-site binding rate in s⁻¹.
- `k_off_0`: Zero-force unbinding rate in s⁻¹.
- `n_sites`: Typical number of accessible fiber nodes within binding radius.

# Returns
Equilibrium occupancy ∈ [0, 1].
"""
@inline function equilibrium_occupancy(k_on::T, k_off_0::T, n_sites::Int) where {T}
    total_on = k_on * T(n_sites)
    return total_on / (total_on + k_off_0)
end
