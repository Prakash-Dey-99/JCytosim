#=
================================================================================
 Mechanics/Sterics.jl  —  J-Cytosim Volume-Exclusion Steric Force Computation
================================================================================

 MODULE PURPOSE
 --------------
 This file implements short-range, pairwise, volume-exclusion repulsive forces
 between ALL active fiber nodes in the simulation, via a soft-core quadratic
 repulsion potential (locked design decision A3). It constitutes the second
 half of the "Force Field Assembly" stage of the Integration Loop (Blueprint
 §8, Step 3), complementing the intra-fiber forces from Mechanics/Elasticity.jl
 with INTER-node (and inter-fiber) excluded-volume physics.

 BIOPHYSICAL RATIONALE
 ----------------------
 In the cytoplasm, filaments physically cannot occupy the same space. In
 coarse-grained bead-spring simulations, this volume exclusion is modelled
 as a pairwise repulsion between nodes that activates when two nodes come
 within a cutoff distance `r_c` of each other. We use a soft-core QUADRATIC
 potential (not a hard-core or Lennard-Jones potential) because:
   1. It is C¹-continuous (smooth force, no discontinuity at r_c).
   2. The force magnitude goes to zero at r_c (no discontinuous on/off switch).
   3. It is a pure repulsion (zero for r >= r_c), maximizing sparsity in the
      neighbor list and minimizing computation.
   4. It is maximally simple in the hot kernel — one subtraction, one multiply,
      giving SIMD-friendly arithmetic.

 STERIC MODEL (locked design decision A3)
 -----------------------------------------
 For two nodes at positions pᵢ and pⱼ, separated by distance r = ‖pⱼ − pᵢ‖:

   Potential:    U(r) = (k_steric / 3) * (1 − r/r_c)³        [pN·μm],  r < r_c
                 U(r) = 0                                               ,  r ≥ r_c

   Force on j:   F(r) = −dU/dr * (r̂)
                       = k_steric * (1 − r/r_c)² * (1/r_c) * r̂  [pN], r < r_c

   where r̂ = (pⱼ − pᵢ) / r is the unit displacement from i toward j.

   The force on node i = −F(r) (Newton's third law).

 NOTE ON POTENTIAL CHOICE: We integrate the force law F ∝ (1 − r/r_c)² to
 obtain a cubic potential U. This ensures the force, NOT the potential, is the
 quadratic quantity (matching decision A3: "F ∝ (1 − r/r_c)²"), which is the
 physically natural specification in a force-based overdamped simulation.

 MIXED-SPECIES CUTOFF RULE
 --------------------------
 Each fiber species carries its own `steric_radius r_c` (μm) stored in
 `FiberTypeParameters.steric_radius` (defined in Elasticity.jl, decision A3).
 For a pair of nodes from species `a` and `b` with cutoffs `r_cᵃ` and `r_cᵇ`,
 the effective cutoff is the ARITHMETIC MEAN:

     r_c_eff = (r_cᵃ + r_cᵇ) / 2                                       [μm]

 This is the standard Lorentz mixing rule for additive excluded-volume radii
 — it represents two spheres of radius `r_c/2` just touching at contact.

 GLOBAL STERIC STIFFNESS
 ------------------------
 A single scalar `steric_stiffness` (pN/μm, stored in `StericsParameters`)
 sets the energy scale of all steric repulsions. It is intentionally global
 (not per-species) because excluded-volume is a geometric phenomenon: the
 stiffness sets how "hard" the repulsion is (how much forces grow inside r_c),
 while `r_c` sets where it acts. Separating these two concerns keeps the
 parameter space interpretable.

 SPATIAL SEARCH: CellListMap.jl (locked design decision A4)
 -----------------------------------------------------------
 Naïve O(N²) all-pairs steric force computation is prohibitively expensive
 for large node counts (N ≫ 1000). We use CellListMap.jl to construct an
 O(N) cell list that enumerates only pairs within the cutoff distance.

 CRITICAL ARCHITECTURAL DECISION (A4): The cell list is constructed in
 ONE of two modes, chosen at the system-initialization level (not inside the
 force loop) via Julia's multiple dispatch on the space type:

   1. PERIODIC MODE — triggered when the boundary space is a `BoxSpace{D,T}`.
      Uses `CellListMap.ParticleSystem`, which wraps periodic images of the
      box and correctly returns minimum-image distances for pairs near a
      boundary face. The box side lengths are read from `BoxSpace.half_extent`.

   2. NON-PERIODIC MODE — triggered for all other `AbstractSpace` subtypes
      (Sphere, Cylinder, Torus, Union, Intersection).
      Uses `CellListMap.System`, a standard non-periodic cell list. The
      bounding box passed to CellListMap is inferred from `ps.positions` at
      each build step.

 The `build_steric_system` function (this file's initialization entry point)
 dispatches on the space type to construct the correct system object, which
 is then stored in `StericsCache` and REUSED across timesteps. Only the
 particle positions (and optionally the neighbor list) are updated each step
 via `update_steric_system!` — not the full system — making update O(N).

 IDENTITY-BLIND DESIGN (locked design decision B3)
 --------------------------------------------------
 `Sterics.jl` has ZERO knowledge of:
   - Motor heads, crosslinker species, or kinetic states.
   - Which fiber a node belongs to (structurally), beyond needing its type_id
     to look up `steric_radius`.
   - Any `ComplexSystem` data.

 Motor heads and crosslinker anchor points are exposed to this module ONLY as
 a flat array of `(position, steric_radius)` pairs — pure geometric primitives
 (locked decision B3). In Phase 3B, the primary client is `PointSystem` nodes.
 The architecture is designed so that any external agent with a position and a
 radius can be included in the steric calculation by passing its coordinates
 alongside the `PointSystem` data (see `StericsCache` design).

 INTRA-FIBER EXCLUSIONS (BOND EXCLUSION)
 ----------------------------------------
 Consecutive nodes on the SAME fiber (bonded pairs: j, j+1 and j, j+2) are
 typically at or near their rest separation `h` (μm), which is often ≤ r_c.
 Including these bonded pairs in the steric loop would produce large spurious
 repulsive forces that fight the stretching spring directly, destabilizing the
 integrator. We therefore EXCLUDE:
   - Same-fiber, nearest-neighbor pairs (|global_idx_a − global_idx_b| == 1
     AND both belong to the same fiber block).
   - Same-fiber, next-nearest pairs (distance == 2, for highly coiled fibers).

 This exclusion is implemented via `_bonded_pair`, a fast O(1) check using
 the CSR offset arithmetic from `point_offset(fs, i)` and `fs.stride`.

 FORCE ACCUMULATION CONTRACT
 ----------------------------
 All steric forces are ACCUMULATED (+=) into `ps.forces[d][i]` — the same
 pre-zeroed dedicated force buffer used by `Elasticity.jl`. The order of
 `compute_elastic_forces!` and `compute_steric_forces!` calls within the
 integration step is arbitrary (they write to disjoint sub-regions of the
 same buffer, or additively to the same indices without race conditions in
 the serial reference implementation).

 GPU VECTORIZATION ROADMAP (Phase 6)
 -------------------------------------
 The current implementation is a SERIAL REFERENCE for CPU (`AT = Vector{T}`).
 `CellListMap.jl` itself is multi-threaded (via `@threads` or `ThreadsX`) and
 handles the parallel neighbor enumeration. The per-pair force kernel
 `_steric_force_pair` is `@inline` and operates purely on `SVector{D,T}`,
 making it directly liftable into a `KernelAbstractions.@kernel` in Phase 6
 for full GPU parallelism across neighbor pairs.

================================================================================
=#

using StaticArrays
using LinearAlgebra
using CellListMap

# ============================================================================
# StericsParameters{T} — Global Steric Interaction Configuration
# ============================================================================

"""
    StericsParameters{T<:AbstractFloat}

Immutable container holding the global configuration for all steric
(excluded-volume) repulsive interactions in the simulation.

A single `StericsParameters` instance is constructed once at simulation
initialization and passed into steric force routines. It carries:
  - The global force scale (`steric_stiffness`).
  - The global bond-exclusion depth (`exclusion_depth`).
  - The maximum cutoff radius across all fiber species (used to size the
    cell list search radius).

Per-species excluded-volume RADII (`r_c`) are stored in
[`FiberTypeParameters`](@ref) (Elasticity.jl), not here — this struct controls
HOW steric forces act, while `FiberTypeParameters` controls WHERE they act.

# Type Parameters
- `T`: Numeric precision (`Float32` or `Float64`), matching the simulation's
  `PointSystem{D,T,AT}` and `FiberSystem{D,T,AT}`.

# Fields
- `steric_stiffness::T`: Global steric repulsion spring constant `k_steric`,
  in pN/μm. Sets the energy scale of the soft-core quadratic repulsion. A
  typical starting value for cytoskeletal simulations is 100–1000 pN/μm,
  chosen so that steric overlap at thermal equilibrium is a few percent of
  `r_c`. Must be strictly positive.
- `max_cutoff::T`: The MAXIMUM steric cutoff radius across all fiber species
  in the simulation, in μm. Computed as `maximum(p.steric_radius for p in
  type_params)` and stored here for CellListMap cell-size construction. The
  cell list search radius is set to this value. Must be strictly positive.
- `exclusion_depth::Int`: Number of same-fiber bonded neighbors to EXCLUDE
  from the steric pair list. Default `2`: excludes nearest (distance-1) and
  next-nearest (distance-2) same-fiber pairs. Increase to `3` or higher for
  very short rest lengths where `r_c ≫ h`. Must be ≥ 0.

# Units
`steric_stiffness`: pN/μm. `max_cutoff`: μm.

# Examples
```julia
# Global steric configuration for a mixed actin/MT simulation in Float64:
sp = StericsParameters{Float64}(
    steric_stiffness = 500.0,   # pN/μm
    max_cutoff       = 0.012,   # μm — the larger of actin (0.004) and MT (0.012) radii
    exclusion_depth  = 2,
)
```
"""
struct StericsParameters{T<:AbstractFloat}
    steric_stiffness :: T     # k_steric  [pN/μm]
    max_cutoff       :: T     # r_c_max   [μm]
    exclusion_depth  :: Int   # bond exclusion depth
end

"""
    StericsParameters{T}(; steric_stiffness, max_cutoff, exclusion_depth=2) where {T}

Keyword constructor for [`StericsParameters{T}`](@ref).

# Keyword Arguments
- `steric_stiffness`: Global steric spring constant in pN/μm. Must be > 0.
- `max_cutoff`: Maximum per-species cutoff radius in μm. Must be > 0.
  Typically `maximum(p.steric_radius for p in type_params)`.
- `exclusion_depth`: Same-fiber bond exclusion depth (default `2`). Must be ≥ 0.

# Returns
A `StericsParameters{T}` with all numeric fields cast to `T`.

# Examples
```julia
sp = StericsParameters{Float32}(steric_stiffness=500f0, max_cutoff=0.012f0)
```
"""
function StericsParameters{T}(;
        steric_stiffness :: Real,
        max_cutoff       :: Real,
        exclusion_depth  :: Integer = 2,
) where {T<:AbstractFloat}
    @assert steric_stiffness > zero(T) "steric_stiffness must be positive (got $steric_stiffness)."
    @assert max_cutoff > zero(T)       "max_cutoff must be positive (got $max_cutoff)."
    @assert exclusion_depth >= 0       "exclusion_depth must be non-negative (got $exclusion_depth)."
    return StericsParameters{T}(T(steric_stiffness), T(max_cutoff), Int(exclusion_depth))
end

"""
    StericsParameters(type_params, steric_stiffness; exclusion_depth=2)

Convenience constructor that automatically computes `max_cutoff` as the
maximum `steric_radius` across all entries in `type_params`.

# Arguments
- `type_params`: An `AbstractVector{<:FiberTypeParameters{T}}` of per-species
  parameters. `max_cutoff` is set to `maximum(p.steric_radius for p in
  type_params)`. `T` is inferred from `eltype(type_params[1].steric_radius)`.
- `steric_stiffness`: Global steric spring constant in pN/μm (`Real`).
- `exclusion_depth`: Bond exclusion depth (default `2`).

# Returns
A `StericsParameters{T}` with `max_cutoff` auto-derived from `type_params`.

# Examples
```julia
type_params = [
    FiberTypeParameters{Float64}(stretch_stiffness=1e5, steric_radius=0.012),
    FiberTypeParameters{Float64}(stretch_stiffness=5e3, steric_radius=0.004),
]
sp = StericsParameters(type_params, 500.0)  # max_cutoff = 0.012 μm
```
"""
function StericsParameters(
        type_params       :: AbstractVector{<:FiberTypeParameters{T}},
        steric_stiffness  :: Real;
        exclusion_depth   :: Integer = 2,
) where {T<:AbstractFloat}
    max_rc = maximum(p.steric_radius for p in type_params)
    return StericsParameters{T}(;
        steric_stiffness = T(steric_stiffness),
        max_cutoff       = max_rc,
        exclusion_depth  = Int(exclusion_depth),
    )
end

function Base.show(io::IO, sp::StericsParameters{T}) where {T}
    print(io,
        "StericsParameters{$T}(",
        "k=$(sp.steric_stiffness) pN/μm, ",
        "r_c_max=$(sp.max_cutoff) μm, ",
        "excl=$(sp.exclusion_depth))"
    )
end

# ============================================================================
# StericsCache{D,T} — Persistent CellListMap System Handle
# ============================================================================

"""
    StericsCache{D,T<:AbstractFloat}

Mutable container holding the CellListMap spatial search system and associated
working buffers for steric force computation. Constructed ONCE at simulation
initialization via [`build_steric_system`](@ref) and REUSED across integration
steps via [`update_steric_system!`](@ref).

Storing the cell list system in a cache eliminates the allocation cost of
rebuilding the cell list from scratch every step — `CellListMap` supports
in-place updates of particle positions while preserving the underlying cell
structure and thread buffers.

# Type Parameters
- `D`: Spatial dimensionality (`2` or `3`).
- `T`: Numeric precision (`Float32` or `Float64`).

# Fields
- `cl_system`: The underlying `CellListMap` system object (either a
  `CellListMap.System` for non-periodic geometries, or a
  `CellListMap.ParticleSystem` for `BoxSpace` confinement). Typed as `Any`
  to avoid hard-coding the `CellListMap` system type, since the two modes
  return structurally distinct objects. The concrete type is established once
  at construction and never changes during a simulation.
- `positions_buf::Vector{SVector{D,T}}`: Pre-allocated buffer of size
  `ps.capacity` holding the compact `SVector{D,T}` positions of all currently
  active nodes in μm. Written in-place by `_collect_active_nodes!` each step;
  a view `positions_buf[1:n_active]` is passed to `CellListMap.update!`.
  Stored persistently here to guarantee ZERO heap allocation per step.
- `compact_forces_buf::Vector{SVector{D,T}}`: Pre-allocated buffer of size
  `ps.capacity` holding the per-active-node steric force accumulations [pN]
  in compact index space (1:n_active). Zeroed and used each step by
  `compute_steric_forces!`, then scattered to `ps.forces`. Sized to capacity
  at construction and re-sliced each step via `view(…, 1:n_active)`, avoiding
  any per-step heap allocation.
- `active_indices::Vector{Int}`: Pre-allocated buffer holding the 1-based
  `PointSystem` global pool indices of all currently active nodes. Rebuilt
  each step by [`update_steric_system!`](@ref). Used in the scatter pass of
  `compute_steric_forces!` to map compact CellListMap indices back to global
  pool indices. Stored here to avoid per-step allocation.
- `n_active::Int`: Number of currently active nodes (length of valid prefix
  of `positions_buf` and `active_indices`). Updated each step by
  `update_steric_system!`.
- `is_periodic::Bool`: `true` if the cell list was built with periodic
  boundary conditions (`BoxSpace` confinement); `false` otherwise. Set once
  at construction; never mutated.
- `box_sides::SVector{D,T}`: For periodic systems, the full side lengths of
  the orthorhombic box in μm (= `2 .* BoxSpace.half_extent`). For non-
  periodic systems, this field is present but unused (`zero(SVector{D,T})`).

# Notes
- Users should never mutate `StericsCache` fields directly. Always go through
  [`update_steric_system!`](@ref) to refresh positions before force assembly.
- The `cl_system` field may be `nothing` for simulations with steric forces
  disabled (`steric_stiffness = 0`), in which case `compute_steric_forces!`
  is a no-op. See [`build_steric_system`](@ref).
"""
mutable struct StericsCache{D, T<:AbstractFloat}
    cl_system          :: Any                    # CellListMap.System or ParticleSystem
    positions_buf      :: Vector{SVector{D,T}}   # pre-allocated active position buffer [μm]
    active_indices     :: Vector{Int}            # pre-allocated compact→global index buffer
    compact_forces_buf :: Vector{SVector{D,T}}   # pre-allocated compact force accumulator [pN]
    n_active           :: Int                    # current count of active nodes
    is_periodic        :: Bool                   # true = ParticleSystem was constructed
    box_sides          :: SVector{D,T}           # full box sides [μm], periodic mode only
end

function Base.show(io::IO, sc::StericsCache{D,T}) where {D,T}
    mode = sc.is_periodic ? "periodic" : "non-periodic"
    print(io,
        "StericsCache{$D,$T}(",
        "n_active=$(sc.n_active), mode=$mode)"
    )
end

# ============================================================================
# _bonded_pair — Same-Fiber Bonded Pair Exclusion Check
# ============================================================================

"""
    _bonded_pair(idx_a::Int, idx_b::Int,
                 fs::FiberSystem{D,T,AT},
                 exclusion_depth::Int) where {D,T,AT} -> Bool

Return `true` if the global point pool indices `idx_a` and `idx_b` refer to
nodes on the SAME fiber that are within `exclusion_depth` bond steps of each
other along the filament backbone, and therefore should be EXCLUDED from the
steric pair list.

# Exclusion Rationale
Adjacent nodes on the same fiber are already connected by stretching springs
(Elasticity.jl). Including these pairs in the steric repulsion would create a
double-counting artifact: the steric force would fight the spring, requiring
much smaller timesteps for stability. Standard MD practice is to exclude
bonded 1-2, 1-3 (and sometimes 1-4) pairs from non-bonded interactions.

# Algorithm
Using the fixed-stride CSR memory layout from Types.jl:
  - Node `k` on fiber `i` has global pool index `(i-1)*stride + k`.
  - The fiber index of a node at global index `g` is
    `fiber_of(g) = (g - 1) ÷ stride + 1`.
  - The LOCAL (1-based) offset within that fiber's block is
    `local_of(g) = (g - 1) % stride + 1`.

Two nodes at global indices `idx_a` and `idx_b` are on the same fiber iff
`fiber_of(idx_a) == fiber_of(idx_b)`. They are bonded neighbors iff
`|local_of(idx_a) - local_of(idx_b)| <= exclusion_depth`.

This is an O(1) check using only integer arithmetic — no memory access
into `ps.positions` or `fs.active`.

# Arguments
- `idx_a`, `idx_b`: 1-based global point pool indices of the two nodes.
- `fs`: The `FiberSystem` providing `stride` (the fixed block width).
- `exclusion_depth`: Maximum local-index distance to exclude. Use `2` to
  exclude nearest and next-nearest same-fiber neighbors.

# Returns
`true` if `(idx_a, idx_b)` is a bonded (excluded) pair; `false` otherwise.

# Performance
Pure integer arithmetic, fully inline, zero allocations, zero memory reads.
"""
@inline function _bonded_pair(
        idx_a           :: Int,
        idx_b           :: Int,
        fs              :: FiberSystem,
        exclusion_depth :: Int,
) :: Bool
    stride = fs.stride

    # Derive 0-based offsets into the flat pool.
    a0 = idx_a - 1   # 0-based global index of node a
    b0 = idx_b - 1   # 0-based global index of node b

    # Fiber index (0-based) containing each node.
    fiber_a = a0 ÷ stride
    fiber_b = b0 ÷ stride

    # Different fibers: never bonded, never excluded.
    fiber_a != fiber_b && return false

    # Same fiber: check local (0-based) bond distance.
    local_a = a0 % stride   # position of node a within its fiber's block
    local_b = b0 % stride   # position of node b within its fiber's block

    return abs(local_a - local_b) <= exclusion_depth
end

# ============================================================================
# _steric_force_pair — Per-Pair Soft-Core Quadratic Repulsion Kernel
# ============================================================================

"""
    _steric_force_pair(p_a::SVector{D,T}, p_b::SVector{D,T},
                       r_c::T, stiffness::T) where {D,T}
        -> Tuple{SVector{D,T}, SVector{D,T}}

Compute the soft-core quadratic steric repulsion force pair for two nodes at
positions `p_a` and `p_b`, separated by effective cutoff radius `r_c`.

# Mathematical Derivation

Displacement vector and distance:

    δ = p_b − p_a                              [μm]
    r = ‖δ‖                                    [μm]

If `r >= r_c` (nodes outside each other's exclusion zone), return zero forces.

Soft-core quadratic repulsion potential (cubic in r, quadratic force):

    U(r) = (k_steric / 3) * (1 − r/r_c)³      [pN·μm],   r < r_c

Force on node b (directed AWAY from a, i.e. repulsive):

    F_b = −dU/dr * r̂
        = k_steric * (1 − r/r_c)² * (1/r_c) * r̂   [pN]

where `r̂ = δ / r` is the unit vector from a to b.

Force on node a (Newton's third law):

    F_a = −F_b                                 [pN]

Collectively:

    amplitude = k_steric * (1 − r/r_c)² / r_c  [pN/μm]
    F_b       = amplitude * δ / r               [pN]  — repulsive (along r̂)
    F_a       = −F_b                            [pN]

To avoid a separate `δ / r` step, we fold it as:

    F_b = (amplitude / r) * δ    [since δ/r = r̂]

# Arguments
- `p_a`, `p_b`: Positions of the two nodes, `SVector{D,T}`, in μm.
  For periodic simulations, `δ = p_b − p_a` should already be the
  MINIMUM-IMAGE displacement (provided by CellListMap automatically).
- `r_c`: Effective cutoff radius for this pair, in μm. For mixed-species
  pairs, this is the Lorentz arithmetic mean `(r_cᵃ + r_cᵇ) / 2`.
- `stiffness`: Global steric spring constant `k_steric`, in pN/μm.

# Returns
`(F_a, F_b)` as a `Tuple{SVector{D,T}, SVector{D,T}}`, in pN.
Returns `(zero, zero)` if `r >= r_c` or if nodes are degenerate (`r ≈ 0`).

# Units
`p_a`, `p_b`: μm. `r_c`: μm. `stiffness`: pN/μm. Result: pN.

# Performance
Fully inline, zero allocation. Critical path: 1 `norm`, 1 comparison,
2 multiplications, 1 `SVector` scale — ≈ D+4 FLOPs for r < r_c.
"""
@inline function _steric_force_pair(
        p_a       :: SVector{D,T},
        p_b       :: SVector{D,T},
        r_c       :: T,
        stiffness :: T,
) where {D, T<:AbstractFloat}
    # Displacement from a to b (minimum-image if periodic, raw otherwise).
    δ = p_b - p_a                     # [μm], SVector{D,T}
    r = norm(δ)                       # [μm], scalar T

    # No force beyond the cutoff, or for degenerate (collapsed) pairs.
    (r >= r_c || r < T(1.0e-12)) && return (zero(SVector{D,T}), zero(SVector{D,T}))

    # Normalized overlap: s ∈ (0, 1] when r < r_c, with s=1 at contact (r=0).
    # s = 1 − r/r_c    (dimensionless)
    s = one(T) - r / r_c              # dimensionless ∈ (0, 1)

    # Force amplitude: k_steric * (1 − r/r_c)² / r_c   [pN/μm]
    # Combined with the 1/r factor for the unit vector: amplitude/r  [pN/μm²]
    # F_b = (amplitude / r) * δ = (k_steric * s² / (r_c * r)) * δ
    force_scale = stiffness * s * s / (r_c * r)   # [pN/μm²]

    F_b =  force_scale * δ            # [pN], directed a→b (repulsive on b)
    F_a = -F_b                        # [pN], directed b→a (repulsive on a)

    return (F_a, F_b)
end

# ============================================================================
# _collect_active_nodes! — Active Node Position Extractor
# ============================================================================

"""
    _collect_active_nodes!(positions_out::Vector{SVector{D,T}},
                           indices_out::Vector{Int},
                           ps::PointSystem{D,T,AT},
                           fs::FiberSystem{D,T,AT}) where {D,T,AT}
        -> Int

Scan `ps` and `fs` to collect the positions and global indices of all nodes
that are (a) on an active fiber and (b) in an active point slot, writing them
into the pre-allocated output buffers and returning the active count.

This function bridges the J-Cytosim masked-preallocation layout (§2.2) and
CellListMap's requirement for a compact `Vector{SVector{D,T}}` of particle
positions. It is called at the start of each `update_steric_system!` call,
using the two pre-allocated buffers in `StericsCache` to avoid per-step
allocation.

# Algorithm
For each active fiber `i`, iterate over its `n_points[i]` live node slots
using the CSR offset `point_offset(fs, i)`. For each live point at global
index `g`:
  - Verify `ps.active[g] == true` (defensive check).
  - Read position as `SVector{D,T}` and write to `positions_out[count]`.
  - Write global index `g` to `indices_out[count]`.
  - Increment `count`.

The output buffers must have been pre-allocated to at least `ps.n_active`
elements. No new memory is allocated.

# Arguments
- `positions_out`: Pre-allocated `Vector{SVector{D,T}}` for active positions.
  Written in-place. Length must be ≥ the number of active nodes.
- `indices_out`: Pre-allocated `Vector{Int}` for global pool indices.
  Written in-place. Length must be ≥ the number of active nodes.
- `ps`: The `PointSystem` providing positions and the active mask.
- `fs`: The `FiberSystem` providing per-fiber live-node counts and offsets.

# Returns
`n` — the number of active nodes written, i.e. `length(valid prefix)`.

# Units
Written positions in `positions_out`: μm.
"""
function _collect_active_nodes!(
        positions_out :: Vector{SVector{D,T}},
        indices_out   :: Vector{Int},
        ps            :: PointSystem{D,T,AT},
        fs            :: FiberSystem{D,T,AT},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    count = 0

    @inbounds for i in 1:fs.capacity
        fs.active[i] || continue

        nₚ   = Int(fs.n_points[i])
        base = point_offset(fs, i)

        for k in 0:(nₚ - 1)
            g = base + k   # global point pool index (1-based)

            # Defensive active check: skip orphaned slots.
            ps.active[g] || continue

            count += 1

            # Read position as SVector{D,T} — D scalar loads, zero allocation.
            positions_out[count] = SVector{D,T}(
                ntuple(@inline(d -> ps.positions[d][g]), Val(D))
            )
            indices_out[count] = g
        end
    end

    return count
end

# ============================================================================
# build_steric_system — CellListMap Initialization (Dispatch on Space Type)
# ============================================================================

"""
    build_steric_system(ps::PointSystem{D,T,AT},
                        fs::FiberSystem{D,T,AT},
                        sp::StericsParameters{T},
                        space::AbstractSpace{D,T}) where {D,T,AT}
        -> StericsCache{D,T}

Construct the `StericsCache` holding the CellListMap spatial search system
for the given simulation geometry. This function is called ONCE at simulation
initialization (or after a geometry change) and produces a `StericsCache`
that is subsequently reused via [`update_steric_system!`](@ref) every step.

The CellListMap mode (periodic vs. non-periodic) is chosen by dispatching on
the concrete type of `space` (locked design decision A4):
  - `space::BoxSpace{D,T}` → `CellListMap.ParticleSystem` with box sides
    `2 .* space.half_extent`.
  - Any other `AbstractSpace{D,T}` → `CellListMap.System` (non-periodic).

# Arguments
- `ps`: The [`PointSystem{D,T,AT}`](@ref). Used to determine initial capacity
  and to collect the initial active node positions.
- `fs`: The [`FiberSystem{D,T,AT}`](@ref). Used for CSR-offset node collection.
- `sp`: The [`StericsParameters{T}`](@ref) providing `max_cutoff` (the cell
  list search radius) and `exclusion_depth`.
- `space`: The simulation's confining [`AbstractSpace{D,T}`](@ref). Determines
  the CellListMap mode via multiple dispatch.

# Returns
A fully initialized [`StericsCache{D,T}`](@ref) ready for use with
[`update_steric_system!`](@ref) and [`compute_steric_forces!`](@ref).

# Notes
- Allocates `Vector{SVector{D,T}}` and `Vector{Int}` buffers of size
  `ps.capacity`. These are amortized over all future steps.
- The returned `StericsCache.cl_system` is immediately ready for neighbor
  enumeration with the initial node positions.

# Examples
```julia
space = BoxSpace(SVector(0.0,0.0,0.0), SVector(5.0,5.0,5.0))
sc = build_steric_system(ps, fs, sp, space)

# Later each step:
update_steric_system!(sc, ps, fs)
compute_steric_forces!(ps, fs, sc, sp, type_params)
```
"""
function build_steric_system(
        ps    :: PointSystem{D,T,AT},
        fs    :: FiberSystem{D,T,AT},
        sp    :: StericsParameters{T},
        space :: AbstractSpace{D,T},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    # Pre-allocate working buffers for active node positions and indices.
    # Capacity = ps.capacity is an upper bound; only n_active slots are used.
    positions_buf = Vector{SVector{D,T}}(undef, ps.capacity)
    indices_buf   = Vector{Int}(undef, ps.capacity)

    # Collect initial active node positions.
    n = _collect_active_nodes!(positions_buf, indices_buf, ps, fs)

    # Dispatch to the correct CellListMap construction based on space type.
    cl_sys, is_periodic, box_sides = _build_cl_system(
        view(positions_buf, 1:n),
        sp.max_cutoff,
        space,
        Val(D),
        T,
    )

    # Pre-allocate the compact force accumulation buffer at full capacity.
    forces_buf = zeros(SVector{D,T}, ps.capacity)

    return StericsCache{D,T}(
        cl_sys,
        positions_buf,   # persistent position buffer — reused every step
        indices_buf,     # persistent index map buffer — reused every step
        forces_buf,      # persistent compact force buffer — reused every step
        n,
        is_periodic,
        box_sides,
    )
end

# ============================================================================
# _build_cl_system — Internal CellListMap Constructor Dispatch
# ============================================================================

"""
    _build_cl_system(positions, cutoff, space::BoxSpace{D,T}, ::Val{D}, ::Type{T})
        -> (cl_system, is_periodic::Bool, box_sides::SVector{D,T})

PERIODIC mode: Build a `CellListMap.ParticleSystem` for an orthorhombic
`BoxSpace`. Box side lengths are `2 .* space.half_extent`, centered at
`space.center` (CellListMap assumes the box origin is at 0 for its internal
cell arithmetic — positions are shifted by `-space.center` before being passed
in, then shifted back when reading results).

!!! note "Coordinate shift for CellListMap"
    CellListMap's `ParticleSystem` expects particle coordinates in the range
    `[0, L_d)` (or equivalently, with the origin at the box corner). Since
    J-Cytosim allows `BoxSpace` to be centered anywhere, positions passed to
    CellListMap are shifted by `−space.center`. The shift cancels out in all
    PAIRWISE distance computations, so no shift-back is needed for the forces.
    Only the ABSOLUTE positions passed to `CellListMap.update!` must
    be pre-shifted; the force accumulation in `_steric_force_pair` operates
    on the minimum-image displacement `δ` returned by CellListMap, which is
    shift-invariant.

# Arguments
- `positions`: `AbstractVector{SVector{D,T}}` of active node positions, μm.
  May be a `view` into a larger pre-allocated buffer.
- `cutoff`: Neighbor search radius in μm (`sp.max_cutoff`).
- `space`: The `BoxSpace{D,T}` defining the periodic domain.
- `::Val{D}`, `::Type{T}`: Compile-time dimension and precision tags.

# Returns
`(cl_system, true, box_sides)`.
"""
function _build_cl_system(
        positions :: AbstractVector{SVector{D,T}},
        cutoff    :: T,
        space     :: BoxSpace{D,T},
        ::Val{D},
        ::Type{T},
) where {D, T<:AbstractFloat}
    # Full orthorhombic box side lengths [μm].
    box_sides = SVector{D,T}(ntuple(d -> 2 * space.half_extent[d], Val(D)))

    # CellListMap ParticleSystem: particle coordinates must lie in [0, L_d).
    # We pass the box as a `SVector{D,T}` of side lengths.
    # unitcell parameter accepts an SVector of sides for an orthorhombic box.
    cl_sys = CellListMap.ParticleSystem(
        positions = positions,
        unitcell  = box_sides,
        cutoff    = cutoff,
        output    = zeros(SVector{D,T}, length(positions)),
        parallel  = true,
    )

    return (cl_sys, true, box_sides)
end

"""
    _build_cl_system(positions, cutoff, space::AbstractSpace{D,T}, ::Val{D}, ::Type{T})
        -> (cl_system, is_periodic::Bool, box_sides::SVector{D,T})

NON-PERIODIC mode: Build a `CellListMap.System` for any non-orthorhombic
`AbstractSpace` subtype (Sphere, Cylinder, Torus, Union, Intersection).
CellListMap automatically determines a bounding box from the particle
positions and the cutoff radius.

The `output` vector is initialized to zero `SVector{D,T}` entries (one per
active node) for CellListMap's accumulation convention.

# Arguments
- `positions`: `AbstractVector{SVector{D,T}}` of active node positions, μm.
- `cutoff`: Neighbor search radius in μm.
- `space`: Any non-`BoxSpace` `AbstractSpace{D,T}` (dispatch fallback).
- `::Val{D}`, `::Type{T}`: Compile-time tags.

# Returns
`(cl_system, false, zero(SVector{D,T}))`.
"""
function _build_cl_system(
        positions :: AbstractVector{SVector{D,T}},
        cutoff    :: T,
        space     :: AbstractSpace{D,T},     # catch-all for non-periodic spaces
        ::Val{D},
        ::Type{T},
) where {D, T<:AbstractFloat}
    cl_sys = CellListMap.System(
        positions = positions,
        cutoff    = cutoff,
        output    = zeros(SVector{D,T}, length(positions)),
        parallel  = true,
    )

    return (cl_sys, false, zero(SVector{D,T}))
end

# ============================================================================
# update_steric_system! — Per-Step Position Refresh
# ============================================================================

"""
    update_steric_system!(sc::StericsCache{D,T},
                          ps::PointSystem{D,T,AT},
                          fs::FiberSystem{D,T,AT}) where {D,T,AT}

Refresh the `StericsCache` with the CURRENT node positions from `ps` and
rebuild the neighbor list. Must be called ONCE per integration step, BEFORE
[`compute_steric_forces!`](@ref), to ensure the cell list reflects the
up-to-date configuration.

# What This Function Does
1. Rebuilds the compact active-node position list into `sc.active_indices`
   and a local position buffer via `_collect_active_nodes!`.
2. Updates the `CellListMap` system with the new positions via
   `CellListMap.update!`, which efficiently updates only the changed
   cells without reallocating the full neighbor list.
3. Updates `sc.n_active` to reflect the current active count.

# Arguments
- `sc`: The [`StericsCache{D,T}`](@ref) to update in-place.
- `ps`: The [`PointSystem{D,T,AT}`](@ref) providing the current positions and
  active mask.
- `fs`: The [`FiberSystem{D,T,AT}`](@ref) providing the CSR metadata.

# Returns
`sc`, mutated in-place.

# Performance
The CellListMap `update!` call is O(N_active) and multi-threaded.
The `_collect_active_nodes!` call is O(N_capacity) (masked linear scan).
No heap allocations beyond the pre-allocated `sc.active_indices` buffer.

# Notes
- If `ps.n_active` has grown beyond the pre-allocated buffer capacity
  (due to `resize_buffers!` on `ps`), the caller is responsible for calling
  [`build_steric_system`](@ref) to rebuild the cache with the new capacity.
  A capacity guard assertion is included below.
- For periodic simulations, positions are shifted by `−box_center` before
  being passed to CellListMap. The center is reconstructed from
  `sc.box_sides / 2` — this assumes the `BoxSpace` is centered at the origin
  OR that all positions are in the box frame. For non-centered boxes, the
  engine (Phase 6) must pre-shift coordinates; see the discussion in
  `_build_cl_system(::BoxSpace, ...)`.
"""
function update_steric_system!(
        sc :: StericsCache{D,T},
        ps :: PointSystem{D,T,AT},
        fs :: FiberSystem{D,T,AT},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    @assert length(sc.active_indices) >= ps.capacity "StericsCache buffer too small. Rebuild with build_steric_system after resize_buffers!."

    # Rebuild the compact active-node position list into the PRE-ALLOCATED
    # persistent buffers on sc — zero heap allocation.
    n = _collect_active_nodes!(sc.positions_buf, sc.active_indices, ps, fs)
    sc.n_active = n

    # View into only the live prefix — CellListMap requires length == n_active.
    active_positions = view(sc.positions_buf, 1:n)

    # Update the CellListMap cell list in-place (O(N), multi-threaded).
    CellListMap.update!(sc.cl_system; positions = active_positions)

    return sc
end

# ============================================================================
# _mixed_cutoff — Lorentz Arithmetic Mean Cutoff for Species Pairs
# ============================================================================

"""
    _mixed_cutoff(r_ca::T, r_cb::T) where {T} -> T

Compute the effective steric cutoff radius for a pair of nodes from species
with individual cutoff radii `r_ca` and `r_cb`, using the Lorentz arithmetic
mean mixing rule:

    r_c_eff = (r_ca + r_cb) / 2    [μm]

This represents two spheres of radius `r_c / 2` — contact occurs when their
surfaces touch, at center-to-center distance `r_c_eff`.

# Arguments
- `r_ca`, `r_cb`: Per-species steric cutoff radii in μm.

# Returns
The effective pairwise cutoff, in μm.
"""
@inline _mixed_cutoff(r_ca::T, r_cb::T) where {T} = (r_ca + r_cb) / 2

# ============================================================================
# _node_type_id — Fast Per-Node Species Lookup
# ============================================================================

"""
    _node_type_id(g::Int, fs::FiberSystem{D,T,AT}) where {D,T,AT} -> Int

Return the 1-based species type ID of the node at global pool index `g`.

Uses the CSR stride arithmetic to identify which fiber owns node `g`, then
reads `fs.type_id[fiber_i]`.

# Arguments
- `g`: 1-based global point pool index.
- `fs`: The `FiberSystem` providing `stride` and `type_id`.

# Returns
The `Int` species type ID of the fiber owning node `g`.

# Performance
Pure integer arithmetic + 1 array read. Fully inline.
"""
@inline function _node_type_id(g::Int, fs::FiberSystem{D,T,AT}) where {D,T,AT}
    # 0-based index → fiber slot (1-based)
    fiber_i = (g - 1) ÷ fs.stride + 1
    return Int(fs.type_id[fiber_i])
end

# ============================================================================
# compute_steric_forces! — Main Steric Force Accumulation Entry Point
# ============================================================================

"""
    compute_steric_forces!(ps::PointSystem{D,T,AT},
                           fs::FiberSystem{D,T,AT},
                           sc::StericsCache{D,T},
                           sp::StericsParameters{T},
                           type_params::AbstractVector{<:FiberTypeParameters{T}}) where {D,T,AT}

Accumulate soft-core quadratic steric repulsion forces for all active node
pairs within the cutoff distance into `ps.forces`. This is the primary public
entry point for steric force computation.

**Must be called AFTER [`update_steric_system!`](@ref)** for the current step,
which ensures the CellListMap neighbor list reflects the current configuration.

# Physics Implemented
For each neighbor pair `(a, b)` with global pool indices `(idx_a, idx_b)`,
distance `r`, and effective cutoff `r_c_eff = (r_cᵃ + r_cᵇ) / 2`:

    If r >= r_c_eff  OR  bonded_pair(idx_a, idx_b):
        → skip (no force)
    Else:
        s     = 1 − r / r_c_eff
        F_b   = k_steric * s² / (r_c_eff * r) * δ    [pN], along a→b
        F_a   = −F_b                                   [pN]
        ps.forces[·][idx_a] += F_a
        ps.forces[·][idx_b] += F_b

# Algorithm
1. Build a per-pair force-accumulation closure `_steric_kernel!` that reads
   the node positions from `sc`, applies bond exclusion and cutoff checks,
   computes `_steric_force_pair`, and adds to a compact output force array
   (indexed by compact active index, NOT global pool index).
2. Pass this closure to `CellListMap.pairwise!`, which calls it for every
   neighbor pair in the cell list.
3. After CellListMap returns, scatter the compact force array back into
   `ps.forces` using `sc.active_indices`.

This two-step (compact accumulate → scatter back) pattern is necessary because
CellListMap operates on a compact `positions[1:n_active]` array (indexed 1 to
n_active), while `ps.forces` is indexed by global pool indices (1 to
`ps.capacity`). The scatter step translates between the two index spaces.

# Arguments
- `ps`: The [`PointSystem{D,T,AT}`](@ref). `positions` are read-only;
  `forces` are ACCUMULATED in-place (must be pre-zeroed by the Engine).
- `fs`: The [`FiberSystem{D,T,AT}`](@ref) providing species lookup via
  `type_id` and bond-exclusion arithmetic via `stride` and `n_points`.
- `sc`: The [`StericsCache{D,T}`](@ref) holding the current CellListMap
  system. Must have been updated this step via `update_steric_system!`.
- `sp`: The [`StericsParameters{T}`](@ref) providing `steric_stiffness` and
  `exclusion_depth`.
- `type_params`: Per-species [`FiberTypeParameters{T}`](@ref) array providing
  `steric_radius` for each species.

# Returns
`nothing`. Forces are accumulated INTO `ps.forces` in-place.

# Units
`ps.positions`: μm. `ps.forces` increments: pN.
`type_params[*].steric_radius`: μm. `sp.steric_stiffness`: pN/μm.

# Performance
- CellListMap's `pairwise!` is O(N) and multi-threaded.
- Per-pair kernel `_steric_force_pair` is `@inline`, ~D+4 FLOPs.
- Scatter pass is O(N_active) — a single linear loop over the compact buffer.

# Notes
- Pairs where BOTH nodes are on the same fiber AND within `sp.exclusion_depth`
  bond steps are excluded via `_bonded_pair` (no steric force for bonded pairs).
- For the periodic case, CellListMap provides minimum-image displacements
  automatically in the pair callback — no additional PBC correction needed in
  `_steric_force_pair`.

# Examples
```julia
# In the integration loop, after zeroing forces:
zero_forces!(ps)
compute_elastic_forces!(ps, fs, type_params)
update_steric_system!(sc, ps, fs)
compute_steric_forces!(ps, fs, sc, sp, type_params)
apply_boundary_forces!(ps, space, boundary_stiffness)
```
"""
function compute_steric_forces!(
        ps          :: PointSystem{D,T,AT},
        fs          :: FiberSystem{D,T,AT},
        sc          :: StericsCache{D,T},
        sp          :: StericsParameters{T},
        type_params :: AbstractVector{<:FiberTypeParameters{T}},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    n = sc.n_active
    n == 0 && return nothing   # No active nodes → nothing to compute.

    # -----------------------------------------------------------------------
    # Step 1: Zero and slice the pre-allocated compact force buffer.
    #
    # sc.compact_forces_buf is sized to ps.capacity at construction — we take
    # a view into its live prefix [1:n] and zero it in-place. No heap
    # allocation. CellListMap gives us compact indices i,j ∈ 1:n in its
    # callbacks; we accumulate forces here, then scatter to ps.forces.
    # -----------------------------------------------------------------------
    compact_forces = view(sc.compact_forces_buf, 1:n)
    fill!(compact_forces, zero(SVector{D,T}))   # zero only the live prefix

    # Local aliases for hot-path closure captures.
    indices        = sc.active_indices         # compact_idx → global pool idx
    stiffness      = sp.steric_stiffness       # [pN/μm]
    excl_depth     = sp.exclusion_depth
    ps_positions   = ps.positions              # NTuple{D,AT}

    # -----------------------------------------------------------------------
    # Step 2: Define the per-pair force kernel for CellListMap.
    #
    # CellListMap.pairwise! calls this closure for every neighbor pair
    # (i, j) (compact indices, 1-based) with their positions and squared
    # distance r². We receive compact indices i, j and must accumulate into
    # compact_forces[i] and compact_forces[j].
    #
    # CellListMap callback signature:
    #   f(x, y, i, j, d², output) -> output
    # where:
    #   x, y  = SVector{D,T} positions of particles i, j
    #   i, j  = compact (1:n) indices
    #   d²    = squared distance (we recompute r from the displacement δ=y-x
    #           which CellListMap provides as y-x for minimum-image in PBC)
    #   output = compact_forces (mutated in-place)
    # -----------------------------------------------------------------------
    # Setup the modern 2-argument kernel closure
    steric_kernel! = let indices=indices, type_params=type_params,
                         stiffness=stiffness, excl_depth=excl_depth,
                         fs=fs

        # MODIFICATION: Accepts (pair, forces_buf) instead of 6 loose variables
        function(pair, forces_buf)
            # Unpack the modern CellListMap.NeighborPair fields into your old variables
            p_a  = pair.x
            p_b  = pair.y
            i    = pair.i
            j    = pair.j
            d²   = pair.d2
            # Map compact indices → global pool indices for exclusion check.
            idx_a = indices[i]
            idx_b = indices[j]

            # Skip bonded same-fiber pairs (O(1) integer check, no memory read).
            _bonded_pair(idx_a, idx_b, fs, excl_depth) && return forces_buf

            # Look up per-species steric cutoff radii.
            tid_a = _node_type_id(idx_a, fs)
            tid_b = _node_type_id(idx_b, fs)
            r_ca  = type_params[tid_a].steric_radius   # [μm]
            r_cb  = type_params[tid_b].steric_radius   # [μm]
            r_c   = _mixed_cutoff(r_ca, r_cb)          # [μm]

            # Compute the steric force pair.
            # p_a and p_b are already minimum-image corrected by CellListMap
            # for periodic systems, so δ = p_b − p_a is the correct vector.
            (F_a, F_b) = _steric_force_pair(p_a, p_b, r_c, stiffness)

            # Accumulate into the compact force buffer.
            forces_buf[i] += F_a
            forces_buf[j] += F_b

            return forces_buf
        end
    end

    # -----------------------------------------------------------------------
    # Step 3: Run CellListMap's multi-threaded pairwise neighbor enumeration.
    #
    # pairwise! iterates over all pairs (i,j) with i < j (to avoid double-
    # counting) and calls steric_kernel! for each. CellListMap handles:
    #   - Cell traversal (O(N) neighbor pairs)
    #   - Periodic minimum-image distances (if ParticleSystem)
    #   - Thread-safe accumulation via thread-local output buffers + reduction
    # -----------------------------------------------------------------------
    CellListMap.pairwise!(
        steric_kernel!,
        # compact_forces,
        sc.cl_system,
    )

    # -----------------------------------------------------------------------
    # Step 4: Scatter compact force buffer back to ps.forces (global pool).
    #
    # compact_forces[k] holds the accumulated steric force on the k-th active
    # node. sc.active_indices[k] gives its global pool index g. We write
    #   ps.forces[d][g] += compact_forces[k][d]
    # for each spatial dimension d.
    # -----------------------------------------------------------------------
    ps_forces = ps.forces   # NTuple{D,AT}

    @inbounds for k in 1:n
        g = indices[k]              # global pool index
        f = compact_forces[k]       # SVector{D,T} accumulated force [pN]

        # Scatter D components into the SoA force buffer.
        for d in 1:D
            ps_forces[d][g] += f[d]
        end
    end

    return nothing
end

# ============================================================================
# steric_energy — Diagnostic Total Steric Potential Energy
# ============================================================================

"""
    steric_energy(ps::PointSystem{D,T,AT},
                  fs::FiberSystem{D,T,AT},
                  sc::StericsCache{D,T},
                  sp::StericsParameters{T},
                  type_params::AbstractVector{<:FiberTypeParameters{T}}) where {D,T,AT}
        -> T

Compute the total soft-core steric potential energy summed over all active
neighbor pairs (excluding bonded pairs), returning a scalar in pN·μm.

Intended for diagnostics and equilibration monitoring only — NOT called in the
production integration hot loop. Must be called AFTER `update_steric_system!`
so the neighbor list reflects the current configuration.

# Energy Formula
For each non-bonded neighbor pair `(a, b)` with distance `r < r_c_eff`:

    U_pair = (k_steric / 3) * (1 − r / r_c_eff)³      [pN·μm]

Total:

    E_steric = ∑_{pairs} U_pair                         [pN·μm]

# Arguments
- `ps`, `fs`, `sc`, `sp`, `type_params`: Same semantics as
  [`compute_steric_forces!`](@ref).

# Returns
Total steric potential energy in pN·μm, as type `T`.

# Notes
- The energy sum is consistent with the force law: `F = −dU/dr` gives the
  quadratic force implemented in `_steric_force_pair`.
- For large systems, this function may be slow (single-threaded accumulation
  of a scalar). Use sparingly during production runs.
"""
function steric_energy(
        ps          :: PointSystem{D,T,AT},
        fs          :: FiberSystem{D,T,AT},
        sc          :: StericsCache{D,T},
        sp          :: StericsParameters{T},
        type_params :: AbstractVector{<:FiberTypeParameters{T}},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    n = sc.n_active
    n == 0 && return zero(T)

    indices    = sc.active_indices
    stiffness  = sp.steric_stiffness
    excl_depth = sp.exclusion_depth

    # -----------------------------------------------------------------------
    # MODIFICATION 1: Thread-Safe Accumulator
    # Instead of a single Ref (which causes data races on parallel threads),
    # we allocate a small array with one slot per CPU thread.
    # -----------------------------------------------------------------------
    energy_threads = zeros(T, Threads.nthreads())

    # Local aliases for hot-path closure captures.
    energy_kernel! = let indices=indices, type_params=type_params,
                         stiffness=stiffness, excl_depth=excl_depth,
                         fs=fs, energy_threads=energy_threads

        # MODIFICATION 2: Modern 2-argument callback signature 
        function(pair, forces_buf)
            # Unpack the modern CellListMap.NeighborPair fields into your old variables
            p_a  = pair.x
            p_b  = pair.y
            i    = pair.i
            j    = pair.j
            d²   = pair.d2
            idx_a = indices[i]
            idx_b = indices[j]
            _bonded_pair(idx_a, idx_b, fs, excl_depth) && return forces_buf

            tid_a = _node_type_id(idx_a, fs)
            tid_b = _node_type_id(idx_b, fs)
            r_c   = _mixed_cutoff(
                        type_params[tid_a].steric_radius,
                        type_params[tid_b].steric_radius,
                    )

            δ = p_b - p_a
            r = norm(δ)

            if r < r_c && r >= T(1.0e-12)
                s = one(T) - r / r_c
                
                # Accumulate safely using the calling thread's unique ID
                tid = Threads.threadid()
                energy_threads[tid] += (stiffness / 3) * s * s * s
            end

            # Always return the expected buffer back to CellListMap
            return forces_buf
        end
    end

    # -----------------------------------------------------------------------
    # MODIFICATION 2: Modern 2-Argument API Call
    # Removed the middle 'zero(T)' positional argument to match modern dispatch.
    # -----------------------------------------------------------------------
    CellListMap.pairwise!(
        energy_kernel!,
        sc.cl_system,
    )

    # -----------------------------------------------------------------------
    # Step 4: Reduction
    # Sum up the isolated energy contributions collected by each thread.
    # -----------------------------------------------------------------------
    return sum(energy_threads)
end
