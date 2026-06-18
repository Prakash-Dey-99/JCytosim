#=
================================================================================
 Mechanics/Elasticity.jl  —  J-Cytosim Elastic Force Computation
================================================================================

 MODULE PURPOSE
 --------------
 This file implements the internal mechanical (elastic) force calculations for
 semi-flexible polymer filaments (actin, microtubules, intermediate filaments)
 within the J-Cytosim engine. It implements the "Force Field Assembly" stage
 of the Integrated Simulation Loop (Blueprint §8, Step 3), specifically the
 bending and stretching contributions.

 This module has a STRICT, SINGLE RESPONSIBILITY:
   → Accept fiber/point system data structures.
   → Compute and ACCUMULATE raw elastic force vectors into `ps.forces`.
   → Return nothing else.

 It has ZERO knowledge of:
   → Global matrix assembly (deferred to Phase 5, Mechanics/Solvers.jl).
   → Stochastic kinetics, binding states, or active processes.
   → Steric/excluded-volume repulsions (handled in Mechanics/Sterics.jl).
   → Boundary conditions (handled in Geometry/Spaces.jl).


 BIOPHYSICAL MODELS IMPLEMENTED
 --------------------------------
 Two distinct energy potentials are computed, corresponding to the two physical
 resistance mechanisms of a worm-like chain (WLC) polymer:

 1. STRETCHING ELASTICITY (Hookean, §4.2, "Bead-Spring Solver" mode)
    ------------------------------------------------------------------
    Models the energetic cost of extending or compressing a segment away from
    its equilibrium rest length `h` (stored as `fs.rest_length[i]`, in μm).
    For adjacent node pair (a, b) along fiber `i`, the segment vector is:

        δ = p_b - p_a                            [μm]
        l = ‖δ‖                                  [μm, current length]
        h = fs.rest_length[fiber_idx]            [μm, equilibrium length]

    Hookean stretching energy:

        U_stretch = (k_s / 2) * (l - h)²        [pN·μm]

    The resulting force on node `b` (directed along the bond) is:

        F_stretch = k_s * (l - h) * (δ / l)     [pN]

    The equal-and-opposite force `−F_stretch` is added to node `a` (Newton's
    third law). The stretching stiffness `k_s` (pN/μm) is stored as
    `fs.rest_length` is NOT the stiffness — the per-fiber stiffness is passed
    via the `FiberTypeParameters` struct defined in this file.

    SINGULARITY GUARD: When `l < EPS_LENGTH`, nodes are degenerate (fully
    collapsed). We skip the force calculation to avoid dividing by zero.

 2. BENDING ELASTICITY (Curvature-based, Cytosim-canonical discretization)
    -----------------------------------------------------------------------
    Models the energetic cost of curvature along the filament backbone.
    Per the locked design decision (A1 / Option 2), we use the discrete
    curvature form normalized by the segment rest length `h`:

        E_bend = (κ / 2h) * ∑ᵢ ‖t_{i+1} − tᵢ‖²    [pN·μm]

    where:
        κ  = fs.rigidity[fiber_idx]   [pN·μm²] — bending rigidity
        h  = fs.rest_length[fiber_idx] [μm]    — segment rest length
        tᵢ = (p_{i+1} − pᵢ)          [μm]    — UNnormalized tangent vector

    NOTE: We work with UNNORMALIZED tangent differences. This is the correct
    Cytosim discretization: the curvature energy is proportional to the
    squared chord-length of successive tangent vectors (which equals the
    squared length of the second finite-difference of positions when segments
    are at rest length). This avoids a `norm(t)` division and a corresponding
    branch/singularity in the hot loop.

    For three consecutive nodes A (index j-1), B (index j), C (index j+1):

        t_prev = B − A                                [μm]
        t_next = C − B                                [μm]
        Δt     = t_next − t_prev = C − 2B + A        [μm]

    The force on node B from bending about that triplet:

        F_B = −(κ / h) * (−2Δt)    = +(2κ/h) * Δt  [pN]

    The equal-and-opposite reactions on the flanking nodes:

        F_A = −(κ / h) * (−Δt)     = +(κ/h) * (−Δt) = −(κ/h) * Δt  [pN]
        F_C = −(κ / h) * (  Δt)    = −(κ/h) * Δt                     [pN]

    DERIVATION NOTE: The force on each node `k` is −∂E/∂r_k. Expanding:
        ∂E/∂r_B = (κ/h) * 2 * Δt * ∂(Δt)/∂r_B = (κ/h) * 2Δt * (−2)
        ∂E/∂r_A = (κ/h) * 2 * Δt * ∂(Δt)/∂r_A = (κ/h) * 2Δt * ( 1)
        ∂E/∂r_C = (κ/h) * 2 * Δt * ∂(Δt)/∂r_C = (κ/h) * 2Δt * ( 1)
    Hence:
        F_B =  (2κ/h) * Δt
        F_A = −(κ/h) * Δt
        F_C = −(κ/h) * Δt


 MEMORY ARCHITECTURE COMPLIANCE
 --------------------------------
 This module is fully compliant with the J-Cytosim SoA (Struct-of-Arrays)
 memory contract defined in Common/Types.jl (§2.1):

 • All forces are READ from and WRITTEN to `ps.forces::NTuple{D,AT}`, the
   DEDICATED FORCE BUFFER in `PointSystem`. Forces are ACCUMULATED
   (+=, not =), so the caller is responsible for zeroing `ps.forces` before
   the first force accumulation call each timestep (per Blueprint §8, Step 3
   and locked design decision B2).

 • Point positions are READ from `ps.positions::NTuple{D,AT}`.

 • Per-fiber parameters (κ, h) are READ from `fs.rigidity` and
   `fs.rest_length` in `FiberSystem`.

 • Activity filtering is performed via `ps.active` (point level) and
   `fs.active` (fiber level), consistent with the Masked Pre-allocation
   architecture (§2.2).

 • Fiber–point indexing uses `point_offset(fs, i)` and `fs.n_points[i]`,
   the canonical CSR-style pool access pattern (B1).


 ZERO-ALLOCATION HOT PATH DESIGN
 ---------------------------------
 The inner force loops are designed for ZERO heap allocations on every call:

 • We extract D-component position tuples as `SVector{D,T}` (stack-allocated
   via StaticArrays.jl). `SVector` arithmetic (`+`, `-`, `*`, `norm`) is
   inlined by the compiler into register-level SIMD instructions.

 • No intermediate `Array` or `Vector` is created inside the hot loop.

 • `@inbounds` is used where index safety is guaranteed by the CSR offset
   arithmetic (all indices are within `1:ps.capacity`).

 • `@inline` is used for per-triplet/per-pair kernels so the compiler can
   fuse stretching and bending passes into a single loop if called together.


 {D, T, AT} PARAMETRIZATION
 ----------------------------
 Every function and struct in this file is fully parametric in:
   D  :: Int            — Spatial dimension (2 or 3); compiler-specialized.
   T  :: AbstractFloat  — Numeric precision (Float32 or Float64).
   AT :: AbstractVector{T} — Memory backend (CPU Vector or GPU CuArray).

 The mathematical source code is IDENTICAL for 2D and 3D, and for Float32
 and Float64. The compiler generates separate, fully-specialized native code
 paths for each `{D,T}` combination without runtime branching.


 GPU VECTORIZATION ROADMAP (Phase 6)
 -------------------------------------
 The reference CPU implementations in `compute_elastic_forces!` and
 `compute_bending_forces!` (serial loops over fiber slots) establish the
 per-fiber and per-node mathematics that `Core/Kernels.jl` (Phase 6) will
 lift into `KernelAbstractions.@kernel` implementations:

 • The outer loop over fiber indices `i` becomes the KA work-item index.
 • Each kernel item reads its fiber's CSR block (`point_offset`, `n_points`),
   loops over segments/triplets in its assigned fiber, and atomically adds
   to `ps.forces` (or writes to a per-thread buffer for reduction).
 • The per-triplet `_bending_force_triplet` and per-pair
   `_stretch_force_pair` kernels are @inline and hardware-agnostic by
   design — they operate purely on `SVector{D,T}` register values.

================================================================================
=#

using StaticArrays
using LinearAlgebra

# ============================================================================
# FiberTypeParameters{T} — Per-Species Elastic Constants
# ============================================================================

"""
    FiberTypeParameters{T<:AbstractFloat}

Immutable container holding the elastic mechanical constants for a single
species of semi-flexible polymer filament (e.g. actin or microtubule).

A `FiberTypeParameters` instance is constructed once per filament species
and passed into elastic force routines. It avoids per-node branching: all
fibers of the same species share identical elastic constants, so the solver
reads these from a small, register-friendly struct rather than dereferencing
per-fiber arrays inside the inner loop.

# Type Parameters
- `T`: Numeric precision (`Float32` or `Float64`), matching the `T` used in
  the corresponding `PointSystem{D,T,AT}` and `FiberSystem{D,T,AT}`.

# Fields
- `stretch_stiffness::T`: Hookean stretching spring constant `k_s`, in
  pN/μm. Controls the energetic cost of extending or compressing a segment
  away from its rest length. Typical values: actin ≈ 1e3–1e4 pN/μm (very
  stiff); microtubules ≈ 1e5 pN/μm. In the Constraint-Implicit solver
  (Phase 5), this value is set very large (→ ∞) to approximate true
  inextensibility; in the Bead-Spring solver it is set to a finite value
  that balances stiffness realism against integration timestep stability.
- `steric_radius::T`: Per-species excluded-volume radius `r_c`, in μm.
  This field is defined here (per locked design decision A3 / D1) so that
  actin and microtubules can carry DISTINCT steric exclusion zones without
  a runtime lookup. This value is READ by `Mechanics/Sterics.jl` during
  the steric force assembly pass; it is not used by any function in this
  file.

# Units
`stretch_stiffness`: pN/μm. `steric_radius`: μm.

# Examples
```julia
# Parameters for a microtubule-like fiber in Float64:
mt_params = FiberTypeParameters{Float64}(
    stretch_stiffness = 1.0e5,   # pN/μm — near-inextensible
    steric_radius     = 0.012,   # μm (≈ 12 nm outer diameter)
)

# Parameters for an actin-like fiber in Float32:
actin_params = FiberTypeParameters{Float32}(
    stretch_stiffness = 5.0e3f0,   # pN/μm
    steric_radius     = 0.004f0,   # μm (≈ 4 nm outer diameter)
)
```
"""
struct FiberTypeParameters{T<:AbstractFloat}
    stretch_stiffness :: T   # k_s  [pN/μm]  — Hookean stretching spring constant
    steric_radius     :: T   # r_c  [μm]     — Excluded-volume cutoff radius (used by Sterics.jl)
end

"""
    FiberTypeParameters{T}(; stretch_stiffness, steric_radius) where {T<:AbstractFloat}

Keyword constructor for [`FiberTypeParameters{T}`](@ref).

# Keyword Arguments
- `stretch_stiffness`: Hookean stretching constant `k_s` in pN/μm.
  No default — this is a physically meaningful parameter that should always
  be set explicitly for each fiber species.
- `steric_radius`: Excluded-volume cutoff radius `r_c` in μm.
  No default — species-specific geometry must be set explicitly.

# Returns
A `FiberTypeParameters{T}` with both fields converted to type `T`.

# Examples
```julia
p = FiberTypeParameters{Float64}(stretch_stiffness=1e4, steric_radius=0.006)
```
"""
function FiberTypeParameters{T}(;
        stretch_stiffness :: Real,
        steric_radius     :: Real,
) where {T<:AbstractFloat}
    return FiberTypeParameters{T}(T(stretch_stiffness), T(steric_radius))
end

function Base.show(io::IO, p::FiberTypeParameters{T}) where {T}
    print(io,
        "FiberTypeParameters{$T}(",
        "k_s=$(p.stretch_stiffness) pN/μm, ",
        "r_c=$(p.steric_radius) μm)"
    )
end

# ============================================================================
# EPS_LENGTH — Degenerate Segment Guard
# ============================================================================

#=
 A small positive threshold (μm) used to detect degenerate (zero-length)
 segments before computing the unit tangent vector `t̂ = δ / ‖δ‖`.
 If `‖δ‖ < EPS_LENGTH`, the two nodes have numerically collapsed and the
 force is skipped. The value 1e-12 μm ≈ 1 fm is far below any physically
 meaningful filament segment length (typically 0.01–0.5 μm), so false
 skips never occur in practice. The value is defined as a T-agnostic
 constant and cast to the working precision at call sites.
=#
const EPS_LENGTH = 1.0e-12   # [μm] — collapsed-segment guard

# ============================================================================
# _read_point — Zero-Allocation SoA Position Extractor
# ============================================================================

"""
    _read_point(positions::NTuple{D,AT}, i::Int) where {D, T, AT<:AbstractVector{T}}
        -> SVector{D,T}

Extract the position of the point at 1-based index `i` from the SoA
`positions` tuple as a stack-allocated `SVector{D,T}`.

This is the canonical hot-path read pattern for SoA coordinate data in
J-Cytosim. The `ntuple` call unrolls at compile time for known `D`, so the
compiler generates `D` independent scalar loads rather than a runtime loop,
enabling direct register allocation of the returned `SVector`.

# Arguments
- `positions`: The `NTuple{D,AT}` position buffer from a `PointSystem{D,T,AT}`.
- `i`: The 1-based index of the point to read.

# Returns
A `SVector{D,T}` containing coordinates `(x₁, x₂, …, x_D)` of point `i`,
in μm.

# Performance
Zero heap allocations. The `@inbounds` annotation is justified because all
call sites in this file compute `i` from `point_offset(fs, j) + k` arithmetic
that is bounded by `1:ps.capacity` by construction of the CSR pool.
"""
@inline function _read_point(positions::NTuple{D,AT}, i::Int) where {D, T, AT<:AbstractVector{T}}
    # Unroll D scalar loads at compile time → D register values → SVector on stack.
    return SVector{D,T}(ntuple(@inline(d -> @inbounds(positions[d][i])), Val(D)))
end

# ============================================================================
# _accum_force! — Zero-Allocation SoA Force Accumulator
# ============================================================================

"""
    _accum_force!(forces::NTuple{D,AT}, i::Int, f::SVector{D,T}) where {D, T, AT<:AbstractVector{T}}

Accumulate the force vector `f` (pN) into the SoA force buffer `forces` at
the 1-based index `i`. Performs `D` independent scalar additions, one per
spatial component.

This is the canonical write-back pattern for force accumulation in J-Cytosim,
consistent with the isolated force buffer strategy (locked design decision B2):
forces are ADDED (`+=`) into the pre-zeroed `ps.forces` buffer, never directly
written to position arrays.

# Arguments
- `forces`: The `NTuple{D,AT}` force buffer from a `PointSystem{D,T,AT}`.
- `i`: The 1-based index of the point to accumulate into.
- `f`: The `SVector{D,T}` force contribution to add, in pN.

# Performance
Zero heap allocations. `@inbounds` is safe for the same CSR-offset reasons
as [`_read_point`](@ref).
"""
@inline function _accum_force!(forces::NTuple{D,AT}, i::Int, f::SVector{D,T}) where {D, T, AT<:AbstractVector{T}}
    # Unroll D scalar stores at compile time.
    @inbounds for d in 1:D
        forces[d][i] += f[d]
    end
    return nothing
end

# ============================================================================
# _stretch_force_pair — Per-Segment Hookean Stretching Force
# ============================================================================

"""
    _stretch_force_pair(p_a::SVector{D,T}, p_b::SVector{D,T},
                        rest_length::T, stretch_stiffness::T) where {D,T}
        -> Tuple{SVector{D,T}, SVector{D,T}}

Compute the Hookean stretching force pair for a single filament segment
connecting node `a` (position `p_a`) to node `b` (position `p_b`).

# Mathematical Derivation
The segment displacement vector and its norm:

    δ = p_b − p_a                             [μm]
    l = ‖δ‖                                   [μm]

The Hookean stretching energy and its gradient:

    U_stretch = (k_s / 2) * (l − h)²         [pN·μm]

The restoring force on node `b` (pulling toward rest length along δ):

    F_b = k_s * (l − h) * (δ / l)            [pN]

By Newton's third law, the reaction on node `a`:

    F_a = −F_b                                [pN]

# Arguments
- `p_a`: Position of the first (proximal) node of the segment, `SVector{D,T}`
  in μm.
- `p_b`: Position of the second (distal) node of the segment, `SVector{D,T}`
  in μm.
- `rest_length`: Equilibrium segment length `h` (μm), from
  `fs.rest_length[fiber_idx]`.
- `stretch_stiffness`: Hookean spring constant `k_s` (pN/μm), from
  `FiberTypeParameters.stretch_stiffness`.

# Returns
A `Tuple{SVector{D,T}, SVector{D,T}}` of `(F_a, F_b)` in pN.
Returns `(zero, zero)` if `l < EPS_LENGTH` to avoid division by zero when
nodes are degenerate.

# Units
`p_a`, `p_b`: μm. `rest_length`: μm. `stretch_stiffness`: pN/μm.
Result: pN.

# Performance
Fully inline, zero allocation. All arithmetic operates on `SVector` register
values and is SIMD-vectorizable by the compiler.
"""
@inline function _stretch_force_pair(
        p_a              :: SVector{D,T},
        p_b              :: SVector{D,T},
        rest_length      :: T,
        stretch_stiffness :: T,
) where {D, T<:AbstractFloat}
    # Segment displacement vector δ = p_b − p_a
    δ = p_b - p_a                           # [μm], SVector{D,T}

    # Current segment length l = ‖δ‖
    l = norm(δ)                             # [μm], scalar T

    # Guard: skip degenerate (collapsed) segments to avoid 0/0 below.
    l < T(EPS_LENGTH) && return (zero(SVector{D,T}), zero(SVector{D,T}))

    # Extension beyond rest length: positive = stretched, negative = compressed.
    extension = l - rest_length             # [μm], scalar T

    # Force magnitude: F = k_s * (l - h)   [pN]
    # Force direction: unit tangent along δ, pointing from a toward b.
    # F_b = k_s * (l - h) * (δ / l) = (k_s * extension / l) * δ
    force_scale = stretch_stiffness * extension / l   # [pN/μm], scalar

    # F_b: force on distal node (pushed/pulled along bond direction)
    F_b =  force_scale * δ                 # [pN], SVector{D,T}
    # F_a = −F_b: Newton's third law, equal and opposite on proximal node.
    F_a = -F_b                             # [pN], SVector{D,T}

    return (F_a, F_b)
end

# ============================================================================
# _bending_force_triplet — Per-Triplet Discrete Curvature Bending Force
# ============================================================================

"""
    _bending_force_triplet(p_A::SVector{D,T}, p_B::SVector{D,T}, p_C::SVector{D,T},
                           rigidity::T, inv_h::T) where {D,T}
        -> Tuple{SVector{D,T}, SVector{D,T}, SVector{D,T}}

Compute the discrete curvature bending force for a consecutive triplet of
fiber nodes (A, B, C), using the Cytosim-canonical curvature discretization
(locked design decision A1 / Blueprint §4.2).

# Mathematical Derivation

The bending energy for this triplet, normalized by segment rest length `h`:

    E_bend = (κ / 2h) * ‖t_next − t_prev‖²          [pN·μm]

where `t_prev = B − A` and `t_next = C − B` are UNNORMALIZED tangent
vectors (finite differences of position). Their difference is:

    Δt = t_next − t_prev = C − 2B + A                [μm]

This is the **discrete second derivative** of position along the arc, i.e.
the lattice Laplacian of the coordinate field.

The force on each node is `F_k = −∂E/∂r_k`:

    ∂E/∂r_A = (κ/h) * Δt * ∂(Δt)/∂r_A = (κ/h) * Δt * (+1)
    ∂E/∂r_B = (κ/h) * Δt * ∂(Δt)/∂r_B = (κ/h) * Δt * (−2)
    ∂E/∂r_C = (κ/h) * Δt * ∂(Δt)/∂r_C = (κ/h) * Δt * (+1)

Therefore:

    F_A = −(κ/h) * Δt     [pN]
    F_B = +(2κ/h) * Δt    [pN]
    F_C = −(κ/h) * Δt     [pN]

Note that F_A + F_B + F_C = 0: the bending forces are internally balanced
(no net force on the triplet), as required by Newton's third law for
internal forces.

# Why Unnormalized Tangents?
Working with unnormalized `t = p_{i+1} − p_i` rather than unit tangents
`t̂ = t / ‖t‖` is a deliberate choice that:
  1. Avoids a `norm()` call and division in the inner loop.
  2. Avoids a singularity when `‖t‖ → 0` (degenerate segments).
  3. Matches Cytosim's reference discretization exactly, ensuring the
     bending stiffness `κ` (pN·μm²) carries its conventional physical
     meaning as the product `k_BT * L_p` (persistence length × thermal
     energy), provided segments are near their rest length `h`.

# Arguments
- `p_A`: Position of the preceding node (index `j−1`), `SVector{D,T}` in μm.
- `p_B`: Position of the central node (index `j`), `SVector{D,T}` in μm.
- `p_C`: Position of the following node (index `j+1`), `SVector{D,T}` in μm.
- `rigidity`: Per-fiber bending rigidity `κ`, in pN·μm². From
  `fs.rigidity[fiber_idx]`.
- `inv_h`: Precomputed reciprocal segment rest length `1/h`, in μm⁻¹.
  Passing the reciprocal avoids a division inside the hot loop.

# Returns
A `Tuple{SVector{D,T}, SVector{D,T}, SVector{D,T}}` of `(F_A, F_B, F_C)`,
the bending force contributions to nodes A, B, and C respectively, in pN.

# Units
`p_A`, `p_B`, `p_C`: μm. `rigidity`: pN·μm². `inv_h`: μm⁻¹. Result: pN.

# Performance
Fully inline, zero allocation. 2D: ~5 FLOPs for Δt, then 3 scalar-vector
multiplications. 3D: ~7 FLOPs for Δt, then 3 scalar-vector multiplications.
"""
@inline function _bending_force_triplet(
        p_A      :: SVector{D,T},
        p_B      :: SVector{D,T},
        p_C      :: SVector{D,T},
        rigidity :: T,
        inv_h    :: T,
) where {D, T<:AbstractFloat}
    # Discrete second derivative of position: the "curvature vector".
    # Δt = (C − B) − (B − A) = C − 2B + A                  [μm]
    # This is a pure SVector subtraction — D FLOPs, no allocations.
    Δt = p_C - 2 * p_B + p_A                   # [μm], SVector{D,T}

    # Shared bending force scale factor: κ/h = κ * inv_h     [pN/μm]
    bend_scale = rigidity * inv_h               # [pN/μm], scalar T

    # Force on the CENTRAL node B: F_B = +(2κ/h) * Δt
    # Sign: B is the apex of the curve; bending wants to straighten it,
    # so force on B is in the direction of the curvature vector.
    F_B =  (2 * bend_scale) * Δt               # [pN], SVector{D,T}

    # Force on flanking nodes A and C: F_A = F_C = −(κ/h) * Δt
    # Equal magnitude, opposite sign to F_B (Newton's 3rd law satisfied:
    # F_A + F_B + F_C = −bend_scale*Δt + 2*bend_scale*Δt − bend_scale*Δt = 0).
    F_flanks = (-bend_scale) * Δt              # [pN], SVector{D,T}
    F_A = F_flanks
    F_C = F_flanks

    return (F_A, F_B, F_C)
end

# ============================================================================
# compute_stretch_forces! — Batch Hookean Stretching Force Accumulation
# ============================================================================

"""
    compute_stretch_forces!(ps::PointSystem{D,T,AT},
                            fs::FiberSystem{D,T,AT},
                            type_params::AbstractVector{<:FiberTypeParameters{T}}) where {D,T,AT}

Accumulate Hookean stretching forces for ALL active fibers in `fs` into the
force buffer `ps.forces`. This implements the longitudinal (along-arc) elastic
contribution to the "Force Field Assembly" stage of the simulation loop
(Blueprint §8, Step 3).

For each active fiber `i` with `nₚ = fs.n_points[i]` live points, this
function loops over all `(nₚ − 1)` consecutive node pairs `(p_a, p_b)` and
calls [`_stretch_force_pair`](@ref) to compute the Hookean restoring force,
then accumulates the result into `ps.forces` for both nodes.

# Algorithm (per fiber `i`)
```
h   = fs.rest_length[i]                     # [μm] equilibrium segment length
k_s = type_params[fs.type_id[i]].stretch_stiffness  # [pN/μm]
for j in 1:(nₚ−1):
    idx_a = point_offset(fs, i) + j − 1
    idx_b = point_offset(fs, i) + j
    p_a   = positions[idx_a]
    p_b   = positions[idx_b]
    (F_a, F_b) = stretch_force_pair(p_a, p_b, h, k_s)
    forces[idx_a] += F_a
    forces[idx_b] += F_b
```

# Arguments
- `ps`: The [`PointSystem{D,T,AT}`](@ref) providing `positions` (read-only)
  and `forces` (ACCUMULATED, not overwritten). Must be pre-zeroed at the
  start of each timestep (Blueprint §8, Step 3; locked design B2).
- `fs`: The [`FiberSystem{D,T,AT}`](@ref) providing per-fiber metadata
  (`n_points`, `rest_length`, `type_id`, `active`, `stride`).
- `type_params`: A lookup array of [`FiberTypeParameters{T}`](@ref) indexed
  by `fs.type_id[i]` (1-based). Each fiber species (actin, microtubule, etc.)
  has its own entry with distinct `stretch_stiffness` and `steric_radius`.

# Returns
`nothing`. Forces are accumulated INTO `ps.forces` in-place.

# Units
Positions read from `ps.positions`: μm.
Forces accumulated into `ps.forces`: pN.
`fs.rest_length`: μm. `FiberTypeParameters.stretch_stiffness`: pN/μm.

# Performance
- Zero heap allocations per call.
- Inner loop body is `@inline` and processes `SVector{D,T}` register values.
- Loop structure (outer: fibers, inner: segments) is optimal for cache
  locality: each fiber's point block is contiguous in `ps.positions`.
- For GPU execution, `Core/Kernels.jl` (Phase 6) will parallelize across
  fibers (outer loop) via `KernelAbstractions.@kernel`.

# Notes
- Fibers with `fs.active[i] == false` are skipped without any memory access
  to `ps.positions` or `ps.forces`.
- Fibers with `fs.n_points[i] <= 1` have no segments and are also skipped.
- A fiber's `type_id` must be a valid 1-based index into `type_params`; no
  bounds check is performed in the inner loop (use `@assert` during setup).

# Examples
```julia
D, T, AT = 3, Float64, Vector{Float64}
ps = PointSystem{D,T,AT}(1000)
fs = FiberSystem{D,T,AT}(50, 20)

params = [
    FiberTypeParameters{T}(stretch_stiffness=1e5, steric_radius=0.012),  # microtubule
    FiberTypeParameters{T}(stretch_stiffness=5e3, steric_radius=0.004),  # actin
]

# (populate ps and fs with fiber data, then zero forces, then:)
compute_stretch_forces!(ps, fs, params)
```
"""
function compute_stretch_forces!(
        ps          :: PointSystem{D,T,AT},
        fs          :: FiberSystem{D,T,AT},
        type_params :: AbstractVector{<:FiberTypeParameters{T}},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    positions = ps.positions   # NTuple{D,AT} — component arrays, read-only
    forces    = ps.forces      # NTuple{D,AT} — force buffer, accumulated

    # Outer loop: iterate over ALL fiber SLOTS (including pre-allocated inactive
    # slots). The `active` check is the sole gate; inactive slots are skipped
    # in O(1) with no further memory access.
    @inbounds for i in 1:fs.capacity

        # Skip inactive fiber slots (pre-allocated headroom, severed fibers).
        fs.active[i] || continue

        nₚ = Int(fs.n_points[i])

        # A fiber with ≤ 1 point has no segments — no stretching force.
        nₚ <= 1 && continue

        # Per-fiber physical parameters:
        # h   = equilibrium segment rest length [μm]
        # k_s = Hookean stretching stiffness [pN/μm], from the species table
        h   = fs.rest_length[i]                            # [μm]
        tid = Int(fs.type_id[i])                           # species index (1-based)
        k_s = type_params[tid].stretch_stiffness           # [pN/μm]

        # Base index: 1-based index of the first point slot owned by fiber i.
        # All point indices for fiber i are in [base, base + nₚ − 1].
        base = point_offset(fs, i)                         # Int

        # Inner loop: iterate over (nₚ − 1) consecutive segment pairs.
        # idx_a = base + j − 1,  idx_b = base + j   (both 1-based, in 1:ps.capacity)
        for j in 1:(nₚ - 1)
            idx_a = base + j - 1   # proximal node index in global point pool
            idx_b = base + j       # distal node index in global point pool

            # Read positions as stack-allocated SVector{D,T} — zero allocation.
            p_a = _read_point(positions, idx_a)   # [μm]
            p_b = _read_point(positions, idx_b)   # [μm]

            # Compute Hookean restoring force pair for this segment.
            (F_a, F_b) = _stretch_force_pair(p_a, p_b, h, k_s)

            # Accumulate into the SoA force buffer (+=, not =).
            _accum_force!(forces, idx_a, F_a)
            _accum_force!(forces, idx_b, F_b)
        end

    end  # fiber loop

    return nothing
end

# ============================================================================
# compute_bending_forces! — Batch Discrete Curvature Bending Force Accumulation
# ============================================================================

"""
    compute_bending_forces!(ps::PointSystem{D,T,AT},
                            fs::FiberSystem{D,T,AT}) where {D,T,AT}

Accumulate discrete curvature bending forces for ALL active fibers in `fs`
into the force buffer `ps.forces`. This implements the transverse (flexural)
elastic contribution to the "Force Field Assembly" stage (Blueprint §8,
Step 3) using the Cytosim-canonical discretization (locked decision A1):

    E_bend = (κ / 2h) * ∑ⱼ ‖p_{j+1} − 2pⱼ + p_{j-1}‖²   [pN·μm]

For each active fiber `i` with `nₚ ≥ 3` live points, this function loops
over all `(nₚ − 2)` interior triplets `(j−1, j, j+1)` and calls
[`_bending_force_triplet`](@ref), then accumulates the three node forces.

Note that the ENDPOINT NODES (j = 1 and j = nₚ) of each fiber receive
bending force contributions ONLY from the one interior triplet that includes
them — this is the correct free-end boundary condition: the ends of the
fiber have no bending constraint imposed from outside.

# Algorithm (per fiber `i`, 1-based indexing)
```
κ     = fs.rigidity[i]                     # [pN·μm²]
h     = fs.rest_length[i]                  # [μm]
inv_h = 1/h                                # [μm⁻¹]
base  = point_offset(fs, i)

for j in 2:(nₚ−1):          # j is the CENTRAL node of the triplet
    idx_A = base + j − 2    # preceding node
    idx_B = base + j − 1    # central node
    idx_C = base + j        # following node
    (F_A, F_B, F_C) = _bending_force_triplet(p_A, p_B, p_C, κ, inv_h)
    forces[idx_A] += F_A
    forces[idx_B] += F_B
    forces[idx_C] += F_C
```

# Arguments
- `ps`: The [`PointSystem{D,T,AT}`](@ref) providing `positions` (read-only)
  and `forces` (ACCUMULATED). Must be pre-zeroed each timestep (design B2).
- `fs`: The [`FiberSystem{D,T,AT}`](@ref) providing per-fiber bending
  rigidity `κ` (`fs.rigidity`, pN·μm²), segment rest length `h`
  (`fs.rest_length`, μm), live point count (`fs.n_points`), and `active`.

# Returns
`nothing`. Forces are accumulated INTO `ps.forces` in-place.

# Units
Positions read from `ps.positions`: μm.
Forces accumulated into `ps.forces`: pN.
`fs.rigidity`: pN·μm². `fs.rest_length`: μm.

# Performance
- Zero heap allocations per call.
- The `inv_h` precomputation (one division per fiber, outside the inner
  loop over triplets) eliminates `nₚ − 2` redundant divisions per fiber.
- Inner loop body is dominated by `_bending_force_triplet`, which is
  `@inline` and involves 1 vector subtraction + 2 scalar-vector products
  for 2D, or 2 vector subtractions + 2 scalar-vector products for 3D.

# Notes
- Fibers with `nₚ ≤ 2` have no interior triplets and are silently skipped.
- A fiber with `κ = 0` produces zero bending forces (rigid rod or phantom
  fiber with no bending resistance). This is handled naturally by the
  arithmetic — no special-case branch required.
- `fs.rest_length[i] = 0` is guarded by the `inv_h` computation: a
  zero rest length is a user configuration error. In debug builds, this
  will produce a ±Inf `inv_h` and ±Inf forces, which is detectable.
  In production, the user must ensure `rest_length > 0` for all active fibers.

# Examples
```julia
D, T, AT = 3, Float64, Vector{Float64}
ps = PointSystem{D,T,AT}(1000)
fs = FiberSystem{D,T,AT}(50, 20)
# (populate, set fs.rigidity and fs.rest_length, zero forces, then:)
compute_bending_forces!(ps, fs)
```
"""
function compute_bending_forces!(
        ps :: PointSystem{D,T,AT},
        fs :: FiberSystem{D,T,AT},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    positions = ps.positions   # NTuple{D,AT} — component arrays, read-only
    forces    = ps.forces      # NTuple{D,AT} — force buffer, accumulated

    @inbounds for i in 1:fs.capacity

        # Skip inactive fiber slots.
        fs.active[i] || continue

        nₚ = Int(fs.n_points[i])

        # Bending requires at least 3 nodes (one interior triplet).
        nₚ < 3 && continue

        # Per-fiber bending parameters:
        κ     = fs.rigidity[i]          # [pN·μm²] — bending rigidity
        h     = fs.rest_length[i]       # [μm] — segment rest length
        inv_h = one(T) / h              # [μm⁻¹] — precomputed reciprocal

        # Base index: first point slot of this fiber in the global pool.
        base = point_offset(fs, i)      # Int, 1-based

        # Inner loop over (nₚ − 2) interior triplets.
        # j ∈ 2:(nₚ−1) is the 1-based local index of the CENTRAL node.
        # Pool indices (1-based global):
        #   idx_A = base + (j-1) - 1 = base + j - 2
        #   idx_B = base + (j-1)     = base + j - 1
        #   idx_C = base + (j-1) + 1 = base + j
        for j in 2:(nₚ - 1)
            idx_A = base + j - 2   # preceding node index
            idx_B = base + j - 1   # central node index
            idx_C = base + j       # following node index

            # Read all three positions as stack-allocated SVector{D,T}.
            p_A = _read_point(positions, idx_A)   # [μm]
            p_B = _read_point(positions, idx_B)   # [μm]
            p_C = _read_point(positions, idx_C)   # [μm]

            # Compute discrete curvature bending forces for this triplet.
            (F_A, F_B, F_C) = _bending_force_triplet(p_A, p_B, p_C, κ, inv_h)

            # Accumulate into the SoA force buffer.
            # NOTE: idx_A and idx_C will receive contributions from
            # multiple triplets (as A is also B in the previous triplet,
            # and C is also B in the next triplet). The += accumulation
            # pattern handles this correctly without any reduction needed.
            _accum_force!(forces, idx_A, F_A)
            _accum_force!(forces, idx_B, F_B)
            _accum_force!(forces, idx_C, F_C)
        end

    end  # fiber loop

    return nothing
end

# ============================================================================
# compute_elastic_forces! — Combined Elastic Force Driver
# ============================================================================

"""
    compute_elastic_forces!(ps::PointSystem{D,T,AT},
                            fs::FiberSystem{D,T,AT},
                            type_params::AbstractVector{<:FiberTypeParameters{T}}) where {D,T,AT}

Combined driver that accumulates BOTH stretching and bending elastic forces
for all active fibers into `ps.forces` in a single, convenient call.

This is the PRIMARY PUBLIC ENTRY POINT for elastic force computation. It
sequences calls to [`compute_stretch_forces!`](@ref) and
[`compute_bending_forces!`](@ref) in the correct order within the
"Force Field Assembly" pipeline (Blueprint §8, Step 3).

Each fiber contributes two physically distinct elastic restoring forces:
1. **Stretching**: Hookean resistance to segment extension/compression
   (computed by `compute_stretch_forces!`).
2. **Bending**: Curvature-penalty resistance to transverse deflection
   (computed by `compute_bending_forces!`).

Both are ACCUMULATED (+= not =) into `ps.forces`, so this function must be
called AFTER the force buffer has been zeroed (by the Engine in Phase 6) and
MAY be called concurrently with other force accumulation passes (boundary
forces, steric forces) without conflict, since each pass reads positions and
writes (+=) to forces independently.

# Arguments
- `ps`: The [`PointSystem{D,T,AT}`](@ref) providing `positions` (read-only)
  and `forces` (ACCUMULATED in-place). Must be pre-zeroed at the start of
  each timestep by the Engine.
- `fs`: The [`FiberSystem{D,T,AT}`](@ref) providing per-fiber metadata:
  `rigidity` (κ, pN·μm²), `rest_length` (h, μm), `n_points`, `type_id`,
  `active`, and `stride`.
- `type_params`: A 1-based lookup array of [`FiberTypeParameters{T}`](@ref),
  one entry per filament species. Indexed by `fs.type_id[i]` for each fiber.
  Must contain valid entries for every `type_id` value present in `fs`.

# Returns
`nothing`. Forces are accumulated INTO `ps.forces` in-place.

# Units
Input `ps.positions`: μm. Output `ps.forces` increments: pN.
`fs.rigidity`: pN·μm². `fs.rest_length`: μm.
`FiberTypeParameters.stretch_stiffness`: pN/μm.

# Ordering Note
Stretching forces are computed first, then bending. Both accumulate additively
into the same `ps.forces` buffer, so the order is physically irrelevant for
the final accumulated result. The two-pass structure is retained for clarity
and to allow either pass to be selectively disabled (e.g. setting
`stretch_stiffness = 0` or `rigidity = 0` per fiber species to study
individual contributions).

# Performance
- Two sequential O(N_total_segments) loops over the point pool.
- Each loop is zero-allocation with `@inline` inner kernels.
- Total FLOPs per fiber: O(nₚ) for stretching + O(nₚ) for bending.
- For a typical simulation (N_fibers fibers × nₚ nodes):
  ≈ 2 * N_fibers * nₚ * D inner-loop iterations.

# Examples
```julia
D, T, AT = 3, Float64, Vector{Float64}
ps = PointSystem{D,T,AT}(500 * 64)
fs = FiberSystem{D,T,AT}(500, 64)

type_params = [
    FiberTypeParameters{T}(stretch_stiffness=1e5, steric_radius=0.012),
    FiberTypeParameters{T}(stretch_stiffness=5e3, steric_radius=0.004),
]

# Zero force buffer before accumulating this timestep's forces:
for d in 1:D; fill!(ps.forces[d], zero(T)); end

# Accumulate elastic forces (bending + stretching):
compute_elastic_forces!(ps, fs, type_params)

# (Other force passes follow — boundary, steric, motor — before the solver.)
```
"""
function compute_elastic_forces!(
        ps          :: PointSystem{D,T,AT},
        fs          :: FiberSystem{D,T,AT},
        type_params :: AbstractVector{<:FiberTypeParameters{T}},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    # Pass 1: Hookean segment stretching forces.
    compute_stretch_forces!(ps, fs, type_params)

    # Pass 2: Discrete curvature bending forces.
    compute_bending_forces!(ps, fs)

    return nothing
end

# ============================================================================
# zero_forces! — Force Buffer Initializer (Convenience Utility)
# ============================================================================

"""
    zero_forces!(ps::PointSystem{D,T,AT}) where {D,T,AT}

Zero all components of the force buffer `ps.forces` in preparation for the
next timestep's force accumulation pass.

This function implements the start-of-timestep "force reset" prescribed by
the Integration Loop (Blueprint §8, Step 3) and locked design decision B2:
forces must be accumulated into a pre-zeroed buffer each step, not maintained
across steps or written atomically in-place into position arrays.

Call this function at the beginning of each integration step, BEFORE any call
to `compute_elastic_forces!`, `apply_boundary_forces!` (Spaces.jl), or any
steric/motor force assembly function. The force buffer may then receive
contributions from multiple force passes in any order, since each adds (+=)
to the zeroed state.

# Arguments
- `ps`: The [`PointSystem{D,T,AT}`](@ref) whose `forces` field is zeroed.
  ALL capacity slots are zeroed (not just active ones), which is correct
  because inactive slots carry zero force anyway and zeroing the full buffer
  in a single `fill!` call is faster than masking.

# Returns
`ps`, mutated in-place, for chaining convenience.

# Performance
`D` calls to `fill!(::AT, 0)`, each operating on a contiguous array of
length `ps.capacity`. For `AT = Vector{T}`, this compiles to a `memset`
or vectorized zero-write. For `AT = CuArray{T,1}`, it dispatches to a
single GPU kernel. No per-element branching.

# Examples
```julia
ps = PointSystem{3,Float64,Vector{Float64}}(1000)

# At the start of each integration step:
zero_forces!(ps)

# Then accumulate forces from all sources:
compute_elastic_forces!(ps, fs, type_params)
apply_boundary_forces!(ps, space, 100.0)
# ... other force passes ...
```
"""
function zero_forces!(ps::PointSystem{D,T,AT}) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    # Zero each spatial component array independently.
    # `fill!` dispatches to the backend-appropriate routine (memset, CUDA kernel, etc.)
    for d in 1:D
        fill!(ps.forces[d], zero(T))
    end
    return ps
end

# ============================================================================
# elastic_energy — Diagnostic Energy Calculation (Non-Hot-Path)
# ============================================================================

"""
    elastic_energy(ps::PointSystem{D,T,AT},
                   fs::FiberSystem{D,T,AT}) where {D,T,AT}
        -> T

Compute the total elastic potential energy of all active fibers: the sum of
bending energy (Cytosim-canonical discrete curvature form) and stretching
energy (Hookean). Returns a scalar in pN·μm.

This function is intended for DIAGNOSTICS and VALIDATION (e.g. energy
conservation checks, equilibration monitoring), NOT for use inside the
integration hot loop. It traverses the same data as the force routines but
computes scalar energies rather than accumulating force vectors.

**This function is separate from the force passes by design.** In J-Cytosim,
forces are computed from energy gradients (analytically derived above), so
the engine never needs to compute energy as an intermediate step to get
forces. The energy function exists purely for measurement.

# Mathematical Definitions

Stretching (per fiber `i`, over `nₚ−1` segments):

    U_stretch(i) = (k_s / 2) * ∑_{j=1}^{nₚ−1} (l_j − h)²         [pN·μm]

Bending (per fiber `i`, over `nₚ−2` interior triplets):

    U_bend(i) = (κ / 2h) * ∑_{j=2}^{nₚ−1} ‖p_{j+1} − 2pⱼ + p_{j-1}‖²  [pN·μm]

Total elastic energy:

    E_elastic = ∑_i [ U_stretch(i) + U_bend(i) ]                   [pN·μm]

# Arguments
- `ps`: The [`PointSystem{D,T,AT}`](@ref) providing current point positions.
- `fs`: The [`FiberSystem{D,T,AT}`](@ref) providing fiber metadata.

# Returns
Total elastic energy `E_elastic` in pN·μm, as a scalar of type `T`.

# Units
Input positions: μm. Input `fs.rigidity`: pN·μm². Input `fs.rest_length`: μm.
Output: pN·μm.

# Notes
- This function does NOT require `type_params` because it reads `k_s` from
  the force routines. Wait — it DOES need `k_s` for stretching. Since this
  is a diagnostic function, the convention is that `fs.rest_length` alone
  is sufficient for bending, but stretching energy requires stiffness.
  **The stretching contribution is therefore OMITTED here** (it requires
  `type_params` to look up `k_s`). Only bending energy is returned for
  diagnostics. For full elastic energy including stretching, callers should
  supply `type_params`; see the extended overload below.

!!! note "GPU Note"
    This function performs scalar reads from `ps.positions` and `fs.*`,
    which is efficient for `AT = Vector{T}` but triggers scalar-indexing
    fallbacks for GPU-backed arrays. Use CPU-mirrored copies for diagnostics
    on GPU simulations.
"""
function elastic_energy(
        ps :: PointSystem{D,T,AT},
        fs :: FiberSystem{D,T,AT},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    total_bending = zero(T)   # [pN·μm] accumulator

    positions = ps.positions

    @inbounds for i in 1:fs.capacity

        fs.active[i] || continue

        nₚ = Int(fs.n_points[i])
        nₚ < 3 && continue   # Need ≥ 3 nodes for any bending energy

        κ     = fs.rigidity[i]        # [pN·μm²]
        h     = fs.rest_length[i]     # [μm]
        inv_h = one(T) / h            # [μm⁻¹]
        base  = point_offset(fs, i)

        # Prefactor for bending energy sum: κ / (2h)
        half_bend_prefactor = (κ * inv_h) / 2    # [pN/μm]

        for j in 2:(nₚ - 1)
            idx_A = base + j - 2
            idx_B = base + j - 1
            idx_C = base + j

            p_A = _read_point(positions, idx_A)   # [μm]
            p_B = _read_point(positions, idx_B)   # [μm]
            p_C = _read_point(positions, idx_C)   # [μm]

            # Discrete second derivative of position [μm]
            Δt = p_C - 2 * p_B + p_A

            # Bending energy contribution: (κ / 2h) * ‖Δt‖²    [pN·μm]
            total_bending += half_bend_prefactor * dot(Δt, Δt)
        end

    end

    return total_bending   # [pN·μm] — bending energy only
end

"""
    elastic_energy(ps::PointSystem{D,T,AT},
                   fs::FiberSystem{D,T,AT},
                   type_params::AbstractVector{<:FiberTypeParameters{T}}) where {D,T,AT}
        -> T

Extended overload of [`elastic_energy`](@ref) that computes BOTH bending and
stretching potential energy of all active fibers, returning their sum in
pN·μm.

# Arguments
- `ps`: The [`PointSystem{D,T,AT}`](@ref) providing current point positions.
- `fs`: The [`FiberSystem{D,T,AT}`](@ref) providing fiber metadata.
- `type_params`: A 1-based lookup array of [`FiberTypeParameters{T}`](@ref),
  indexed by `fs.type_id[i]`. Required for the per-species stretching
  stiffness `k_s`.

# Returns
Total elastic energy `E_elastic = U_stretch + U_bend` in pN·μm, as type `T`.

# Examples
```julia
E = elastic_energy(ps, fs, type_params)
println("Total elastic energy: \$(E) pN·μm")
```
"""
function elastic_energy(
        ps          :: PointSystem{D,T,AT},
        fs          :: FiberSystem{D,T,AT},
        type_params :: AbstractVector{<:FiberTypeParameters{T}},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}

    total_stretch = zero(T)   # [pN·μm]
    total_bending = zero(T)   # [pN·μm]

    positions = ps.positions

    @inbounds for i in 1:fs.capacity

        fs.active[i] || continue

        nₚ   = Int(fs.n_points[i])
        h    = fs.rest_length[i]        # [μm]
        tid  = Int(fs.type_id[i])
        k_s  = type_params[tid].stretch_stiffness   # [pN/μm]
        κ    = fs.rigidity[i]           # [pN·μm²]
        base = point_offset(fs, i)

        # --- Stretching energy (nₚ − 1 segments) ---
        if nₚ >= 2
            for j in 1:(nₚ - 1)
                idx_a = base + j - 1
                idx_b = base + j

                p_a = _read_point(positions, idx_a)
                p_b = _read_point(positions, idx_b)

                δ = p_b - p_a
                l = norm(δ)

                # Guard against degenerate segments.
                if l >= T(EPS_LENGTH)
                    ext = l - h                        # [μm]
                    # U_stretch per segment = (k_s / 2) * (l − h)²  [pN·μm]
                    total_stretch += (k_s / 2) * ext * ext
                end
            end
        end

        # --- Bending energy (nₚ − 2 triplets) ---
        if nₚ >= 3
            inv_h = one(T) / h
            half_bend_prefactor = (κ * inv_h) / 2

            for j in 2:(nₚ - 1)
                idx_A = base + j - 2
                idx_B = base + j - 1
                idx_C = base + j

                p_A = _read_point(positions, idx_A)
                p_B = _read_point(positions, idx_B)
                p_C = _read_point(positions, idx_C)

                Δt = p_C - 2 * p_B + p_A

                # U_bend per triplet = (κ / 2h) * ‖Δt‖²  [pN·μm]
                total_bending += half_bend_prefactor * dot(Δt, Δt)
            end
        end

    end

    return total_stretch + total_bending   # [pN·μm]
end
