#=
================================================================================
 Common/Types.jl  —  J-Cytosim Core Data Layer
================================================================================

 ARCHITECTURAL OVERVIEW
 ----------------------
 This file defines the foundational, dependency-free data structures upon
 which the entire J-Cytosim engine is built. It implements the "Revolutionary
 Memory & Paradigm Layer" described in the Master Blueprint (§2), and
 establishes the strict {D, T, AT} (and {D, T, N, AT}) parametrization that
 propagates through every downstream module (Geometry, Mechanics, Kinetics,
 Core).

 Type parameters used throughout this file:
   D  :: Int            — Spatial dimensionality (2 or 3). A *type* parameter,
                           so the compiler specializes all geometric routines
                           for 2D or 3D without runtime branching.
   T  :: AbstractFloat   — Numeric precision (Float32 or Float64). Controls
                           the magnitude/precision tradeoff described in the
                           Master Biophysical Unit System (§3).
   AT :: AbstractVector{T}
                         — The concrete *backend* container for numeric data
                           (e.g. `Vector{Float64}` for multi-threaded CPU
                           execution, or `CuArray{Float32,1}` /
                           `ROCArray{Float64,1}` for GPU execution via
                           KernelAbstractions.jl). By threading AT through
                           every system struct, all numeric fields share a
                           single, compile-time-known memory backend, giving
                           complete type stability across hardware targets.
   N  :: Int             — (ComplexSystem only) The fixed maximum valence of
                           a multi-handed protein complex (§6.3). Stored as a
                           type parameter so that `NTuple{N,Int32}` handle
                           records remain `isbits` and GPU-compatible.

 GLOBAL POINT POOL STRATEGY (Approach A)
 ----------------------------------------
 Rather than giving each fiber its own ragged array of points (which is
 hostile to GPU memory coalescing and triggers allocator churn during
 severing/nucleation), J-Cytosim stores ALL points for ALL fibers in a single
 flat `PointSystem`. Each `FiberSystem` entry reserves a fixed-size
 contiguous block ("stride") within this pool:

     Point pool layout (stride = 8, fiber_capacity = 3):

     ┌─────── fiber 1 block ───────┬─────── fiber 2 block ───────┬─────── fiber 3 block ───────┐
     │ p1 p2 p3 p4 p5 p6 p7 p8      │ p1 p2 p3 ·  ·  ·  ·  ·       │ p1 p2 p3 p4 p5 ·  ·  ·       │
     └──────────────────────────────┴──────────────────────────────┴──────────────────────────────┘
                                       ^ n_points[2] = 3                ^ n_points[3] = 5

 Because the block for fiber `i` always begins at offset
 `(i-1) * stride + 1`, severing or nucleation only ever mutates the
 `n_points` / `active` metadata (and, for severing, copies at most `stride`
 points into a newly-claimed fiber slot) — the global point arrays are NEVER
 reallocated or shifted as a side effect of topology changes. Reallocation
 only occurs via the explicit `resize_buffers!` growth path below.

 MASKED PRE-ALLOCATION (§2.2)
 -----------------------------
 Every system (`PointSystem`, `FiberSystem`, `ComplexSystem`) pre-allocates a
 generous `capacity` and tracks which slots are "live" via a parallel
 `active::AbstractVector{Bool}` mask. We deliberately use `Vector{Bool}` /
 `CuArray{Bool,1}` (one byte per element) rather than `BitVector`, because
 packed bit-arrays force non-coalesced, branch-heavy access patterns inside
 SIMD/GPU kernels (per locked design decision #3). Integration kernels
 (Phase 6, Kernels.jl) will loop over the FULL contiguous buffer and multiply
 contributions by `active[i]` (or skip via predication), never resizing
 mid-step.

 HARDWARE PORTABILITY VIA Adapt.jl
 -----------------------------------
 Each system implements `Adapt.adapt_structure`, allowing an entire
 `PointSystem{D,T,Vector{T}}` (assembled cheaply on the CPU during setup) to
 be transferred to a GPU backend in one call, e.g.
 `cu_ps = adapt(CuArray, ps)`, producing a `PointSystem{D,T,CuArray{T,1}}`
 with identical semantics. All non-AT auxiliary arrays (Bool masks, Int32
 indices, NTuple handle records) are migrated to "sibling" array types via
 `_array_wrapper`, so the entire struct remains on a single memory backend.

 STRUCTARRAYS BRIDGE
 ---------------------
 While the canonical storage for coordinates is `NTuple{D,AT}` (one
 contiguous array per spatial component — true SoA), `as_struct_array`
 provides a zero-copy `StructArrays.StructArray{SVector{D,T}}` VIEW over the
 same memory. This lets downstream code (e.g. Visualization, IO) iterate
 `StructArray` elements as ergonomic `SVector{D,T}` position vectors while
 the underlying memory remains perfectly contiguous per-component.

 PHYSICAL CONSTANTS
 --------------------
 `PhysicalConstants{T}` is a small immutable struct (passed by value/reference
 through the Engine) holding precision-matched physical constants such as the
 thermal energy scale k_B T (§3), avoiding hardcoded global constants and
 allowing Float32 simulations to use Float32-precision constants throughout.

================================================================================
=#

using StructArrays
using StaticArrays
using Adapt

# ------------------------------------------------------------------------
# Internal helpers: deriving "sibling" array types for auxiliary data
# ------------------------------------------------------------------------
#
# Given a numeric backend array type `AT` (e.g. `Vector{Float64}` or
# `CuArray{Float32,1}`), these helpers derive the corresponding container
# type for boolean masks, Int32 index arrays, and fixed-width handle tuples,
# by extracting the *unparametrized array wrapper* (e.g. `Array` or
# `CuArray`) and re-applying it to a different element type. This guarantees
# that ALL arrays in a given system live on the SAME memory backend, which is
# essential for kernels that read masks/indices alongside numeric data on
# the GPU.

"""
    _array_wrapper(::Type{AT}) where {AT<:AbstractArray}

Return the unparametrized array constructor ("wrapper") underlying the
concrete array type `AT`. For example, `_array_wrapper(Vector{Float64})`
returns `Array`, and `_array_wrapper(CuArray{Float32,1})` returns `CuArray`.

This is used to derive sibling array types (e.g. boolean masks, Int32 index
arrays) that share the same memory backend as `AT` but hold a different
element type. Internal utility — not part of the public API.
"""
_array_wrapper(::Type{AT}) where {AT<:AbstractArray} = Base.typename(AT).wrapper

"""
    _bool_array_type(::Type{AT}) where {AT<:AbstractVector}

Return the 1D boolean array type sharing the same backend as `AT`
(e.g. `Vector{Bool}` for `AT = Vector{Float64}`, or `CuArray{Bool,1}` for
`AT = CuArray{Float32,1}`). Used to allocate `active` masks. Internal
utility — not part of the public API.
"""
_bool_array_type(::Type{AT}) where {AT<:AbstractVector} = _array_wrapper(AT){Bool,1}

"""
    _int32_array_type(::Type{AT}) where {AT<:AbstractVector}

Return the 1D `Int32` array type sharing the same backend as `AT`. Used to
allocate fiber/complex index and counter arrays (point offsets, point
counts, type tags). Internal utility — not part of the public API.
"""
_int32_array_type(::Type{AT}) where {AT<:AbstractVector} = _array_wrapper(AT){Int32,1}

"""
    _handle_array_type(::Type{AT}, ::Val{N}) where {AT<:AbstractVector,N}

Return the 1D array type of `NTuple{N,Int32}` elements sharing the same
backend as `AT`. Used to allocate the fixed-width handle records for
`ComplexSystem`. Since `NTuple{N,Int32}` is `isbits`, this array type is
fully GPU-compatible. Internal utility — not part of the public API.
"""
_handle_array_type(::Type{AT}, ::Val{N}) where {AT<:AbstractVector,N} =
    _array_wrapper(AT){NTuple{N,Int32},1}

"""
    _grow_array(old::AbstractVector{V}, new_length::Integer, fill_value::V) where V

Allocate a new 1D array of the same concrete type and backend as `old`, with
length `new_length` (which must be `>= length(old)`), copy the existing
contents of `old` into the prefix of the new array, and fill the remaining
tail entries with `fill_value`.

# Arguments
- `old`: The existing array to be grown. Its concrete type (CPU `Vector`,
  `CuArray`, etc.) is preserved via `similar`.
- `new_length`: The target length of the returned array. Must satisfy
  `new_length >= length(old)`.
- `fill_value`: The value used to initialize newly-created tail elements
  (e.g. `zero(T)` for numeric buffers, `false` for active masks,
  `Int32(0)` for index/counter arrays).

# Returns
A new array of the same type as `old`, of length `new_length`, containing
`old`'s data in its prefix and `fill_value` elsewhere.

This is the sole reallocation primitive used by `resize_buffers!` throughout
this file, ensuring the "scale up by a defined factor only when a high
capacity threshold is crossed" growth policy (§2.2) is implemented
consistently for every buffer in every system.
"""
function _grow_array(old::AbstractVector{V}, new_length::Integer, fill_value::V) where {V}
    @assert new_length >= length(old) "Cannot shrink a buffer via _grow_array (got new_length=$new_length < length(old)=$(length(old)))."
    new_arr = similar(old, (Int(new_length),))
    fill!(new_arr, fill_value)
    copyto!(view(new_arr, 1:length(old)), old)
    return new_arr
end

# ------------------------------------------------------------------------
# Active-mask utilities (shared across all systems)
# ------------------------------------------------------------------------

"""
    find_free_slot(active::AbstractVector{Bool}) -> Int

Scan `active` for the first inactive (`false`) slot and return its 1-based
index. Returns `0` if every slot is currently active (i.e. the caller must
grow the buffer via `resize_buffers!` before allocating a new entity).

# Arguments
- `active`: The boolean activity mask of a `PointSystem`, `FiberSystem`, or
  `ComplexSystem`.

# Returns
The index of the first available (`false`) slot, or `0` if none exists.

!!! note "CPU-side control utility"
    This function is intended for use in CPU-resident control-flow code
    (e.g. nucleation/severing event handlers in `Kinetics/Stochastic.jl`),
    which orchestrates allocation even when the underlying numeric buffers
    reside on a GPU. Calling this directly on a GPU-backed `active` array
    (e.g. `CuArray{Bool,1}`) would trigger scalar-indexing fallbacks; GPU
    deployments should mirror activity masks to the host for allocation
    bookkeeping, or use a dedicated reduction kernel (Phase 6).
"""
function find_free_slot(active::AbstractVector{Bool})
    idx = findfirst(==(false), active)
    return idx === nothing ? 0 : idx
end

# ============================================================================
# PhysicalConstants
# ============================================================================

"""
    PhysicalConstants{T<:AbstractFloat}

Immutable container for the global physical constants of the simulation,
expressed in the Master Biophysical Unit System (§3): lengths in micrometers
(μm), forces in piconewtons (pN), time in seconds (s), and energies in
piconewton-micrometers (pN·μm).

Holding these as a precision-matched, explicitly-passed struct (rather than
hardcoded global constants) ensures that a `Float32` simulation performs
ALL thermal-noise and drag computations in `Float32` arithmetic, avoiding
mixed-precision promotion to `Float64` inside hot integration loops.

# Type Parameters
- `T`: Numeric precision (`Float32` or `Float64`), matching the `T` used in
  the corresponding `PointSystem{D,T,AT}`, `FiberSystem{D,T,AT}`, etc.

# Fields
- `kBT::T`: Thermal energy scale, in pN·μm. At physiological temperature
  (≈300 K), `kBT ≈ 0.00411 pN·μm`. This sets the magnitude of the stochastic
  (Brownian) force term in the Overdamped Langevin Integrator (§4.1).
- `temperature::T`: Absolute temperature, in Kelvin (K). Provided for
  diagnostics and for deriving `kBT` consistently if a non-default
  temperature is requested.
- `viscosity::T`: Reference cytoplasmic viscosity, in pN·s/μm². Used as the
  default drag-coefficient scale when per-fiber drag coefficients are not
  explicitly configured.

# Examples
```julia
# Default physiological constants at double precision:
pc = PhysicalConstants{Float64}()

# Single-precision constants for a GPU run:
pc32 = PhysicalConstants{Float32}(kBT = 0.00411, viscosity = 1.0e-3)
```
"""
struct PhysicalConstants{T<:AbstractFloat}
    kBT::T
    temperature::T
    viscosity::T
end

"""
    PhysicalConstants{T}(; kBT=0.00411, temperature=300.0, viscosity=1.0e-3) where {T<:AbstractFloat}

Construct a [`PhysicalConstants`](@ref) instance at precision `T`, converting
all keyword arguments (given as `Real`) to `T`.

# Keyword Arguments
- `kBT`: Thermal energy scale in pN·μm (default `0.00411`, corresponding to
  `T ≈ 296 K`).
- `temperature`: Absolute temperature in Kelvin (default `300.0`).
- `viscosity`: Cytoplasmic viscosity in pN·s/μm² (default `1.0e-3`, the
  approximate viscosity of water; effective cytoplasmic viscosity is
  typically configured higher by the user).

# Returns
A `PhysicalConstants{T}` with all fields converted to type `T`.
"""
function PhysicalConstants{T}(; kBT::Real=0.00411, temperature::Real=300.0, viscosity::Real=1.0e-3) where {T<:AbstractFloat}
    return PhysicalConstants{T}(T(kBT), T(temperature), T(viscosity))
end

"""
    PhysicalConstants(; kwargs...)

Convenience constructor equivalent to `PhysicalConstants{Float64}(; kwargs...)`.
See [`PhysicalConstants{T}`](@ref) for keyword arguments.
"""
PhysicalConstants(; kwargs...) = PhysicalConstants{Float64}(; kwargs...)

function Base.show(io::IO, pc::PhysicalConstants{T}) where {T}
    print(io, "PhysicalConstants{$T}(kBT=$(pc.kBT) pN·μm, T=$(pc.temperature) K, η=$(pc.viscosity) pN·s/μm²)")
end

# ============================================================================
# PointSystem{D,T,AT} — Global Point Pool
# ============================================================================

"""
    PointSystem{D,T<:AbstractFloat,AT<:AbstractVector{T}}

The global, flat Struct-of-Arrays pool of ALL point-like degrees of freedom
in the simulation (every fiber-model point across every fiber, as described
in the Global Point Pool Strategy above).

# Type Parameters
- `D`: Spatial dimensionality (`2` or `3`).
- `T`: Numeric precision (`Float32` or `Float64`).
- `AT`: Concrete 1D array backend (e.g. `Vector{Float64}`,
  `CuArray{Float32,1}`) used for ALL numeric (position/force/velocity)
  fields. Auxiliary fields (the `active` mask) use a sibling array type on
  the same backend (see [`_bool_array_type`](@ref)).

# Fields
- `positions::NTuple{D,AT}`: One contiguous array per spatial dimension,
  each of length `capacity`, holding point coordinates in micrometers (μm).
  `positions[d][i]` is the `d`-th coordinate of point `i`.
- `forces::NTuple{D,AT}`: One contiguous array per spatial dimension, each
  of length `capacity`, holding the ACCUMULATED force on each point in
  piconewtons (pN). Zeroed and re-accumulated every integration step by the
  Force Field Assembly stage (§8.3).
- `velocities::NTuple{D,AT}`: One contiguous array per spatial dimension,
  each of length `capacity`, holding the instantaneous velocity of each
  point in μm/s (i.e. `forces / drag`, post Overdamped Langevin solve).
  Stored explicitly (rather than only derived) for diagnostics, trajectory
  output, and visualization.
- `active::AbstractVector{Bool}`: Length-`capacity` activity mask. `true`
  indicates the slot holds a live point belonging to an active fiber;
  `false` indicates an unused (pre-allocated) slot that integration kernels
  must skip.
- `capacity::Int`: Total number of pre-allocated point slots across ALL
  fiber blocks (i.e. `fiber_capacity * stride` of the associated
  [`FiberSystem`](@ref)).
- `n_active::Int`: Current number of active (live) point slots. Maintained
  as a running count for diagnostics; NOT used by kernels (which rely
  solely on `active`).

# Units
Positions: μm. Forces: pN. Velocities: μm/s.

# Examples
```julia
# Allocate a 3D, double-precision, CPU-resident pool of 10,000 points:
ps = PointSystem{3,Float64,Vector{Float64}}(10_000)

# Migrate to GPU (requires a GPU array package providing `adapt`):
# gpu_ps = adapt(CuArray, ps)
```
"""
mutable struct PointSystem{D,T<:AbstractFloat,AT<:AbstractVector{T}}
    positions::NTuple{D,AT}
    forces::NTuple{D,AT}
    velocities::NTuple{D,AT}
    active::AbstractVector{Bool}
    capacity::Int
    n_active::Int
end

"""
    PointSystem{D,T,AT}(capacity::Integer) where {D,T<:AbstractFloat,AT<:AbstractVector{T}}

Allocate a new [`PointSystem`](@ref) with `capacity` point slots, all fields
zero-initialized and all slots marked inactive.

# Arguments
- `capacity`: The number of point slots to pre-allocate (`> 0`). This should
  generally equal `fiber_capacity * stride` for the corresponding
  [`FiberSystem`](@ref).

# Returns
A `PointSystem{D,T,AT}` with `positions`, `forces`, and `velocities` filled
with `zero(T)`, `active` filled with `false`, and `n_active = 0`.
"""
function PointSystem{D,T,AT}(capacity::Integer) where {D,T<:AbstractFloat,AT<:AbstractVector{T}}
    @assert D isa Int && D > 0 "Spatial dimension D must be a positive Int (got $D)."
    @assert capacity > 0 "PointSystem capacity must be positive (got $capacity)."

    dims = (Int(capacity),)
    # Allocate D independent, contiguous component arrays (true SoA layout).
    positions = ntuple(_ -> fill!(similar(AT, dims), zero(T)), D)
    forces = ntuple(_ -> fill!(similar(AT, dims), zero(T)), D)
    velocities = ntuple(_ -> fill!(similar(AT, dims), zero(T)), D)

    active = fill!(similar(_bool_array_type(AT), dims), false)

    return PointSystem{D,T,AT}(positions, forces, velocities, active, Int(capacity), 0)
end

"""
    resize_buffers!(ps::PointSystem{D,T,AT}, new_capacity::Integer) where {D,T,AT}

Grow ALL buffers of `ps` in-place to `new_capacity` slots, preserving
existing data and zero/false-initializing the newly created tail slots. If
`new_capacity <= ps.capacity`, this is a no-op (buffers are never shrunk by
this function).

# Arguments
- `ps`: The `PointSystem` to grow. Its fields are reassigned in-place to the
  newly-allocated, larger arrays (the struct itself remains the same object
  due to `mutable struct`).
- `new_capacity`: The target capacity. Must be `>= ps.capacity` to have any
  effect.

# Returns
`ps`, mutated in-place, for chaining convenience.

!!! note
    The specific growth factor / threshold policy (e.g. "grow by 1.5x when
    90% full") is intentionally NOT implemented here — per the locked
    architecture, that policy lives in the downstream `SimulationConfig`
    (IO/Parser.jl), which calls this mechanism with a concrete
    `new_capacity` once it decides growth is warranted.
"""
function resize_buffers!(ps::PointSystem{D,T,AT}, new_capacity::Integer) where {D,T,AT}
    new_capacity <= ps.capacity && return ps

    ps.positions = ntuple(d -> _grow_array(ps.positions[d], new_capacity, zero(T)), D)
    ps.forces = ntuple(d -> _grow_array(ps.forces[d], new_capacity, zero(T)), D)
    ps.velocities = ntuple(d -> _grow_array(ps.velocities[d], new_capacity, zero(T)), D)
    ps.active = _grow_array(ps.active, new_capacity, false)
    ps.capacity = Int(new_capacity)

    return ps
end

"""
    as_struct_array(ps::PointSystem{D,T}) where {D,T} -> StructArray{SVector{D,T}}

Return a zero-copy `StructArrays.StructArray{SVector{D,T}}` view over
`ps.positions`, allowing ergonomic, AoS-style iteration
(`for p in as_struct_array(ps); p::SVector{D,T}; ...; end`) while the
underlying memory remains the true per-component SoA layout used by
integration kernels.

# Arguments
- `ps`: The `PointSystem` whose `positions` field will be wrapped.

# Returns
A `StructArray{SVector{D,T}, 1}` sharing memory with `ps.positions` — no data
is copied. Mutating elements through the returned `StructArray` mutates
`ps.positions` directly.

# Examples
```julia
ps = PointSystem{3,Float64,Vector{Float64}}(100)
pts = as_struct_array(ps)
pts[1] = SVector(1.0, 2.0, 3.0)   # writes into ps.positions[1][1], ps.positions[2][1], ps.positions[3][1]
```
"""
function as_struct_array(ps::PointSystem{D,T}) where {D,T}
    return StructArray{SVector{D,T}}(ps.positions)
end

function Base.show(io::IO, ps::PointSystem{D,T,AT}) where {D,T,AT}
    print(io, "PointSystem{$D,$T,$AT}(capacity=$(ps.capacity), n_active=$(ps.n_active))")
end

# ============================================================================
# FiberSystem{D,T,AT} — Fixed-Stride Fiber Metadata
# ============================================================================

"""
    FiberSystem{D,T<:AbstractFloat,AT<:AbstractVector{T}}

Metadata describing each fiber (semi-flexible polymer) in the simulation.
Each fiber `i` owns a FIXED-SIZE block of `stride` consecutive point slots in
the associated [`PointSystem`](@ref), beginning at point index
`point_offset(fs, i)`. Only the first `n_points[i]` slots of that block are
considered live; the remainder are pre-allocated headroom for elongation.

# Type Parameters
- `D`: Spatial dimensionality (`2` or `3`). Must match the associated
  `PointSystem{D,...}`.
- `T`: Numeric precision (`Float32` or `Float64`).
- `AT`: Concrete 1D numeric array backend, shared with the associated
  `PointSystem{D,T,AT}`.

# Fields
- `rigidity::AT`: Length-`capacity` array of per-fiber bending rigidities
  `κ`, in pN·μm². Used by the bending-energy potential
  (`Mechanics/Elasticity.jl`, Phase 3).
- `rest_length::AT`: Length-`capacity` array of per-fiber rest lengths for a
  single inter-point segment, in μm. Used by both the Constraint-Implicit
  and Bead-Spring solvers (§4.2) to define the target segment length.
- `n_points::AbstractVector{Int32}`: Length-`capacity` array giving the
  current number of LIVE points in fiber `i`'s block (`0 <= n_points[i] <=
  stride`).
- `type_id::AbstractVector{Int32}`: Length-`capacity` array of user-defined
  integer tags identifying the fiber's "species" (e.g. distinguishing
  microtubules from actin filaments) for dispatch in the Kinetics engine.
- `active::AbstractVector{Bool}`: Length-`capacity` activity mask. `true`
  indicates fiber slot `i` currently represents a live fiber.
- `stride::Int`: The FIXED number of point slots reserved per fiber in the
  associated `PointSystem`. `point_offset(fs, i) = (i-1)*stride + 1` for
  every fiber slot `i`, regardless of `n_points[i]`. This uniform stride is
  what allows severing/nucleation to mutate only metadata (`n_points`,
  `active`) without ever reflowing the global point arrays — see the
  Global Point Pool Strategy discussion at the top of this file.
- `capacity::Int`: Total number of pre-allocated fiber slots.
- `n_active::Int`: Current number of active (live) fiber slots. Maintained
  as a running count for diagnostics.

# Units
`rigidity`: pN·μm². `rest_length`: μm.

# Invariant
For every `i` with `active[i] == true`:
`0 < n_points[i] <= stride`, and the live points of fiber `i` occupy
`PointSystem` indices `point_range(fs, i)`.
"""
mutable struct FiberSystem{D,T<:AbstractFloat,AT<:AbstractVector{T}}
    rigidity::AT
    rest_length::AT
    n_points::AbstractVector{Int32}
    type_id::AbstractVector{Int32}
    active::AbstractVector{Bool}
    stride::Int
    capacity::Int
    n_active::Int
end

"""
    FiberSystem{D,T,AT}(capacity::Integer, stride::Integer) where {D,T<:AbstractFloat,AT<:AbstractVector{T}}

Allocate a new [`FiberSystem`](@ref) with `capacity` fiber slots, each
reserving `stride` point slots in the associated `PointSystem`. All numeric
fields are zero-initialized, `n_points` and `type_id` are zero, and `active`
is `false` for every slot.

# Arguments
- `capacity`: The number of fiber slots to pre-allocate (`> 0`).
- `stride`: The fixed number of point slots reserved per fiber (`> 0`). The
  corresponding `PointSystem` should be allocated with capacity
  `capacity * stride`.

# Returns
A `FiberSystem{D,T,AT}` with `n_active = 0` and every slot inactive.

# Examples
```julia
# Up to 500 fibers, each reserving room for 64 points:
fs = FiberSystem{3,Float64,Vector{Float64}}(500, 64)
ps = PointSystem{3,Float64,Vector{Float64}}(500 * 64)
```
"""
function FiberSystem{D,T,AT}(capacity::Integer, stride::Integer) where {D,T<:AbstractFloat,AT<:AbstractVector{T}}
    @assert D isa Int && D > 0 "Spatial dimension D must be a positive Int (got $D)."
    @assert capacity > 0 "FiberSystem capacity must be positive (got $capacity)."
    @assert stride > 0 "FiberSystem stride must be positive (got $stride)."

    dims = (Int(capacity),)

    rigidity = fill!(similar(AT, dims), zero(T))
    rest_length = fill!(similar(AT, dims), zero(T))
    n_points = fill!(similar(_int32_array_type(AT), dims), Int32(0))
    type_id = fill!(similar(_int32_array_type(AT), dims), Int32(0))
    active = fill!(similar(_bool_array_type(AT), dims), false)

    return FiberSystem{D,T,AT}(rigidity, rest_length, n_points, type_id, active, Int(stride), Int(capacity), 0)
end

"""
    point_offset(fs::FiberSystem, i::Integer) -> Int

Return the 1-based starting index, within the associated `PointSystem`'s
point arrays, of fiber slot `i`'s reserved block.

Computed deterministically as `(i-1) * fs.stride + 1` — this is the core
relation that allows fiber metadata mutations (severing, nucleation,
elongation/shrinkage) to occur WITHOUT reallocating or shifting the global
point pool.

# Arguments
- `fs`: The `FiberSystem` providing the `stride`.
- `i`: The 1-based fiber slot index.

# Returns
The 1-based index of the first point slot reserved for fiber `i`.
"""
@inline point_offset(fs::FiberSystem, i::Integer) = (Int(i) - 1) * fs.stride + 1

"""
    point_range(fs::FiberSystem, i::Integer) -> UnitRange{Int}

Return the `UnitRange` of 1-based `PointSystem` indices currently occupied by
the LIVE points of fiber slot `i`, i.e.
`point_offset(fs, i) : point_offset(fs, i) + fs.n_points[i] - 1`.

If `fs.n_points[i] == 0`, an empty range is returned.

# Arguments
- `fs`: The `FiberSystem` providing `stride` and `n_points`.
- `i`: The 1-based fiber slot index.

# Returns
A `UnitRange{Int}` of point-pool indices, of length `fs.n_points[i]`,
always contained within `point_offset(fs,i) : point_offset(fs,i)+fs.stride-1`.

!!! note "Scalar indexing"
    `fs.n_points[i]` is a scalar read. For GPU-backed `FiberSystem`s, this
    function is intended for CPU-side control logic (event handling,
    diagnostics), not for use inside per-point GPU kernels.
"""
@inline function point_range(fs::FiberSystem, i::Integer)
    start = point_offset(fs, i)
    n = Int(fs.n_points[i])
    return start:(start + n - 1)
end

"""
    resize_buffers!(fs::FiberSystem{D,T,AT}, ps::PointSystem{D,T,AT}, new_fiber_capacity::Integer) where {D,T,AT}

Jointly grow the fiber metadata buffers of `fs` to `new_fiber_capacity`
slots AND the point pool buffers of `ps` to `new_fiber_capacity * fs.stride`
slots, preserving the stride relationship that underlies the Global Point
Pool Strategy.

If `new_fiber_capacity <= fs.capacity`, this is a no-op.

# Arguments
- `fs`: The `FiberSystem` to grow in-place.
- `ps`: The associated `PointSystem` (same `{D,T,AT}`), grown in-place to
  match.
- `new_fiber_capacity`: The target number of fiber slots. Must be
  `>= fs.capacity` to have any effect. The corresponding point-pool capacity
  `new_fiber_capacity * fs.stride` is computed automatically and passed to
  [`resize_buffers!(::PointSystem, ...)`](@ref).

# Returns
A tuple `(fs, ps)`, both mutated in-place.

# Examples
```julia
fs = FiberSystem{3,Float64,Vector{Float64}}(100, 64)
ps = PointSystem{3,Float64,Vector{Float64}}(100 * 64)
# ... later, fiber capacity is exhausted ...
resize_buffers!(fs, ps, 150)   # ps.capacity becomes 150 * 64 == 9600
```
"""
function resize_buffers!(fs::FiberSystem{D,T,AT}, ps::PointSystem{D,T,AT}, new_fiber_capacity::Integer) where {D,T,AT}
    new_fiber_capacity <= fs.capacity && return (fs, ps)

    fs.rigidity = _grow_array(fs.rigidity, new_fiber_capacity, zero(T))
    fs.rest_length = _grow_array(fs.rest_length, new_fiber_capacity, zero(T))
    fs.n_points = _grow_array(fs.n_points, new_fiber_capacity, Int32(0))
    fs.type_id = _grow_array(fs.type_id, new_fiber_capacity, Int32(0))
    fs.active = _grow_array(fs.active, new_fiber_capacity, false)
    fs.capacity = Int(new_fiber_capacity)

    # Preserve the fixed-stride invariant: the point pool must always provide
    # exactly `capacity * stride` slots.
    new_point_capacity = Int(new_fiber_capacity) * fs.stride
    resize_buffers!(ps, new_point_capacity)

    return (fs, ps)
end

function Base.show(io::IO, fs::FiberSystem{D,T,AT}) where {D,T,AT}
    print(io, "FiberSystem{$D,$T,$AT}(capacity=$(fs.capacity), n_active=$(fs.n_active), stride=$(fs.stride))")
end

# ============================================================================
# ComplexSystem{D,T,N,AT} — Multi-Handed Protein Complexes
# ============================================================================

"""
    ComplexSystem{D,T<:AbstractFloat,N,AT<:AbstractVector{T}}

Global Struct-of-Arrays pool of multi-handed protein complexes (§6.3), such
as crosslinkers, motors, and multi-valent functionalized cargo. Each complex
occupies a single spatial position and exposes up to `N` independent
interaction "handles" (binding domains).

# Type Parameters
- `D`: Spatial dimensionality (`2` or `3`). Must match the associated
  `PointSystem{D,...}`.
- `T`: Numeric precision (`Float32` or `Float64`).
- `N`: The FIXED maximum valence of any complex represented by this system,
  i.e. the static length of each complex's handle record. Encoding `N` as a
  type parameter keeps `NTuple{N,Int32}` `isbits` and GPU-friendly, while
  still allowing arbitrary multi-valency (up to `N`) per §6.3 — complexes
  using fewer than `N` handles simply leave the remaining slots set to the
  inactive sentinel.
- `AT`: Concrete 1D numeric array backend, shared with the associated
  `PointSystem{D,T,AT}`.

# Fields
- `positions::NTuple{D,AT}`: One contiguous array per spatial dimension,
  each of length `capacity`, holding the position of each complex's
  "anchor" point in micrometers (μm).
- `handles::AbstractVector{NTuple{N,Int32}}`: Length-`capacity` array of
  fixed-width handle records. `handles[i][k]` is the 1-based `PointSystem`
  index that handle `k` of complex `i` is currently bound to, or `0` (the
  INACTIVE SENTINEL) if handle `k` is unbound/unused. A complex using fewer
  than `N` handles leaves the trailing entries as `0`.
- `active::AbstractVector{Bool}`: Length-`capacity` activity mask. `true`
  indicates complex slot `i` represents a live complex.
- `capacity::Int`: Total number of pre-allocated complex slots.
- `n_active::Int`: Current number of active (live) complex slots. Maintained
  as a running count for diagnostics.

# Units
`positions`: μm.

# Sentinel Convention
A handle value of `0` means "unbound". Negative values are reserved for
future use (e.g. distinguishing "permanently capped" handles from
"transiently unbound" handles) and are NOT produced by this file.

# Examples
```julia
# Trivalent complexes (N=3), 3D, double precision, CPU-resident:
cs = ComplexSystem{3,Float64,3,Vector{Float64}}(1_000)
```
"""
mutable struct ComplexSystem{D,T<:AbstractFloat,N,AT<:AbstractVector{T}}
    positions::NTuple{D,AT}
    handles::AbstractVector{NTuple{N,Int32}}
    active::AbstractVector{Bool}
    capacity::Int
    n_active::Int
end

"""
    ComplexSystem{D,T,N,AT}(capacity::Integer) where {D,T<:AbstractFloat,N,AT<:AbstractVector{T}}

Allocate a new [`ComplexSystem`](@ref) with `capacity` complex slots. All
positions are zero-initialized, every handle in every record is set to the
inactive sentinel `Int32(0)`, and every slot is marked inactive.

# Arguments
- `capacity`: The number of complex slots to pre-allocate (`> 0`).

# Returns
A `ComplexSystem{D,T,N,AT}` with `n_active = 0` and every slot inactive.

# Examples
```julia
# Up to 2,000 tetravalent (N=4) complexes in 2D, single precision:
cs = ComplexSystem{2,Float32,4,Vector{Float32}}(2_000)
```
"""
function ComplexSystem{D,T,N,AT}(capacity::Integer) where {D,T<:AbstractFloat,N,AT<:AbstractVector{T}}
    @assert D isa Int && D > 0 "Spatial dimension D must be a positive Int (got $D)."
    @assert N isa Int && N > 0 "Maximum valence N must be a positive Int (got $N)."
    @assert capacity > 0 "ComplexSystem capacity must be positive (got $capacity)."

    dims = (Int(capacity),)

    positions = ntuple(_ -> fill!(similar(AT, dims), zero(T)), D)

    # Every handle slot initialized to the inactive sentinel (0).
    sentinel_record = ntuple(_ -> Int32(0), N)
    handles = fill!(similar(_handle_array_type(AT, Val(N)), dims), sentinel_record)

    active = fill!(similar(_bool_array_type(AT), dims), false)

    return ComplexSystem{D,T,N,AT}(positions, handles, active, Int(capacity), 0)
end

"""
    resize_buffers!(cs::ComplexSystem{D,T,N,AT}, new_capacity::Integer) where {D,T,N,AT}

Grow ALL buffers of `cs` in-place to `new_capacity` slots, preserving
existing data. Newly created position entries are `zero(T)`, newly created
handle records are the fully-inactive sentinel `NTuple{N,Int32}` of zeros,
and newly created mask entries are `false`. If
`new_capacity <= cs.capacity`, this is a no-op.

# Arguments
- `cs`: The `ComplexSystem` to grow in-place.
- `new_capacity`: The target capacity. Must be `>= cs.capacity` to have any
  effect.

# Returns
`cs`, mutated in-place, for chaining convenience.
"""
function resize_buffers!(cs::ComplexSystem{D,T,N,AT}, new_capacity::Integer) where {D,T,N,AT}
    new_capacity <= cs.capacity && return cs

    cs.positions = ntuple(d -> _grow_array(cs.positions[d], new_capacity, zero(T)), D)

    sentinel_record = ntuple(_ -> Int32(0), N)
    cs.handles = _grow_array(cs.handles, new_capacity, sentinel_record)

    cs.active = _grow_array(cs.active, new_capacity, false)
    cs.capacity = Int(new_capacity)

    return cs
end

function Base.show(io::IO, cs::ComplexSystem{D,T,N,AT}) where {D,T,N,AT}
    print(io, "ComplexSystem{$D,$T,$N,$AT}(capacity=$(cs.capacity), n_active=$(cs.n_active), max_valence=$N)")
end

# ============================================================================
# GPU/Hardware Migration via Adapt.jl
# ============================================================================
#
# These `adapt_structure` overloads allow entire systems — assembled cheaply
# on the CPU during simulation setup (where `AT = Vector{T}`) — to be moved
# to a GPU backend (e.g. `AT = CuArray{T,1}`) with a single call:
#
#     gpu_ps = adapt(CuArray, cpu_ps)   # PointSystem{D,T,CuArray{T,1}}
#     gpu_fs = adapt(CuArray, cpu_fs)   # FiberSystem{D,T,CuArray{T,1}}
#     gpu_cs = adapt(CuArray, cpu_cs)   # ComplexSystem{D,T,N,CuArray{T,1}}
#
# Auxiliary fields (Bool masks, Int32 arrays, NTuple handle records) are
# migrated alongside the numeric arrays via the same `adapt(to, ...)` call,
# ensuring the resulting struct's `AT` type parameter is updated consistently
# across ALL fields.

"""
    Adapt.adapt_structure(to, ps::PointSystem{D,T}) where {D,T}

Migrate a [`PointSystem`](@ref) to a new array backend `to` (e.g. `CuArray`,
`Array`, or any `Adapt`-compatible target), returning a new
`PointSystem{D,T,AT′}` where `AT′` is the array type produced by
`adapt(to, ::AT)`. All fields (`positions`, `forces`, `velocities`,
`active`) are migrated; scalar fields (`capacity`, `n_active`) are copied
unchanged.
"""
function Adapt.adapt_structure(to, ps::PointSystem{D,T}) where {D,T}
    positions = ntuple(d -> adapt(to, ps.positions[d]), D)
    forces = ntuple(d -> adapt(to, ps.forces[d]), D)
    velocities = ntuple(d -> adapt(to, ps.velocities[d]), D)
    active = adapt(to, ps.active)
    AT2 = typeof(positions[1])
    return PointSystem{D,T,AT2}(positions, forces, velocities, active, ps.capacity, ps.n_active)
end

"""
    Adapt.adapt_structure(to, fs::FiberSystem{D,T}) where {D,T}

Migrate a [`FiberSystem`](@ref) to a new array backend `to`, returning a new
`FiberSystem{D,T,AT′}`. All array fields (`rigidity`, `rest_length`,
`n_points`, `type_id`, `active`) are migrated; scalar fields (`stride`,
`capacity`, `n_active`) are copied unchanged.

!!! warning
    When migrating a paired `PointSystem`/`FiberSystem` to a GPU backend,
    adapt BOTH structs with the same `to` target to keep their `AT` type
    parameters consistent.
"""
function Adapt.adapt_structure(to, fs::FiberSystem{D,T}) where {D,T}
    rigidity = adapt(to, fs.rigidity)
    rest_length = adapt(to, fs.rest_length)
    n_points = adapt(to, fs.n_points)
    type_id = adapt(to, fs.type_id)
    active = adapt(to, fs.active)
    AT2 = typeof(rigidity)
    return FiberSystem{D,T,AT2}(rigidity, rest_length, n_points, type_id, active, fs.stride, fs.capacity, fs.n_active)
end

"""
    Adapt.adapt_structure(to, cs::ComplexSystem{D,T,N}) where {D,T,N}

Migrate a [`ComplexSystem`](@ref) to a new array backend `to`, returning a
new `ComplexSystem{D,T,N,AT′}`. All array fields (`positions`, `handles`,
`active`) are migrated; scalar fields (`capacity`, `n_active`) and the
valence type parameter `N` are preserved unchanged.
"""
function Adapt.adapt_structure(to, cs::ComplexSystem{D,T,N}) where {D,T,N}
    positions = ntuple(d -> adapt(to, cs.positions[d]), D)
    handles = adapt(to, cs.handles)
    active = adapt(to, cs.active)
    AT2 = typeof(positions[1])
    return ComplexSystem{D,T,N,AT2}(positions, handles, active, cs.capacity, cs.n_active)
end
