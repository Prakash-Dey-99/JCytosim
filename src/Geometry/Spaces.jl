#=
================================================================================
 Geometry/Spaces.jl  —  J-Cytosim Boundary & Geometric Infrastructure
================================================================================

 ARCHITECTURAL OVERVIEW
 ----------------------
 This file implements the Boundary & Geometric Infrastructure described in
 the Master Blueprint (§5). It defines the `AbstractSpace{D,T}` interface and
 a family of concrete boundary shapes that confine fibers and complexes
 within a simulation domain.

 TWO COMPLEMENTARY STRATEGIES
 ------------------------------
 1. SMOOTH SIGNED DISTANCE FIELDS (SDF) — `SphereSpace`, `CylinderSpace`,
    `TorusSpace`, and the `UnionSpace` / `IntersectionSpace` combinators.
    Each defines `signed_distance(space, p)`, a continuous scalar field that
    is NEGATIVE inside the confined region, ZERO on the boundary, and
    POSITIVE outside. Because every primitive here is built from smooth
    operations (`norm`, `dot`, `sqrt`, `exp`/`log`-based blends), the field
    is differentiable everywhere away from isolated degenerate points (e.g.
    a sphere's center), so `ForwardDiff.gradient` can compute exact boundary
    restoration forces via automatic differentiation (§1.2, §5.1) WITHOUT
    encountering the NaN-producing subgradients that plague sharp-cornered
    shapes.

    Where two or more smooth primitives must be COMBINED (e.g. to build a
    flat-capped cylinder from an infinite cylinder ∩ a slab, or an organic
    multi-lobed cell from several spheres), this file uses the standard
    LOG-SUM-EXPONENTIAL smooth-min / smooth-max formulation:

        smooth_min(a, b; k) = -1/k * log( exp(-k*a) + exp(-k*b) )
        smooth_max(a, b; k) =  1/k * log( exp( k*a) + exp( k*b) )

    As the blend sharpness `k -> ∞`, these converge to `min`/`max` (i.e. the
    sharp boolean union/intersection of the underlying SDFs), while for
    finite `k` they produce a smoothly rounded transition with a continuous
    gradient everywhere — exactly the property AD engines require.

 2. ANALYTICAL PIECEWISE FALLBACK — `BoxSpace`. Per §5.2, a user requesting a
    TRUE axis-aligned box/cube (sharp 90° corners by definition) is NOT
    routed through the SDF + AD-gradient machinery above. The exact Euclidean
    box SDF has a genuinely discontinuous *gradient* at edges and corners
    (the gradient direction depends on which face(s) are violated, and
    `norm(0)` differentiates to `0/0` exactly AT a corner). Rather than rely
    on AD to "smooth over" this — which would either blunt the corners or
    risk NaNs precisely where agents are most likely to collide (the corner
    itself) — `BoxSpace` implements `boundary_force` directly: each spatial
    axis is checked independently for penetration past `±half_extent[d]`,
    and an orthogonal restoration force component is added along that axis
    alone. The total restoring force is simply the vector sum of these
    per-axis contributions — exact, branch-based, and AD-free.

 {D,T,AT} PARAMETRIZATION NOTE
 -------------------------------
 Boundary shapes themselves (`SphereSpace{D,T}`, etc.) describe a SINGLE
 geometric object and operate on a SINGLE point (an `SVector{D,T}` or, during
 AD, an `SVector{D,<:ForwardDiff.Dual}`). They therefore carry only the `{D,T}`
 parameters — there is no "array backend" for a scalar configuration struct.

 Full `{D,T,AT}` compliance is realized at the BATCH level: this file's final
 section, `apply_boundary_forces!`, takes a [`PointSystem{D,T,AT}`](@ref) (from
 `Common/Types.jl`) together with a boundary shape and accumulates restoring
 forces into `ps.forces` for every active point, looping over the masked,
 pre-allocated buffers exactly as described in §2.2. This CPU reference loop
 establishes the per-point math that `Core/Kernels.jl` (Phase 6) will later
 lift into a `KernelAbstractions.@kernel` for multi-threaded CPU / GPU
 execution — the mathematics defined here does not change, only its execution
 strategy.

================================================================================
=#

using StaticArrays
using LinearAlgebra
using ForwardDiff

# ============================================================================
# Smooth Blending Primitives (Log-Sum-Exponential)
# ============================================================================

"""
    smooth_min(a::Real, b::Real, k::Real)

Smooth (differentiable everywhere) approximation to `min(a, b)`, using the
log-sum-exponential formulation:

```
smooth_min(a, b, k) = m - log(exp(-k*(a-m)) + exp(-k*(b-m))) / k,   m = min(a,b)
```

(The subtraction of `m = min(a,b)` before exponentiating is a standard
numerical-stability trick that avoids `exp` overflow for large `k` or large
`|a|`, `|b|`, without changing the mathematical result.)

# Arguments
- `a`, `b`: The two values to blend (typically signed distances, in μm).
- `k`: The blend SHARPNESS, in inverse length units (μm⁻¹) when `a`,`b` are
  distances. As `k -> ∞`, `smooth_min(a,b,k) -> min(a,b)` (a sharp union of
  the underlying SDFs). Smaller `k` produces a more rounded transition.

# Returns
A value `<= min(a,b) + log(2)/k`, approaching `min(a,b)` as `k` increases.

This function is fully compatible with `ForwardDiff.Dual` arguments — it uses
only `min`, `exp`, `log`, `+`, `-`, all of which have well-defined derivative
rules — and therefore introduces NO additional non-smoothness beyond that of
`a` and `b` themselves.
"""
@inline function smooth_min(a::Real, b::Real, k::Real)
    m = min(a, b)
    return m - log(exp(-k * (a - m)) + exp(-k * (b - m))) / k
end

"""
    smooth_max(a::Real, b::Real, k::Real)

Smooth (differentiable everywhere) approximation to `max(a, b)`, using the
log-sum-exponential formulation:

```
smooth_max(a, b, k) = m + log(exp(k*(a-m)) + exp(k*(b-m))) / k,   m = max(a,b)
```

See [`smooth_min`](@ref) for the numerical-stability rationale and AD
compatibility notes — `smooth_max` is its direct dual (pun intended): as
`k -> ∞`, `smooth_max(a,b,k) -> max(a,b)` (a sharp intersection of the
underlying SDFs).

# Arguments
- `a`, `b`: The two values to blend (typically signed distances, in μm).
- `k`: The blend sharpness, in inverse length units (μm⁻¹).

# Returns
A value `>= max(a,b)`, approaching `max(a,b)` as `k` increases.
"""
@inline function smooth_max(a::Real, b::Real, k::Real)
    m = max(a, b)
    return m + log(exp(k * (a - m)) + exp(k * (b - m))) / k
end

"""
    smooth_min(values::NTuple{N,<:Real}, k::Real) where N

N-ary generalization of [`smooth_min`](@ref) over a tuple of values:

```
smooth_min(values, k) = m - log( Σᵢ exp(-k*(vᵢ-m)) ) / k,   m = minimum(values)
```

Used by [`UnionSpace`](@ref) to smoothly blend the SDFs of an arbitrary
number of sub-shapes into a single continuous field.

# Arguments
- `values`: An `NTuple{N,<:Real}` of values to blend (signed distances, μm).
- `k`: The blend sharpness, in μm⁻¹.

# Returns
A value approaching `minimum(values)` as `k -> ∞`.
"""
function smooth_min(values::NTuple{N,<:Real}, k::Real) where {N}
    m = minimum(values)
    return m - log(sum(v -> exp(-k * (v - m)), values)) / k
end

"""
    smooth_max(values::NTuple{N,<:Real}, k::Real) where N

N-ary generalization of [`smooth_max`](@ref) over a tuple of values:

```
smooth_max(values, k) = m + log( Σᵢ exp(k*(vᵢ-m)) ) / k,   m = maximum(values)
```

Used by [`IntersectionSpace`](@ref) to smoothly blend the SDFs of an
arbitrary number of sub-shapes into a single continuous field, and by
[`CylinderSpace`](@ref) to smoothly intersect an infinite-cylinder SDF with
an axial slab SDF, producing a (smoothly rounded) flat-capped cylinder.

# Arguments
- `values`: An `NTuple{N,<:Real}` of values to blend (signed distances, μm).
- `k`: The blend sharpness, in μm⁻¹.

# Returns
A value approaching `maximum(values)` as `k -> ∞`.
"""
function smooth_max(values::NTuple{N,<:Real}, k::Real) where {N}
    m = maximum(values)
    return m + log(sum(v -> exp(k * (v - m)), values)) / k
end

# ============================================================================
# AbstractSpace{D,T} — The Boundary Shape Interface
# ============================================================================

"""
    AbstractSpace{D,T<:AbstractFloat}

Abstract supertype for all boundary shapes ("spaces") in J-Cytosim.

# Type Parameters
- `D`: Spatial dimensionality (`2` or `3`). Must match the `D` of the
  `PointSystem{D,T,AT}` being confined.
- `T`: Numeric precision (`Float32` or `Float64`).

# Required Interface
Every concrete subtype `S <: AbstractSpace{D,T}` MUST implement:

    signed_distance(space::S, p::AbstractVector) -> Real

returning the signed distance from point `p` (an `SVector{D,T2}`, where `T2`
may be `T` or a `ForwardDiff.Dual` during automatic differentiation) to the
boundary of `space`, using the SIGN CONVENTION:

- `signed_distance(space, p) < 0`  ⟺  `p` is INSIDE the confined region.
- `signed_distance(space, p) == 0` ⟺  `p` is exactly ON the boundary.
- `signed_distance(space, p) > 0`  ⟺  `p` is OUTSIDE the confined region
  (a boundary violation of magnitude `signed_distance(space, p)` μm).

# Provided Interface
Given `signed_distance`, this file provides DEFAULT implementations of:
- [`is_inside`](@ref)
- [`sdf_gradient`](@ref) (via `ForwardDiff`)
- [`boundary_force`](@ref) (via the SDF + its gradient)

Subtypes MAY override `boundary_force` directly when AD-based gradients are
inappropriate — see [`BoxSpace`](@ref) for the canonical example (§5.2).
"""
abstract type AbstractSpace{D,T<:AbstractFloat} end

"""
    space_dim(::AbstractSpace{D,T}) where {D,T} -> Int

Return the spatial dimensionality `D` of a boundary shape. Internal utility
used by combinator constructors ([`UnionSpace`](@ref),
[`IntersectionSpace`](@ref)) to infer their own type parameters.
"""
space_dim(::AbstractSpace{D,T}) where {D,T} = D

"""
    space_precision(::AbstractSpace{D,T}) where {D,T} -> Type{T}

Return the numeric precision type `T` of a boundary shape. Internal utility
used by combinator constructors ([`UnionSpace`](@ref),
[`IntersectionSpace`](@ref)) to infer their own type parameters.
"""
space_precision(::AbstractSpace{D,T}) where {D,T} = T

# ============================================================================
# SphereSpace{D,T}
# ============================================================================

"""
    SphereSpace{D,T<:AbstractFloat} <: AbstractSpace{D,T}

A `D`-dimensional ball of radius `radius` centered at `center`. The simplest
and smoothest possible boundary shape — its SDF is differentiable everywhere
except at the single point `p == center` (where `norm(p-center)` has an
undefined gradient), which is deep in the shape's interior and never visited
by a boundary-confinement evaluation in practice.

# Fields
- `center::SVector{D,T}`: Center of the sphere, in μm.
- `radius::T`: Radius of the sphere, in μm. Must be positive.

# Signed Distance
`signed_distance(s, p) = norm(p - center) - radius`

# Examples
```julia
# A 3D cell boundary: a 5 μm-radius sphere centered at the origin.
cell = SphereSpace(SVector(0.0, 0.0, 0.0), 5.0)
```
"""
struct SphereSpace{D,T<:AbstractFloat} <: AbstractSpace{D,T}
    center::SVector{D,T}
    radius::T

    function SphereSpace{D,T}(center::SVector{D,T}, radius::T) where {D,T<:AbstractFloat}
        @assert D isa Int && D > 0 "Spatial dimension D must be a positive Int (got $D)."
        @assert radius > zero(T) "SphereSpace radius must be positive (got $radius)."
        return new{D,T}(center, radius)
    end
end

"""
    SphereSpace(center::SVector{D,T}, radius::T) where {D,T<:AbstractFloat}

Outer constructor for [`SphereSpace`](@ref), inferring `{D,T}` from `center`.
"""
SphereSpace(center::SVector{D,T}, radius::T) where {D,T<:AbstractFloat} = SphereSpace{D,T}(center, radius)

"""
    signed_distance(s::SphereSpace{D,T}, p::AbstractVector) where {D,T} -> Real

Signed distance from `p` to the surface of sphere `s`: `norm(p - center) -
radius`. Negative inside, positive outside. See [`AbstractSpace`](@ref) for
the sign convention.
"""
function signed_distance(s::SphereSpace{D,T}, p::AbstractVector) where {D,T}
    return norm(p .- s.center) - s.radius
end

function Base.show(io::IO, s::SphereSpace{D,T}) where {D,T}
    print(io, "SphereSpace{$D,$T}(center=$(s.center), radius=$(s.radius) μm)")
end

# ============================================================================
# CylinderSpace{D,T}
# ============================================================================

"""
    CylinderSpace{D,T<:AbstractFloat} <: AbstractSpace{D,T}

A finite, flat-capped cylinder (a "drum" shape) of radius `radius` and total
length `2*half_length`, centered at `center` with its rotational axis along
the unit vector `axis`. In `D=2`, this degenerates to a rectangle ("stadium"
without rounded ends, modulo the smoothing described below); in `D=3` it is
the classic rod-shaped cell boundary used throughout Cytosim.

# Smooth Construction
The SDF is built as the SMOOTH INTERSECTION (via [`smooth_max`](@ref), §5.1)
of two simple smooth SDFs:

1. An INFINITE CYLINDER SDF (radial distance to the `axis` line, minus
   `radius`):  `d_radial = norm(rel - (rel·axis)*axis) - radius`
2. An AXIAL SLAB SDF (distance to the two end-caps, as planes perpendicular
   to `axis` at `±half_length`):  `d_axial = |rel·axis| - half_length`

```
signed_distance(c, p) = smooth_max(d_radial, d_axial, blend)
```

For large `blend`, this converges to the sharp flat-capped cylinder
`max(d_radial, d_axial)`. For finite `blend`, the edge where the cylindrical
wall meets the flat caps is smoothly rounded with a controllable radius of
curvature (smaller `blend` ⟹ more rounding), giving `ForwardDiff` a
continuous gradient across the entire surface, including the cap edges.

# Fields
- `center::SVector{D,T}`: Center of the cylinder (midpoint of its axis), μm.
- `axis::SVector{D,T}`: UNIT vector giving the cylinder's symmetry axis
  (normalized automatically by the constructor).
- `radius::T`: Radius of the cylindrical wall, in μm. Must be positive.
- `half_length::T`: Half of the total cylinder length along `axis`, in μm.
  Must be positive.
- `blend::T`: Smoothing sharpness `k` for the cap/wall intersection, in
  μm⁻¹. Larger values produce sharper (less rounded) cap edges. Must be
  positive. A practical starting value is `blend ≈ 5 / radius`.

# Examples
```julia
# A 3D rod-shaped cell: 1 μm radius, 10 μm long, axis along x.
cell = CylinderSpace(SVector(0.0,0.0,0.0), SVector(1.0,0.0,0.0), 1.0, 5.0, 10.0)
```
"""
struct CylinderSpace{D,T<:AbstractFloat} <: AbstractSpace{D,T}
    center::SVector{D,T}
    axis::SVector{D,T}
    radius::T
    half_length::T
    blend::T

    function CylinderSpace{D,T}(center::SVector{D,T}, axis::SVector{D,T}, radius::T, half_length::T, blend::T) where {D,T<:AbstractFloat}
        @assert D isa Int && D > 0 "Spatial dimension D must be a positive Int (got $D)."
        @assert radius > zero(T) "CylinderSpace radius must be positive (got $radius)."
        @assert half_length > zero(T) "CylinderSpace half_length must be positive (got $half_length)."
        @assert blend > zero(T) "CylinderSpace blend must be positive (got $blend)."
        n = norm(axis)
        @assert n > zero(T) "CylinderSpace axis vector must be nonzero."
        return new{D,T}(center, axis / n, radius, half_length, blend)
    end
end

"""
    CylinderSpace(center::SVector{D,T}, axis::SVector{D,T}, radius::T, half_length::T, blend::T) where {D,T<:AbstractFloat}

Outer constructor for [`CylinderSpace`](@ref), inferring `{D,T}` from
`center`. `axis` is normalized to a unit vector automatically.
"""
function CylinderSpace(center::SVector{D,T}, axis::SVector{D,T}, radius::T, half_length::T, blend::T) where {D,T<:AbstractFloat}
    return CylinderSpace{D,T}(center, axis, radius, half_length, blend)
end

"""
    signed_distance(c::CylinderSpace{D,T}, p::AbstractVector) where {D,T} -> Real

Signed distance from `p` to the (smoothly-capped) surface of cylinder `c`,
computed as `smooth_max(d_radial, d_axial, c.blend)` where `d_radial` is the
radial distance to the cylinder's axis minus `c.radius`, and `d_axial` is the
axial distance to the end-caps minus `c.half_length`. Negative inside,
positive outside. See [`AbstractSpace`](@ref) for the sign convention and the
struct docstring for the smooth-intersection derivation.
"""
function signed_distance(c::CylinderSpace{D,T}, p::AbstractVector) where {D,T}
    rel = p .- c.center
    axial = dot(rel, c.axis)
    # Component of `rel` perpendicular to the cylinder axis:
    radial_vec = rel .- axial .* c.axis
    d_radial = norm(radial_vec) - c.radius
    d_axial = abs(axial) - c.half_length
    return smooth_max(d_radial, d_axial, c.blend)
end

function Base.show(io::IO, c::CylinderSpace{D,T}) where {D,T}
    print(io, "CylinderSpace{$D,$T}(center=$(c.center), axis=$(c.axis), radius=$(c.radius) μm, " *
              "half_length=$(c.half_length) μm, blend=$(c.blend) μm⁻¹)")
end

# ============================================================================
# TorusSpace{D,T}  (D == 3 only)
# ============================================================================

"""
    TorusSpace{D,T<:AbstractFloat} <: AbstractSpace{D,T}

A torus ("donut") of major radius `major_radius` (distance from `center` to
the centerline of the tube) and minor radius `minor_radius` (the tube's own
radius), with its rotational symmetry axis along the unit vector `axis`.

ONLY DEFINED FOR `D == 3`: a torus is fundamentally a 3D shape (a tube swept
around a circle); there is no dimensionally-consistent `D == 2` analogue.
The constructor enforces `D == 3` via an assertion. (For 2D annular regions,
combine two concentric [`SphereSpace`](@ref) / [`CylinderSpace`](@ref) shapes
with an [`IntersectionSpace`](@ref) instead.)

# Smooth Construction
The torus SDF is the classic two-step radial construction:

```
rel    = p - center
axial  = rel · axis                          # height above the torus plane
radial = norm(rel - axial*axis)              # distance from the symmetry axis
signed_distance(t, p) = sqrt((radial - major_radius)^2 + axial^2) - minor_radius
```

This is smooth everywhere EXCEPT at the degenerate "core circle"
(`radial == major_radius` and `axial == 0`), where `sqrt(0)` has an undefined
gradient. This circle lies on the torus's OWN axis of revolution, deep
inside the solid tube (`signed_distance < 0` in its neighborhood), and is
never approached by a boundary-confinement evaluation in practice.

# Fields
- `center::SVector{3,T}`: Center of the torus, in μm.
- `axis::SVector{3,T}`: UNIT vector giving the torus's symmetry axis
  (normalized automatically by the constructor).
- `major_radius::T`: Distance from `center` to the tube's centerline, in μm.
  Must be positive and strictly greater than `minor_radius` (to avoid a
  self-intersecting "horn torus").
- `minor_radius::T`: Radius of the tube itself, in μm. Must be positive.

# Examples
```julia
# A torus-shaped confinement: major radius 4 μm, tube radius 1 μm, axis = z.
ring = TorusSpace(SVector(0.0,0.0,0.0), SVector(0.0,0.0,1.0), 4.0, 1.0)
```
"""
struct TorusSpace{D,T<:AbstractFloat} <: AbstractSpace{D,T}
    center::SVector{D,T}
    axis::SVector{D,T}
    major_radius::T
    minor_radius::T

    function TorusSpace{D,T}(center::SVector{D,T}, axis::SVector{D,T}, major_radius::T, minor_radius::T) where {D,T<:AbstractFloat}
        @assert D == 3 "TorusSpace is only defined for D == 3 (got D=$D); a torus has no consistent 2D analogue."
        @assert major_radius > zero(T) "TorusSpace major_radius must be positive (got $major_radius)."
        @assert minor_radius > zero(T) "TorusSpace minor_radius must be positive (got $minor_radius)."
        @assert major_radius > minor_radius "TorusSpace requires major_radius > minor_radius to avoid a self-intersecting torus (got major=$major_radius, minor=$minor_radius)."
        n = norm(axis)
        @assert n > zero(T) "TorusSpace axis vector must be nonzero."
        return new{D,T}(center, axis / n, major_radius, minor_radius)
    end
end

"""
    TorusSpace(center::SVector{3,T}, axis::SVector{3,T}, major_radius::T, minor_radius::T) where {T<:AbstractFloat}

Outer constructor for [`TorusSpace`](@ref) (always `D == 3`), inferring `T`
from `center`. `axis` is normalized to a unit vector automatically.
"""
function TorusSpace(center::SVector{3,T}, axis::SVector{3,T}, major_radius::T, minor_radius::T) where {T<:AbstractFloat}
    return TorusSpace{3,T}(center, axis, major_radius, minor_radius)
end

"""
    signed_distance(t::TorusSpace{3,T}, p::AbstractVector) where {T} -> Real

Signed distance from `p` to the surface of torus `t`:
`sqrt((radial - major_radius)^2 + axial^2) - minor_radius`, where `radial`
and `axial` are the cylindrical coordinates of `p` relative to `t.center`
and `t.axis`. Negative inside, positive outside. See [`AbstractSpace`](@ref)
for the sign convention and the struct docstring for derivation and the
single-point degeneracy caveat.
"""
function signed_distance(t::TorusSpace{3,T}, p::AbstractVector) where {T}
    rel = p .- t.center
    axial = dot(rel, t.axis)
    radial = norm(rel .- axial .* t.axis)
    return sqrt((radial - t.major_radius)^2 + axial^2) - t.minor_radius
end

function Base.show(io::IO, t::TorusSpace{D,T}) where {D,T}
    print(io, "TorusSpace{$D,$T}(center=$(t.center), axis=$(t.axis), " *
              "major_radius=$(t.major_radius) μm, minor_radius=$(t.minor_radius) μm)")
end

# ============================================================================
# UnionSpace{D,T,N,S} and IntersectionSpace{D,T,N,S} — Smooth Combinators
# ============================================================================

"""
    UnionSpace{D,T<:AbstractFloat,N,S<:Tuple} <: AbstractSpace{D,T}

The SMOOTH UNION of `N` sub-shapes, representing the region INSIDE ANY of
them. Used to assemble complex, "organic" boundary geometries (§5.1) from
simple primitives — e.g. a multi-lobed cell as the union of several
[`SphereSpace`](@ref)s.

# Type Parameters
- `D`, `T`: Shared spatial dimensionality and precision of all sub-shapes.
- `N`: Number of sub-shapes (`length(spaces)`).
- `S<:Tuple`: The concrete tuple type of `spaces` (heterogeneous — each
  element may be a different `AbstractSpace{D,T}` subtype).

# Fields
- `spaces::S`: An `NTuple`-like `Tuple` of `N` sub-shapes, each an
  `AbstractSpace{D,T}`.
- `blend::T`: Smoothing sharpness `k` (μm⁻¹) passed to [`smooth_min`](@ref).
  Larger values approach a sharp boolean union; smaller values produce a
  smoothly-filleted junction between sub-shapes.

# Signed Distance
`signed_distance(u, p) = smooth_min( (signed_distance(s,p) for s in spaces), blend )`

# Examples
```julia
a = SphereSpace(SVector(-2.0,0.0,0.0), 3.0)
b = SphereSpace(SVector( 2.0,0.0,0.0), 3.0)
dumbbell = UnionSpace((a, b), 5.0)   # two fused spheres, smoothly joined
```
"""
struct UnionSpace{D,T<:AbstractFloat,N,S<:Tuple} <: AbstractSpace{D,T}
    spaces::S
    blend::T
end

"""
    UnionSpace(spaces::Tuple, blend::T) where {T<:AbstractFloat}

Outer constructor for [`UnionSpace`](@ref). Infers `D` from `spaces[1]` and
asserts that every element of `spaces` shares the same `{D,T}` as `spaces[1]`.

# Arguments
- `spaces`: A non-empty `Tuple` of `AbstractSpace{D,T}` sub-shapes.
- `blend`: Smoothing sharpness `k` (μm⁻¹), `> 0`.
"""
function UnionSpace(spaces::Tuple, blend::T) where {T<:AbstractFloat}
    N = length(spaces)
    @assert N >= 1 "UnionSpace requires at least one sub-shape."
    @assert blend > zero(T) "UnionSpace blend must be positive (got $blend)."
    D = space_dim(spaces[1])
    for s in spaces
        @assert space_dim(s) == D "All UnionSpace sub-shapes must share the same spatial dimension D=$D."
        @assert space_precision(s) == T "All UnionSpace sub-shapes must share precision T=$T (got $(space_precision(s)))."
    end
    return UnionSpace{D,T,N,typeof(spaces)}(spaces, blend)
end

"""
    signed_distance(u::UnionSpace{D,T,N}, p::AbstractVector) where {D,T,N} -> Real

Signed distance to the smooth union of `u.spaces`, computed as
`smooth_min(ds, u.blend)` where `ds[i] = signed_distance(u.spaces[i], p)`.
Negative inside (any sub-shape), positive outside (all sub-shapes).
"""
function signed_distance(u::UnionSpace{D,T,N}, p::AbstractVector) where {D,T,N}
    ds = ntuple(i -> signed_distance(u.spaces[i], p), N)
    return smooth_min(ds, u.blend)
end

"""
    IntersectionSpace{D,T<:AbstractFloat,N,S<:Tuple} <: AbstractSpace{D,T}

The SMOOTH INTERSECTION of `N` sub-shapes, representing the region INSIDE
ALL of them. The structural dual of [`UnionSpace`](@ref); used, for example,
to confine an agent to a lens-shaped region formed by the overlap of two
spheres, or (as in [`CylinderSpace`](@ref)) to cap an infinite shape with a
slab.

# Type Parameters
- `D`, `T`: Shared spatial dimensionality and precision of all sub-shapes.
- `N`: Number of sub-shapes (`length(spaces)`).
- `S<:Tuple`: The concrete tuple type of `spaces`.

# Fields
- `spaces::S`: An `NTuple`-like `Tuple` of `N` sub-shapes, each an
  `AbstractSpace{D,T}`.
- `blend::T`: Smoothing sharpness `k` (μm⁻¹) passed to [`smooth_max`](@ref).

# Signed Distance
`signed_distance(u, p) = smooth_max( (signed_distance(s,p) for s in spaces), blend )`
"""
struct IntersectionSpace{D,T<:AbstractFloat,N,S<:Tuple} <: AbstractSpace{D,T}
    spaces::S
    blend::T
end

"""
    IntersectionSpace(spaces::Tuple, blend::T) where {T<:AbstractFloat}

Outer constructor for [`IntersectionSpace`](@ref). See
[`UnionSpace(spaces, blend)`](@ref) for argument validation, which is
identical except for the resulting combination semantics.
"""
function IntersectionSpace(spaces::Tuple, blend::T) where {T<:AbstractFloat}
    N = length(spaces)
    @assert N >= 1 "IntersectionSpace requires at least one sub-shape."
    @assert blend > zero(T) "IntersectionSpace blend must be positive (got $blend)."
    D = space_dim(spaces[1])
    for s in spaces
        @assert space_dim(s) == D "All IntersectionSpace sub-shapes must share the same spatial dimension D=$D."
        @assert space_precision(s) == T "All IntersectionSpace sub-shapes must share precision T=$T (got $(space_precision(s)))."
    end
    return IntersectionSpace{D,T,N,typeof(spaces)}(spaces, blend)
end

"""
    signed_distance(u::IntersectionSpace{D,T,N}, p::AbstractVector) where {D,T,N} -> Real

Signed distance to the smooth intersection of `u.spaces`, computed as
`smooth_max(ds, u.blend)` where `ds[i] = signed_distance(u.spaces[i], p)`.
Negative inside (all sub-shapes), positive outside (any sub-shape).
"""
function signed_distance(u::IntersectionSpace{D,T,N}, p::AbstractVector) where {D,T,N}
    ds = ntuple(i -> signed_distance(u.spaces[i], p), N)
    return smooth_max(ds, u.blend)
end

# ============================================================================
# BoxSpace{D,T} — Analytical Piecewise Fallback (§5.2)
# ============================================================================

"""
    BoxSpace{D,T<:AbstractFloat} <: AbstractSpace{D,T}

An axis-aligned `D`-dimensional box (rectangle in 2D, rectangular cuboid /
cube in 3D), centered at `center` with per-axis half-widths `half_extent`.

# THE ANALYTICAL FALLBACK (§5.2)
Unlike every other shape in this file, `BoxSpace` does NOT rely on
`ForwardDiff`-differentiated SDF gradients for its [`boundary_force`](@ref).
A box's TRUE Euclidean SDF,

```
d = norm(max.(abs.(p - center) - half_extent, 0)) + min(0, max(abs.(p-center) - half_extent...))
```

has a gradient that is genuinely DISCONTINUOUS across edges and, at a corner,
involves differentiating `norm(v)` at `v = 0` — an operation that produces
`NaN` (a `0/0` indeterminate form) under forward-mode AD. Since corners are
precisely where colliding agents are most likely to be evaluated, relying on
AD here would risk simulation-halting `NaN` propagation at the worst possible
moment.

Instead, `BoxSpace` overrides [`boundary_force`](@ref) directly: EACH SPATIAL
AXIS is checked independently for penetration past `±half_extent[d]`, and
contributes an INDEPENDENT, ORTHOGONAL restoration force component along
that axis. The total force is the vector sum of these per-axis components.
This is exact (not an approximation), branch-based, and entirely free of AD —
see [`boundary_force(::BoxSpace, ...)`](@ref) for the implementation.

`signed_distance` IS still provided (using the formula above) for diagnostics
and `is_inside` checks, where its corner non-smoothness is immaterial.

# Fields
- `center::SVector{D,T}`: Center of the box, in μm.
- `half_extent::SVector{D,T}`: Per-axis half-widths, in μm. All components
  must be positive. For a cube/square, set every component equal.

# Examples
```julia
# A cubic cell of side length 10 μm, centered at the origin:
cell = BoxSpace(SVector(0.0,0.0,0.0), SVector(5.0,5.0,5.0))

# A flattened, disc-like rectangular slab:
slab = BoxSpace(SVector(0.0,0.0,0.0), SVector(10.0,10.0,0.5))
```
"""
struct BoxSpace{D,T<:AbstractFloat} <: AbstractSpace{D,T}
    center::SVector{D,T}
    half_extent::SVector{D,T}

    function BoxSpace{D,T}(center::SVector{D,T}, half_extent::SVector{D,T}) where {D,T<:AbstractFloat}
        @assert D isa Int && D > 0 "Spatial dimension D must be a positive Int (got $D)."
        @assert all(half_extent .> zero(T)) "BoxSpace half_extent components must all be positive (got $half_extent)."
        return new{D,T}(center, half_extent)
    end
end

"""
    BoxSpace(center::SVector{D,T}, half_extent::SVector{D,T}) where {D,T<:AbstractFloat}

Outer constructor for [`BoxSpace`](@ref), inferring `{D,T}` from `center`.
"""
BoxSpace(center::SVector{D,T}, half_extent::SVector{D,T}) where {D,T<:AbstractFloat} = BoxSpace{D,T}(center, half_extent)

"""
    signed_distance(b::BoxSpace{D,T}, p::AbstractVector) where {D,T} -> Real

The exact Euclidean signed distance from `p` to the surface of box `b`,
negative inside and positive outside (see [`AbstractSpace`](@ref)).

Computed as `outside_distance + inside_distance`, where `outside_distance`
is the Euclidean norm of the per-axis OUTWARD penetrations (zero if `p` is
inside on every axis) and `inside_distance` is the (non-positive) distance
from `p` to the NEAREST face when `p` is fully inside.

!!! warning "Not used for force computation"
    This function is provided for diagnostics and [`is_inside`](@ref) checks
    only. [`boundary_force`](@ref) for `BoxSpace` uses a dedicated,
    AD-free, per-axis routine instead — see the struct docstring.
"""
function signed_distance(b::BoxSpace{D,T}, p::AbstractVector) where {D,T}
    # Per-axis signed penetration past the box faces (positive = outside that
    # axis's slab, negative = inside with that much clearance).
    q = abs.(p .- b.center) .- b.half_extent

    zero_val = zero(eltype(q))
    # Euclidean distance contributed by axes where `p` is OUTSIDE (q > 0).
    outside_distance = sqrt(sum(x -> max(x, zero_val)^2, q))
    # Clearance to the nearest face when `p` is inside on every axis
    # (non-positive; zero if `p` is outside on at least one axis).
    inside_distance = min(zero_val, maximum(q))

    return outside_distance + inside_distance
end

"""
    boundary_force(box::BoxSpace{D,T}, p::SVector{D,T}, stiffness::T) where {D,T} -> SVector{D,T}

The AD-FREE, per-axis analytical restoring force for [`BoxSpace`](@ref)
(§5.2). For each spatial axis `d`:

1. Compute the signed offset `rel = p[d] - center[d]`.
2. Compute the penetration `excess = |rel| - half_extent[d]`.
3. If `excess > 0` (the agent has breached this axis's face), contribute a
   force component `-stiffness * excess * sign(rel)` along axis `d` — i.e. a
   harmonic restoring force pointing back toward `center[d]`, with magnitude
   proportional to the penetration depth.
4. If `excess <= 0` (no violation on this axis), contribute zero.

The returned vector is the sum of these independent per-axis components.
Note that a point breaching MULTIPLE faces simultaneously (i.e. near or past
a corner/edge) correctly receives a non-zero, well-defined restoring
contribution from EACH violated axis — exactly the orthogonal restoration
behavior described in §5.2 — with no `norm`/gradient evaluation at the
corner itself.

# Arguments
- `box`: The confining `BoxSpace{D,T}`.
- `p`: The point's current position, `SVector{D,T}`, in μm.
- `stiffness`: The restoring force constant, in pN/μm.

# Returns
The total restoring force `SVector{D,T}`, in pN. Zero if `p` is strictly
inside `box` on every axis.

# Units
`p`: μm. `stiffness`: pN/μm. Result: pN.
"""
function boundary_force(box::BoxSpace{D,T}, p::SVector{D,T}, stiffness::T) where {D,T}
    components = ntuple(D) do d
        rel = p[d] - box.center[d]
        excess = abs(rel) - box.half_extent[d]
        if excess > zero(T)
            return -stiffness * excess * sign(rel)
        else
            return zero(T)
        end
    end
    return SVector{D,T}(components)
end

function Base.show(io::IO, b::BoxSpace{D,T}) where {D,T}
    print(io, "BoxSpace{$D,$T}(center=$(b.center), half_extent=$(b.half_extent) μm)")
end

# ============================================================================
# Generic AbstractSpace Interface: is_inside, sdf_gradient, boundary_force
# ============================================================================

"""
    is_inside(space::AbstractSpace{D,T}, p::AbstractVector) where {D,T} -> Bool

Return `true` if `p` lies inside (or exactly on the boundary of) `space`,
i.e. `signed_distance(space, p) <= 0`. See [`AbstractSpace`](@ref) for the
sign convention.

# Arguments
- `space`: Any `AbstractSpace{D,T}`.
- `p`: A point, `SVector{D,T}` (or compatible `AbstractVector`), in μm.

# Returns
`true` if `p` is inside or on the boundary; `false` if `p` is strictly
outside.
"""
function is_inside(space::AbstractSpace{D,T}, p::AbstractVector) where {D,T}
    return signed_distance(space, p) <= zero(T)
end

"""
    sdf_gradient(space::AbstractSpace{D,T}, p::SVector{D,T}) where {D,T} -> SVector{D,T}

Compute `∇(signed_distance)(p)`, the gradient of `space`'s signed distance
field at `p`, via forward-mode automatic differentiation (`ForwardDiff.jl`).

Because every `signed_distance` method in this file is implemented purely
with smooth, generically-typed arithmetic (`norm`, `dot`, `abs`, `sqrt`,
`exp`, `log`, broadcasting), `ForwardDiff.Dual` numbers propagate correctly
through `signed_distance(space, p)` for any `space::AbstractSpace{D,T}`
EXCEPT [`BoxSpace`](@ref), which defines its own AD-free
[`boundary_force`](@ref) and should not need this function.

# Arguments
- `space`: Any smooth `AbstractSpace{D,T}` (Sphere, Cylinder, Torus, Union,
  Intersection).
- `p`: The point at which to evaluate the gradient, `SVector{D,T}`, in μm.

# Returns
`∇d(p)`, an `SVector{D,T}` pointing in the direction of locally INCREASING
signed distance (i.e. the outward normal direction near the boundary), with
units of (dimensionless distance-per-distance) — i.e. `T`.

!!! note "Gradient magnitude"
    Away from degenerate points, `‖∇d(p)‖ ≈ 1` for true (un-blended) SDFs.
    For [`UnionSpace`](@ref)/[`IntersectionSpace`](@ref)/[`CylinderSpace`](@ref)
    with finite `blend`, the magnitude may deviate slightly from 1 near
    blended junctions; [`boundary_force`](@ref) re-normalizes by
    `‖∇d(p)‖` to recover a unit outward normal regardless.
"""
function sdf_gradient(space::AbstractSpace{D,T}, p::SVector{D,T}) where {D,T}
    g = ForwardDiff.gradient(x -> signed_distance(space, x), p)
    return SVector{D,T}(g)
end

"""
    boundary_force(space::AbstractSpace{D,T}, p::SVector{D,T}, stiffness::T) where {D,T} -> SVector{D,T}

Compute the harmonic boundary restoring force on a point at position `p`
confined by `space`, with restoring stiffness `stiffness` (pN/μm).

# Default (SDF-based) Implementation
For any `space` with a smooth `signed_distance` (i.e. anything except
[`BoxSpace`](@ref), which provides its own override — see
[`boundary_force(::BoxSpace, ...)`](@ref)):

1. Compute `d = signed_distance(space, p)`.
2. If `d <= 0` (inside or on the boundary), return the zero vector — NO
   restoring force is applied to agents that have not breached the boundary.
3. Otherwise (`d > 0`, a breach of depth `d`), compute the unit outward
   normal `n̂ = ∇d(p) / ‖∇d(p)‖` via [`sdf_gradient`](@ref), and return the
   harmonic restoring force `-stiffness * d * n̂` — i.e. a force of magnitude
   `stiffness * d` (pN) directed back toward the interior along the local
   surface normal.

# Arguments
- `space`: The confining `AbstractSpace{D,T}`.
- `p`: The point's current position, `SVector{D,T}`, in μm.
- `stiffness`: The restoring force constant, in pN/μm.

# Returns
The restoring force, `SVector{D,T}`, in pN. Zero if `p` is inside `space`.

# Units
`p`: μm. `stiffness`: pN/μm. `d`: μm. Result (`stiffness * d`): pN.

!!! note "Degenerate gradient guard"
    If `‖∇d(p)‖ == 0` (a true degenerate point of the SDF — see, e.g., the
    single-point caveats in [`SphereSpace`](@ref) and [`TorusSpace`](@ref)
    docstrings), this function returns the zero vector rather than dividing
    by zero. Such points lie deep in a shape's interior and are not expected
    to coincide with `d > 0` (a boundary breach) in practice.
"""
function boundary_force(space::AbstractSpace{D,T}, p::SVector{D,T}, stiffness::T) where {D,T}
    d = signed_distance(space, p)

    # No force applied while inside (or exactly on) the boundary.
    d <= zero(T) && return zero(SVector{D,T})

    g = sdf_gradient(space, p)
    gnorm = norm(g)

    # Guard against division by zero at degenerate SDF points (see docstring).
    gnorm == zero(T) && return zero(SVector{D,T})

    n_hat = g / gnorm
    # Harmonic restoring force: magnitude `stiffness * d`, directed inward
    # (opposite to the outward normal `n_hat`).
    return (-stiffness * d) * n_hat
end

# ============================================================================
# Batch Application: PointSystem Integration (§8, Step 4)
# ============================================================================

"""
    apply_boundary_forces!(ps::PointSystem{D,T,AT}, space::AbstractSpace{D,T}, stiffness::T) where {D,T,AT}

Accumulate boundary restoring forces (per [`boundary_force`](@ref)) into
`ps.forces` for every ACTIVE point in `ps`, implementing the "Boundary
Constraints Evaluation" stage of the Integrated Simulation Loop (§8, Step 4).

For each `i` with `ps.active[i] == true`:

```
p = SVector(ps.positions[1][i], ..., ps.positions[D][i])
f = boundary_force(space, p, stiffness)
ps.forces[d][i] += f[d]   for d in 1:D
```

Inactive slots (`ps.active[i] == false`) are skipped entirely, consistent
with the Masked Pre-allocation architecture (§2.2): pre-allocated headroom
never participates in force accumulation.

# Arguments
- `ps`: The [`PointSystem{D,T,AT}`](@ref) whose `forces` field is updated
  IN-PLACE (additively — this function does NOT zero `ps.forces` first;
  callers are expected to zero forces at the start of each integration step
  before accumulating contributions from all force-field terms).
- `space`: The confining `AbstractSpace{D,T}` (must share `{D,T}` with `ps`).
- `stiffness`: The restoring force constant, in pN/μm.

# Returns
`ps`, mutated in-place, for chaining convenience.

!!! note "Reference CPU implementation"
    This function is a straightforward serial loop over `1:ps.capacity`,
    provided as the canonical reference implementation of the per-point
    boundary force mathematics. `Core/Kernels.jl` (Phase 6) will provide a
    `KernelAbstractions.@kernel` equivalent for multi-threaded CPU / GPU
    execution; the underlying math (`boundary_force`) is identical and is
    defined once, here.

!!! warning "GPU scalar indexing"
    As written, this function performs scalar reads/writes on
    `ps.positions`, `ps.forces`, and `ps.active`, which is efficient for
    `AT = Vector{T}` (CPU) but would trigger slow scalar-indexing fallbacks
    for `AT = CuArray{T,1}`. For GPU-backed `PointSystem`s, prefer the
    forthcoming `Kernels.jl` kernel over this function.

# Examples
```julia
ps = PointSystem{3,Float64,Vector{Float64}}(100)
cell = SphereSpace(SVector(0.0,0.0,0.0), 5.0)
apply_boundary_forces!(ps, cell, 100.0)   # stiffness = 100 pN/μm
```
"""
function apply_boundary_forces!(ps::PointSystem{D,T,AT}, space::AbstractSpace{D,T}, stiffness::T) where {D,T,AT}
    for i in 1:ps.capacity
        ps.active[i] || continue

        p = SVector{D,T}(ntuple(d -> ps.positions[d][i], D))
        f = boundary_force(space, p, stiffness)

        for d in 1:D
            ps.forces[d][i] += f[d]
        end
    end
    return ps
end
