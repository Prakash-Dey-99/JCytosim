#=
================================================================================
 IO/Parser.jl  —  J-Cytosim TOML Configuration Parser & Simulation Builder
================================================================================

 MODULE PURPOSE
 --------------
 This file implements the complete pipeline for constructing a `SimulationEngine`
 from a human-readable TOML configuration file. A J-Cytosim simulation is fully
 specified by a `.toml` file containing five categories of information:

   1. Simulation control (D, precision, dt, feature flags)
   2. Physical constants (temperature, viscosity)
   3. Confinement geometry (BoxSpace, SphereSpace, etc.)
   4. Fiber and motor species definitions + population counts
   5. Output configuration (HDF5 trajectory, VTK series, CSV stats)

 The primary entry point is [`parse_simulation`](@ref), which reads a TOML file
 and returns a fully initialized `(engine, writers)` tuple ready for `run!`:

     engine, writers = parse_simulation("my_simulation.toml")
     run!(engine, 100_000; callbacks = make_trajectory_callback.(writers))
     close_trajectory!.(writers)


 TOML FORMAT REFERENCE
 ──────────────────────
 A minimal valid configuration file:

 ```toml
 [simulation]
 D  = 3
 dt = 1.0e-5

 [space]
 type        = "BoxSpace"
 half_extent = [5.0, 5.0, 5.0]

 [[fiber_species]]
 name               = "actin"
 stretch_stiffness  = 5000.0
 bending_rigidity   = 0.073
 segment_rest_length = 0.1
 drag_coefficient   = 0.001
 steric_radius      = 0.004

 [[fiber_populations]]
 species    = "actin"
 count      = 50
 n_segments = 10
 geometry   = "straight_random"
 ```

 All sections, their fields, and their defaults are documented in the
 intermediate config struct docstrings below. An example file covering all
 fields can be generated via [`write_example_config`](@ref).


 GEOMETRY MODES
 ──────────────
 Fibers are placed using one of these `geometry` keywords:

   "straight_random"  — random position and direction; fiber placed entirely
                        within the confining space (rejection sampling, up to
                        1000 attempts per fiber).
   "straight_x"       — fibers aligned with the +x axis at random YZ positions.
   "straight_y"       — fibers aligned with the +y axis at random XZ positions.
   "straight_z"       — fibers aligned with the +z axis at random XY positions.
   "random_coil"      — Kratky–Porod WLC conformation: tangent diffuses with
                        step variance `h/L_p` where `L_p = κ/kBT`.
   "bundle_x"         — straight fibers packed in a tight bundle along +x.


 FIBER STRIDE POLICY
 ────────────────────
 Each fiber species may have different `n_segments`. The global `stride` of the
 `FiberSystem` (the fixed slot width per fiber) is set to:

     stride = max_n_segments + STRIDE_PADDING

 where `STRIDE_PADDING = 4` headroom slots allow elongation without resizing.
 All populations share this single stride, so the `PointSystem` capacity is:

     ps.capacity = n_total_fibers × stride


 MOTOR HANDLE COUNT (N)
 ───────────────────────
 `ComplexSystem{D,T,N,AT}` requires `N` (handles per complex) as a compile-time
 type parameter. The parser reads `n_handles` from each `[[motor_species]]` and
 sets `N = maximum(n_handles)`. If no motor species are defined, `N = 2`
 (allowing future motor addition without recompilation).

================================================================================
=#

using StaticArrays
using LinearAlgebra
using Random

# ============================================================================
# Imports
# ============================================================================

# Julia's built-in TOML parser (available since Julia 1.6)
import TOML

# ============================================================================
# ConfigError — Typed Exception for Configuration Failures
# ============================================================================

"""
    ConfigError <: Exception

Exception thrown by the parser when a required TOML field is missing,
has the wrong type, or violates a physical or structural constraint.

# Fields
- `message::String`: Human-readable error description.
- `key::String`: The TOML key path that triggered the error
  (e.g. `"fiber_species[1].stretch_stiffness"`).

# Examples
```julia
try
    engine, _ = parse_simulation("bad_config.toml")
catch e
    e isa ConfigError && println("Config error at (e.key): (e.message)")
end
```
"""
struct ConfigError <: Exception
    message :: String
    key     :: String
end

function Base.showerror(io::IO, e::ConfigError)
    print(io, "ConfigError at '$(e.key)': $(e.message)")
end

# ============================================================================
# TOML Field Access Helpers
# ============================================================================

const STRIDE_PADDING = 4   # extra stride slots per fiber for future elongation

"""
    _require(d::Dict, key::String, ::Type{V}, context::String="") where {V} -> V

Read a REQUIRED field `key` from TOML dict `d`, converting to type `V`.
Throws `ConfigError` if the key is absent or cannot be converted.

# Arguments
- `d`: The TOML `Dict{String,Any}` for the current section.
- `key`: The field name to look up.
- `V`: The target Julia type (e.g. `Float64`, `Int`, `String`, `Bool`).
- `context`: Optional section name for error messages (e.g. `"[simulation]"`).
"""
function _require(d::Dict, key::String, ::Type{V}, context::String = "") where {V}
    haskey(d, key) || throw(ConfigError("Required field '$key' is missing.", "$(context).$key"))
    val = d[key]
    try
        return V(val)
    catch
        throw(ConfigError("Field '$key' must be convertible to $V (got $(typeof(val)): $val).",
                           "$(context).$key"))
    end
end

"""
    _optional(d::Dict, key::String, ::Type{V}, default::V, context::String="") where {V} -> V

Read an OPTIONAL field `key` from TOML dict `d`. Returns `default` if absent.
Throws `ConfigError` if present but cannot be converted to `V`.
"""
function _optional(d::Dict, key::String, ::Type{V}, default::V, context::String = "") where {V}
    haskey(d, key) || return default
    val = d[key]
    try
        return V(val)
    catch
        throw(ConfigError("Field '$key' must be convertible to $V (got $(typeof(val)): $val).",
                           "$(context).$key"))
    end
end

"""
    _require_vec(d::Dict, key::String, ::Type{V}, n::Int, context::String="") -> Vector{V}

Read a REQUIRED vector field of exact length `n` from `d[key]`, converting
each element to type `V`. Throws `ConfigError` if absent, wrong length, or
unconvertible.
"""
function _require_vec(d::Dict, key::String, ::Type{V}, n::Int, context::String = "") where {V}
    haskey(d, key) || throw(ConfigError("Required vector field '$key' is missing.", "$(context).$key"))
    arr = d[key]
    arr isa AbstractArray || throw(ConfigError("Field '$key' must be an array.", "$(context).$key"))
    length(arr) == n || throw(ConfigError(
        "Field '$key' must have length $n (got $(length(arr))).", "$(context).$key"))
    try
        return V[V(x) for x in arr]
    catch
        throw(ConfigError("All elements of '$key' must be convertible to $V.", "$(context).$key"))
    end
end

# ============================================================================
# Intermediate Config Structs
# ============================================================================

"""
    SimulationConfig

Parsed `[simulation]` TOML section.

# Fields
- `D::Int`: Spatial dimension (`2` or `3`). Default: `3`.
- `precision::String`: Numeric precision (`"Float64"` or `"Float32"`). Default: `"Float64"`.
- `dt::Float64`: Integration timestep [s]. Required.
- `boundary_stiffness::Float64`: Confinement penalty stiffness [pN/μm]. Default: `1000.0`.
- `use_thermal::Bool`: Enable Brownian noise. Default: `true`.
- `use_sterics::Bool`: Enable excluded-volume repulsion. Default: `true`.
- `use_kinetics::Bool`: Enable stochastic motor kinetics. Default: `true`.
- `seed_solver::Int`: RNG seed for thermal noise (SolverCache). Default: `12345`.
- `seed_kinetic::Int`: RNG seed for Gillespie SSA (KineticCache). Default: `67890`.
- `kinetic_event_capacity::Int`: Initial KMC event buffer size. Default: `2048`.
"""
struct SimulationConfig
    D                     :: Int
    precision             :: String
    dt                    :: Float64
    boundary_stiffness    :: Float64
    use_thermal           :: Bool
    use_sterics           :: Bool
    use_kinetics          :: Bool
    seed_solver           :: Int
    seed_kinetic          :: Int
    kinetic_event_capacity :: Int
end

"""
    PhysicsConfig

Parsed `[physics]` TOML section.

# Fields
- `temperature::Float64`: Temperature [K]. Default: `310.0` (physiological).
- `viscosity::Float64`: Cytoplasmic viscosity [pN·s/μm²]. Default: `0.01`.
"""
struct PhysicsConfig
    temperature :: Float64
    viscosity   :: Float64
end

"""
    FiberSpeciesConfig

One parsed `[[fiber_species]]` entry.

# Fields
- `name::String`: Unique species identifier. Referenced by `[[fiber_populations]]`.
- `stretch_stiffness::Float64`: Hookean stretch constant [pN/μm].
- `bending_rigidity::Float64`: Bending rigidity κ [pN·μm²].
- `segment_rest_length::Float64`: Rest length per segment h [μm].
- `drag_coefficient::Float64`: Per-node drag γ [pN·s/μm].
- `steric_radius::Float64`: Excluded-volume radius [μm].
"""
struct FiberSpeciesConfig
    name                :: String
    stretch_stiffness   :: Float64
    bending_rigidity    :: Float64
    segment_rest_length :: Float64
    drag_coefficient    :: Float64
    steric_radius       :: Float64
end

"""
    FiberPopulationConfig

One parsed `[[fiber_populations]]` entry.

# Fields
- `species::String`: Name of the fiber species (must match a `[[fiber_species]]` name).
- `count::Int`: Number of fibers in this population.
- `n_segments::Int`: Number of segments per fiber (`n_segments + 1` nodes).
- `geometry::String`: Placement mode (`"straight_random"`, `"straight_x"`,
  `"straight_y"`, `"straight_z"`, `"random_coil"`, `"bundle_x"`). Default: `"straight_random"`.
"""
struct FiberPopulationConfig
    species    :: String
    count      :: Int
    n_segments :: Int
    geometry   :: String
end

"""
    MotorSpeciesConfig

One parsed `[[motor_species]]` entry.

# Fields
- `name::String`: Unique species identifier.
- `k_on::Float64`: Per-site binding rate [s⁻¹].
- `k_off_0::Float64`: Zero-force unbinding rate [s⁻¹].
- `k_step_0::Float64`: Zero-load stepping rate [s⁻¹].
- `F_detach::Float64`: Bell detachment force [pN].
- `F_stall::Float64`: Stall force [pN].
- `step_size::Float64`: Step distance [μm].
- `binding_radius::Float64`: Capture radius [μm].
- `directionality::Int`: `+1` (plus-end) or `-1` (minus-end) or `0` (non-directional).
- `link_stiffness::Float64`: Motor stalk spring constant [pN/μm].
- `motor_drag::Float64`: Motor body drag coefficient [pN·s/μm].
- `n_handles::Int`: Number of binding handles per complex. Default: `2`.
"""
struct MotorSpeciesConfig
    name            :: String
    k_on            :: Float64
    k_off_0         :: Float64
    k_step_0        :: Float64
    F_detach        :: Float64
    F_stall         :: Float64
    step_size       :: Float64
    binding_radius  :: Float64
    directionality  :: Int
    link_stiffness  :: Float64
    motor_drag      :: Float64
    n_handles       :: Int
end

"""
    MotorPopulationConfig

One parsed `[[motor_populations]]` entry.

# Fields
- `species::String`: Motor species name (must match a `[[motor_species]]` entry).
- `count::Int`: Number of motor complexes in this population.
"""
struct MotorPopulationConfig
    species :: String
    count   :: Int
end

"""
    StericsConfig

Parsed `[steric]` TOML section.

# Fields
- `stiffness::Float64`: Global steric repulsion constant [pN/μm]. Default: `500.0`.
- `exclusion_depth::Int`: Bond-exclusion depth. Default: `2`.
"""
struct StericsConfig
    stiffness       :: Float64
    exclusion_depth :: Int
end

"""
    OutputConfig

Parsed `[output]` TOML section.

# Fields
- `trajectory_file::String`: Path for primary trajectory output. Default: `""` (disabled).
- `format::String`: Trajectory format (`"hdf5"`, `"vtk"`, `"xyz"`, `"csv"`). Default: `"hdf5"`.
- `frame_interval::Int`: Steps between trajectory frames. Default: `100`.
- `stats_file::String`: Path for CSV statistics output. Default: `""` (disabled).
- `stats_interval::Int`: Steps between stats rows. Default: `50`.
- `include_forces::Bool`: Write forces to trajectory. Default: `false`.
- `include_velocities::Bool`: Write velocities to trajectory. Default: `true`.
- `checkpoint_dir::String`: Directory for checkpoint files. Default: `""` (disabled).
- `checkpoint_interval::Int`: Steps between checkpoints. Default: `10000`.
"""
struct OutputConfig
    trajectory_file     :: String
    format              :: String
    frame_interval      :: Int
    stats_file          :: String
    stats_interval      :: Int
    include_forces      :: Bool
    include_velocities  :: Bool
    checkpoint_dir      :: String
    checkpoint_interval :: Int
end

# ============================================================================
# Section Parsers
# ============================================================================

function _parse_simulation(d::Dict) :: SimulationConfig
    ctx = "[simulation]"
    D    = _optional(d, "D",    Int,    3,        ctx)
    prec = _optional(d, "precision", String, "Float64", ctx)
    D in (2, 3) || throw(ConfigError("D must be 2 or 3 (got $D).", "$ctx.D"))
    prec in ("Float64", "Float32") || throw(ConfigError(
        "precision must be 'Float64' or 'Float32' (got '$prec').", "$ctx.precision"))
    return SimulationConfig(
        D,
        prec,
        _require(d, "dt", Float64, ctx),
        _optional(d, "boundary_stiffness",     Float64, 1000.0, ctx),
        _optional(d, "use_thermal",            Bool,    true,   ctx),
        _optional(d, "use_sterics",            Bool,    true,   ctx),
        _optional(d, "use_kinetics",           Bool,    true,   ctx),
        _optional(d, "seed_solver",            Int,     12345,  ctx),
        _optional(d, "seed_kinetic",           Int,     67890,  ctx),
        _optional(d, "kinetic_event_capacity", Int,     2048,   ctx),
    )
end

function _parse_physics(d::Dict) :: PhysicsConfig
    ctx = "[physics]"
    return PhysicsConfig(
        _optional(d, "temperature", Float64, 310.0, ctx),
        _optional(d, "viscosity",   Float64, 0.01,  ctx),
    )
end

function _parse_fiber_species_entry(d::Dict, idx::Int) :: FiberSpeciesConfig
    ctx = "[[fiber_species]][$idx]"
    return FiberSpeciesConfig(
        _require(d, "name",               String,  ctx),
        _require(d, "stretch_stiffness",  Float64, ctx),
        _require(d, "bending_rigidity",   Float64, ctx),
        _require(d, "segment_rest_length",Float64, ctx),
        _require(d, "drag_coefficient",   Float64, ctx),
        _require(d, "steric_radius",      Float64, ctx),
    )
end

function _parse_fiber_population_entry(d::Dict, idx::Int,
                                        species_names::Set{String}) :: FiberPopulationConfig
    ctx = "[[fiber_populations]][$idx]"
    sp  = _require(d, "species",    String, ctx)
    sp in species_names || throw(ConfigError(
        "species '$sp' not found in [[fiber_species]] (known: $(collect(species_names))).", "$ctx.species"))
    return FiberPopulationConfig(
        sp,
        _require(d, "count",      Int,    ctx),
        _require(d, "n_segments", Int,    ctx),
        _optional(d, "geometry",  String, "straight_random", ctx),
    )
end

function _parse_motor_species_entry(d::Dict, idx::Int) :: MotorSpeciesConfig
    ctx = "[[motor_species]][$idx]"
    return MotorSpeciesConfig(
        _require(d, "name",            String,  ctx),
        _require(d, "k_on",            Float64, ctx),
        _require(d, "k_off_0",         Float64, ctx),
        _optional(d, "k_step_0",       Float64, 0.0,    ctx),
        _require(d, "F_detach",        Float64, ctx),
        _optional(d, "F_stall",        Float64, 1e9,    ctx),
        _optional(d, "step_size",      Float64, 0.008,  ctx),
        _require(d, "binding_radius",  Float64, ctx),
        _optional(d, "directionality", Int,     1,      ctx),
        _require(d, "link_stiffness",  Float64, ctx),
        _require(d, "motor_drag",      Float64, ctx),
        _optional(d, "n_handles",      Int,     2,      ctx),
    )
end

function _parse_motor_population_entry(d::Dict, idx::Int,
                                        species_names::Set{String}) :: MotorPopulationConfig
    ctx = "[[motor_populations]][$idx]"
    sp  = _require(d, "species", String, ctx)
    sp in species_names || throw(ConfigError(
        "species '$sp' not found in [[motor_species]].", "$ctx.species"))
    return MotorPopulationConfig(sp, _require(d, "count", Int, ctx))
end

function _parse_steric(d::Dict) :: StericsConfig
    ctx = "[steric]"
    return StericsConfig(
        _optional(d, "stiffness",       Float64, 500.0, ctx),
        _optional(d, "exclusion_depth", Int,     2,     ctx),
    )
end

function _parse_output(d::Dict) :: OutputConfig
    ctx = "[output]"
    return OutputConfig(
        _optional(d, "trajectory_file",     String, "",       ctx),
        _optional(d, "format",              String, "hdf5",   ctx),
        _optional(d, "frame_interval",      Int,    100,      ctx),
        _optional(d, "stats_file",          String, "",       ctx),
        _optional(d, "stats_interval",      Int,    50,       ctx),
        _optional(d, "include_forces",      Bool,   false,    ctx),
        _optional(d, "include_velocities",  Bool,   true,     ctx),
        _optional(d, "checkpoint_dir",      String, "",       ctx),
        _optional(d, "checkpoint_interval", Int,    10_000,   ctx),
    )
end

function _parse_space_config(d::Dict, D::Int) :: Dict{String,Any}
    haskey(d, "space") || throw(ConfigError("Missing required section [space].", "space"))
    sd = d["space"]
    haskey(sd, "type") || throw(ConfigError("Missing required field 'type' in [space].", "space.type"))
    return sd
end

# ============================================================================
# Space Construction
# ============================================================================

"""
    _build_space(sd::Dict, D::Int, T::Type) -> AbstractSpace{D,T}

Construct the confinement space from the `[space]` TOML section.

Supported types:
- `"BoxSpace"`: requires `half_extent = [lx, ly, lz]` (and optional `center`).
- `"SphereSpace"`: requires `radius` (scalar).
- `"CylinderSpace"`: requires `radius` and `length` (D=3 only).
"""
function _build_space(sd::Dict, D::Int, ::Type{T}) where {T<:AbstractFloat}
    space_type = sd["type"]
    ctx = "[space]"

    if space_type == "BoxSpace"
        he_raw = _require_vec(sd, "half_extent", Float64, D, ctx)
        he     = SVector{D,T}(T.(he_raw))
        center = if haskey(sd, "center")
            SVector{D,T}(T.(_require_vec(sd, "center", Float64, D, ctx)))
        else
            zero(SVector{D,T})
        end
        return BoxSpace{D,T}(center, he)

    elseif space_type == "SphereSpace"
        r = T(_require(sd, "radius", Float64, ctx))
        center = if haskey(sd, "center")
            SVector{D,T}(T.(_require_vec(sd, "center", Float64, D, ctx)))
        else
            zero(SVector{D,T})
        end
        return SphereSpace{D,T}(center, r)

    elseif space_type == "CylinderSpace"
        D == 3 || throw(ConfigError("CylinderSpace requires D=3.", "$ctx.type"))
        r = T(_require(sd, "radius", Float64, ctx))
        l = T(_require(sd, "length", Float64, ctx))
        return CylinderSpace{D,T}(zero(SVector{D,T}), r, l)

    else
        throw(ConfigError("Unknown space type '$space_type'. Supported: BoxSpace, SphereSpace, CylinderSpace.", "$ctx.type"))
    end
end

# ============================================================================
# Fiber Geometry Initialization
# ============================================================================

"""
    _random_point_in_space(space::AbstractSpace{D,T}, rng::AbstractRNG) where {D,T}
        -> SVector{D,T}

Return a uniformly random point guaranteed to lie within `space`.
Uses rejection sampling (up to 10_000 draws). Throws `ConfigError` if the
space is very thin and sampling keeps failing.
"""
function _random_point_in_space(space::AbstractSpace{D,T}, rng::AbstractRNG) where {D,T}
    for _ in 1:10_000
        candidate = _random_point_in_bounding_box(space, rng)
        is_inside(space, candidate) && return candidate
    end
    throw(ConfigError("Could not place a point inside the space after 10,000 attempts. Check space dimensions.", "geometry"))
end

# Dispatch: generate a point inside the bounding box of different space types.
function _random_point_in_bounding_box(space::BoxSpace{D,T}, rng::AbstractRNG) where {D,T}
    return SVector{D,T}(ntuple(d -> space.center[d] + (2*rand(rng, T)-1) * space.half_extent[d], Val(D)))
end

function _random_point_in_bounding_box(space::SphereSpace{D,T}, rng::AbstractRNG) where {D,T}
    r = space.radius
    return SVector{D,T}(ntuple(d -> space.center[d] + (2*rand(rng, T)-1) * r, Val(D)))
end

function _random_point_in_bounding_box(space::AbstractSpace{D,T}, rng::AbstractRNG) where {D,T}
    # Generic fallback: return a point near the center with small random offset
    return SVector{D,T}(ntuple(_ -> (2*rand(rng, T)-1) * T(1.0), Val(D)))
end

"""
    _random_unit_vector(D::Int, T::Type, rng::AbstractRNG) -> SVector{D,T}

Generate a uniformly distributed random unit vector in D dimensions using
the standard Gaussian normalization method (no directional bias).
"""
function _random_unit_vector(D::Int, ::Type{T}, rng::AbstractRNG) where {T}
    v = SVector{D,T}(ntuple(_ -> randn(rng, T), D))
    n = norm(v)
    n < T(1e-12) && return _random_unit_vector(D, T, rng)   # retry if degenerate
    return v / n
end

"""
    _axis_unit_vector(D::Int, T::Type, axis::Int) -> SVector{D,T}

Return the unit vector along the given axis index (1=x, 2=y, 3=z).
"""
function _axis_unit_vector(D::Int, ::Type{T}, axis::Int) where {T}
    return SVector{D,T}(ntuple(d -> d == axis ? one(T) : zero(T), D))
end

"""
    _geometry_straight(n_segs::Int, h::T, direction::SVector{D,T}, origin::SVector{D,T})
        -> Vector{SVector{D,T}}

Compute the node positions for a straight fiber with `n_segs+1` nodes,
starting at `origin` and extending along `direction` with segment length `h`.
"""
function _geometry_straight(n_segs::Int, h::T, direction::SVector{D,T},
                              origin::SVector{D,T}) where {D,T}
    n_nodes = n_segs + 1
    positions = Vector{SVector{D,T}}(undef, n_nodes)
    for j in 1:n_nodes
        positions[j] = origin + T(j - 1) * h * direction
    end
    return positions
end

"""
    _geometry_random_coil(n_segs::Int, h::T, kBT::T, kappa::T,
                           D::Int, rng::AbstractRNG) -> Vector{SVector{D,T}}

Generate a Kratky–Porod worm-like chain conformation for a fiber of `n_segs`
segments with rest length `h` and bending rigidity `kappa` [pN·μm²] at
thermal energy `kBT` [pN·μm].

The tangent at each step is rotated by a random angle drawn from
`N(0, sqrt(h / L_p))` in each of the `D-1` perpendicular directions, where
`L_p = kappa / kBT` [μm] is the persistence length. The resulting chain
has the correct WLC statistics: `⟨cos θ(s)⟩ = exp(-s/L_p)`.

The chain is CENTERED at the origin after generation; the caller translates
it to the desired position.

# Returns
`Vector{SVector{D,T}}` of `n_segs+1` node positions, centered at origin.
"""
function _geometry_random_coil(n_segs::Int, h::T, kBT::T, kappa::T,
                                 D::Int, rng::AbstractRNG) where {T}
    L_p = kappa / kBT          # persistence length [μm]
    σ_θ = sqrt(h / L_p)        # angular std dev per step (WLC)

    n_nodes = n_segs + 1
    positions = Vector{SVector{D,T}}(undef, n_nodes)
    positions[1] = zero(SVector{D,T})

    # Start with a random initial tangent.
    t = _random_unit_vector(D, T, rng)

    for j in 2:n_nodes
        # Perturb tangent: add Gaussian noise in D-1 perpendicular directions.
        # For D=3: use two perpendicular random axes in the plane ⊥ to t.
        # For D=2: one perpendicular axis.
        t = _perturb_tangent(t, σ_θ, D, rng)
        positions[j] = positions[j-1] + h * t
    end

    # Center the chain at the origin.
    centroid = sum(positions) / T(n_nodes)
    return [p - centroid for p in positions]
end

"""
    _perturb_tangent(t::SVector{D,T}, σ::T, D::Int, rng) -> SVector{D,T}

Apply a small random rotation to unit tangent `t` with angular std dev `σ`
in each transverse direction, then renormalize. Uses Gram-Schmidt to find
perpendicular basis vectors.
"""
function _perturb_tangent(t::SVector{D,T}, σ::T, dim::Int, rng::AbstractRNG) where {D,T}
    # Optional safety check to ensure the SVector dimension matches the passed integer
    @assert dim == D "Dimension mismatch: SVector is $(D)D, but dim argument is $dim"

    # Build a Gram-Schmidt orthonormal frame: {t, e1 [, e2]} where e1 ⊥ t (and e2 ⊥ t, e1).
    e1 = _find_perp(t, D, T)
    δ1 = σ * randn(rng, T)
    new_t = t + δ1 * e1

    if D == 3
        e2   = cross_3d(t, e1)   # e2 = t × e1, already unit (t,e1 orthonormal)
        δ2   = σ * randn(rng, T)
        new_t = new_t + δ2 * e2
    end

    n = norm(new_t)
    return n < T(1e-12) ? t : new_t / n   # renormalize; fall back to original if degenerate
end

"""Find a unit vector perpendicular to `t` using Gram-Schmidt."""
function _find_perp(t::SVector{D,T}, ::Int, ::Type{T}) where {D,T}
    # Pick the axis with the smallest |dot| with t, then Gram-Schmidt orthogonalize.
    best = argmin(abs(t[d]) for d in 1:D)
    e    = SVector{D,T}(ntuple(d -> d == best ? one(T) : zero(T), Val(D)))
    proj = dot(e, t) * t
    perp = e - proj
    n    = norm(perp)
    return n < T(1e-12) ? e : perp / n
end

"""3D cross product for SVector{3,T}."""
function cross_3d(a::SVector{3,T}, b::SVector{3,T}) where {T}
    return SVector{3,T}(
        a[2]*b[3] - a[3]*b[2],
        a[3]*b[1] - a[1]*b[3],
        a[1]*b[2] - a[2]*b[1],
    )
end

"""
    _try_place_fiber(n_segs, h, geometry, D, T, space, rng, kBT, kappa)
        -> Vector{SVector{D,T}}

Generate node positions for one fiber using `geometry` mode, ensuring the
fiber lies within `space`. Uses rejection sampling for random geometries
(up to 500 attempts). Returns the list of node positions.
"""
function _try_place_fiber(n_segs::Int, h::T, geometry::String,
                           ::Int, ::Type{T},
                           space::AbstractSpace{D,T},
                           rng::AbstractRNG, kBT::T, kappa::T,
                           axis::Int = 1) where {D,T}

    for attempt in 1:500

        positions = if geometry == "straight_random"
            direction = _random_unit_vector(D, T, rng)
            # Place center of fiber at a random interior point, offset to fit entire fiber.
            fiber_half = T(n_segs) * h / 2
            origin_c   = _random_point_in_space(space, rng)
            origin     = origin_c - fiber_half * direction
            _geometry_straight(n_segs, h, direction, origin)

        elseif geometry in ("straight_x", "straight_y", "straight_z")
            ax = geometry == "straight_x" ? 1 : geometry == "straight_y" ? 2 : 3
            ax = min(ax, D)
            direction  = _axis_unit_vector(D, T, ax)
            origin_c   = _random_point_in_space(space, rng)
            fiber_half = T(n_segs) * h / 2
            # Zero out the component along the fiber axis so the center is transverse.
            center_t = origin_c - origin_c[ax] * direction
            origin   = center_t - fiber_half * direction
            _geometry_straight(n_segs, h, direction, origin)

        elseif geometry == "bundle_x"
            # Pack fibers tightly along x with small y/z offsets from the center.
            direction = _axis_unit_vector(D, T, 1)
            origin_c  = _random_point_in_space(space, rng)
            origin    = origin_c - T(n_segs) * h / 2 * direction
            _geometry_straight(n_segs, h, direction, origin)

        elseif geometry == "random_coil"
            chain = _geometry_random_coil(n_segs, h, kBT, kappa, D, rng)
            # Translate chain centroid to a random interior point.
            center = _random_point_in_space(space, rng)
            [p + center for p in chain]

        else
            throw(ConfigError("Unknown geometry '$geometry'. Supported: straight_random, straight_x, straight_y, straight_z, random_coil, bundle_x.", "fiber_populations.geometry"))
        end

        # Check that ALL nodes are inside the space.
        all(is_inside(space, p) for p in positions) && return positions
    end

    # If we exhausted retries, warn and place along the central axis as a fallback.
    @warn "Could not place fiber with geometry='$geometry' inside space after 500 attempts. Using center fallback."
    direction = _axis_unit_vector(D, T, 1)
    origin    = SVector{D,T}(ntuple(d -> d == 1 ? -T(n_segs)*h/2 : zero(T), Val(D)))
    return _geometry_straight(n_segs, h, direction, origin)
end

# ============================================================================
# System Allocation & Population
# ============================================================================

"""
    _write_fiber_to_pool!(ps, fs, fiber_slot, node_positions, n_segs, h, κ, type_id_val)

Write one fiber's node positions into the global point pool, activate the
fiber slot and its node slots, and set the fiber's physical parameters.

# Arguments
- `fiber_slot`: 1-based index in `FiberSystem` for this fiber.
- `node_positions`: `Vector{SVector{D,T}}` of `n_segs+1` positions [μm].
- `n_segs`, `h`, `κ`: Segments, rest length [μm], rigidity [pN·μm²].
- `type_id_val`: Int32 species ID for this fiber.
"""
function _write_fiber_to_pool!(
        ps           :: PointSystem{D,T,AT},
        fs           :: FiberSystem{D,T,AT},
        fiber_slot   :: Int,
        node_positions :: Vector{SVector{D,T}},
        n_segs       :: Int,
        h            :: T,
        κ            :: T,
        type_id_val  :: Int32,
) where {D,T,AT}
    n_nodes = n_segs + 1
    base    = (fiber_slot - 1) * fs.stride   # 0-based CSR base

    for j in 1:n_nodes
        g  = base + j   # 1-based global pool index
        p  = node_positions[j]
        for d in 1:D
            ps.positions[d][g] = p[d]
            ps.forces[d][g]    = zero(T)
            ps.velocities[d][g] = zero(T)
        end
        ps.active[g] = true
        ps.n_active  += 1
    end

    # Fiber metadata.
    fs.rigidity[fiber_slot]    = κ
    fs.rest_length[fiber_slot] = h
    fs.n_points[fiber_slot]    = Int32(n_nodes)
    fs.type_id[fiber_slot]     = type_id_val
    fs.active[fiber_slot]      = true
    fs.n_active                += 1
end

"""
    _populate_fibers!(ps, fs, fiber_populations, fiber_species_map, space, rng, kBT)

Initialize ALL fiber populations, placing fibers in `ps` and `fs` using
the configured geometry mode.

# Arguments
- `fiber_species_map`: `Dict{String, (species_idx::Int, cfg::FiberSpeciesConfig)}`.
"""
function _populate_fibers!(
        ps               :: PointSystem{D,T,AT},
        fs               :: FiberSystem{D,T,AT},
        fiber_populations :: Vector{FiberPopulationConfig},
        fiber_species_map :: Dict{String, Tuple{Int, FiberSpeciesConfig}},
        space            :: AbstractSpace{D,T},
        rng              :: AbstractRNG,
        kBT              :: T,
) where {D,T,AT}
    fiber_slot = 0   # running 1-based fiber slot index

    for pop in fiber_populations
        (species_idx, sp_cfg) = fiber_species_map[pop.species]
        h    = T(sp_cfg.segment_rest_length)
        κ    = T(sp_cfg.bending_rigidity)
        tid  = Int32(species_idx)

        for _ in 1:pop.count
            fiber_slot += 1
            fiber_slot > fs.capacity && error("Fiber slot overflow: capacity=$(fs.capacity). This should not happen.")

            node_positions = _try_place_fiber(
                pop.n_segments, h, pop.geometry, D, T,
                space, rng, kBT, κ,
            )

            _write_fiber_to_pool!(ps, fs, fiber_slot, node_positions,
                                   pop.n_segments, h, κ, tid)
        end
    end
end

"""
    _populate_motors!(cs, motor_populations, motor_species_map, space, rng)

Initialize all motor complex populations with random positions within `space`
and all handles unbound (== 0).
"""
function _populate_motors!(
        cs               :: ComplexSystem{D,T,N,AT},
        motor_populations :: Vector{MotorPopulationConfig},
        motor_species_map :: Dict{String, Tuple{Int, MotorSpeciesConfig}},
        space            :: AbstractSpace{D,T},
        rng              :: AbstractRNG,
) where {D,T,N,AT}
    cx_slot = 0

    for pop in motor_populations
        (species_idx, _) = motor_species_map[pop.species]

        for _ in 1:pop.count
            cx_slot += 1
            cx_slot > cs.capacity && error("Complex slot overflow.")

            # Place motor body at a random interior point.
            p = _random_point_in_space(space, rng)
            for d in 1:D
                cs.positions[d][cx_slot] = p[d]
            end

            # All handles start unbound (zero).
            cs.handles[cx_slot]   = ntuple(_ -> Int32(0), Val(N))
            cs.active[cx_slot]    = true
            cs.n_active          += 1
        end
    end
end

# ============================================================================
# Parameter Struct Construction from Config
# ============================================================================

function _build_fiber_type_params(fiber_species::Vector{FiberSpeciesConfig}, ::Type{T}) where {T}
    return [FiberTypeParameters{T}(
        stretch_stiffness = T(s.stretch_stiffness),
        steric_radius     = T(s.steric_radius),
    ) for s in fiber_species]
end

function _build_fiber_solver_params(fiber_species::Vector{FiberSpeciesConfig}, ::Type{T}) where {T}
    return [FiberSolverParameters{T}(drag_coefficient = T(s.drag_coefficient))
            for s in fiber_species]
end

function _build_motor_kinetic_params(motor_species::Vector{MotorSpeciesConfig}, ::Type{T}) where {T}
    return [MotorKineticParameters{T}(
        k_on           = T(m.k_on),
        k_off_0        = T(m.k_off_0),
        k_step_0       = T(m.k_step_0),
        F_detach       = T(m.F_detach),
        F_stall        = T(m.F_stall),
        step_size      = T(m.step_size),
        binding_radius = T(m.binding_radius),
        directionality = Int8(m.directionality),
    ) for m in motor_species]
end

function _build_motor_solver_params(motor_species::Vector{MotorSpeciesConfig}, ::Type{T}) where {T}
    return [MotorSolverParameters{T}(
        link_stiffness   = T(m.link_stiffness),
        drag_coefficient = T(m.motor_drag),
    ) for m in motor_species]
end

# ============================================================================
# Output Writer Construction
# ============================================================================

"""
    _build_writers(output_cfg, D, T, callbacks_out) -> Vector{AsyncTrajectoryWriter}

Construct all configured `AsyncTrajectoryWriter` instances and populate
`callbacks_out` with ready-to-use callback closures for `Engine.run!`.

# Returns
`Vector{AsyncTrajectoryWriter}` (may be empty if no output is configured).
"""
function _build_writers(output_cfg::OutputConfig, D::Int, ::Type{T},
                         callbacks_out::Vector{Function}) where {T}
    writers = AsyncTrajectoryWriter[]

    if !isempty(output_cfg.trajectory_file)
        fmt_sym = Symbol("FMT_" * uppercase(output_cfg.format))
        fmt     = getfield(@__MODULE__, fmt_sym)
        w = build_trajectory_writer(
            output_cfg.trajectory_file, fmt, D, T;
            include_forces     = output_cfg.include_forces,
            include_velocities = output_cfg.include_velocities,
        )
        push!(writers, w)
        push!(callbacks_out, make_trajectory_callback(w;
            every = max(1, output_cfg.frame_interval)))
    end

    if !isempty(output_cfg.stats_file)
        sw = build_trajectory_writer(output_cfg.stats_file, FMT_CSV, D, T)
        push!(writers, sw)
        push!(callbacks_out, make_stats_callback(sw))
    end

    if !isempty(output_cfg.checkpoint_dir)
        push!(callbacks_out, make_checkpoint_callback(
            output_cfg.checkpoint_dir;
            every_n_callbacks = output_cfg.checkpoint_interval,
        ))
    end

    return writers
end

# ============================================================================
# parse_simulation — Top-Level Entry Point
# ============================================================================

"""
    parse_simulation(filepath::AbstractString)
        -> Tuple{SimulationEngine, Vector{AsyncTrajectoryWriter}, Vector{Function}}

Read a J-Cytosim TOML configuration file at `filepath`, construct and
initialize a `SimulationEngine`, set up all configured output writers, and
return a ready-to-run tuple.

# Arguments
- `filepath`: Path to the `.toml` configuration file.

# Returns
`(engine, writers, callbacks)`:
- `engine::SimulationEngine`: Fully initialized, ready for `step!` / `run!`.
- `writers::Vector{AsyncTrajectoryWriter}`: All open output writers (HDF5,
  VTK, XYZ). Pass to `close_trajectory!` after `run!` completes.
- `callbacks::Vector{Function}`: Ready-made callback closures for `run!`,
  pre-configured with the frame intervals from `[output]`.

# Typical Usage
```julia
engine, writers, callbacks = parse_simulation("sim.toml")

run!(engine, 100_000;
     callbacks         = callbacks,
     callback_interval = 1,     # callbacks gate their own frequency internally
     verbose           = true)

close_trajectory!.(writers)
println(engine_summary(engine))
```

# Throws
- `ConfigError` for any missing required field, type mismatch, unknown
  species reference, or unsupported geometry mode.
- `SystemError` if the TOML file cannot be opened.

# See Also
[`parse_config_dict`](@ref) — for constructing an engine from a `Dict` (e.g.
built programmatically rather than read from disk).
[`write_example_config`](@ref) — generate a template `.toml` file.
"""
function parse_simulation(filepath::AbstractString)
    isfile(filepath) || throw(SystemError("Cannot open config file: $filepath"))
    d = TOML.parsefile(filepath)
    basedir = dirname(abspath(filepath))
    return parse_config_dict(d; basedir)
end

"""
    parse_config_dict(d::Dict; basedir::String = ".") -> (engine, writers, callbacks)

Construct a `SimulationEngine` from a pre-parsed TOML dictionary `d`.
Equivalent to [`parse_simulation`](@ref) but accepts a `Dict{String,Any}`
directly, allowing programmatic config construction without a file.

# Arguments
- `d`: A `Dict{String,Any}` with the same structure as a TOML config file.
- `basedir`: Base directory for resolving relative output paths. Default: `"."`.

# Returns
`(engine, writers, callbacks)` — same as `parse_simulation`.

# Examples
```julia
d = Dict(
    "simulation" => Dict("D"=>3, "dt"=>1e-5),
    "space"      => Dict("type"=>"BoxSpace", "half_extent"=>[5.0,5.0,5.0]),
    "fiber_species"     => [Dict("name"=>"actin", "stretch_stiffness"=>5000.0,
        "bending_rigidity"=>0.073, "segment_rest_length"=>0.1,
        "drag_coefficient"=>0.001, "steric_radius"=>0.004)],
    "fiber_populations" => [Dict("species"=>"actin","count"=>20,"n_segments"=>10)],
)
engine, writers, callbacks = parse_config_dict(d)
```
"""
function parse_config_dict(d::Dict; basedir::String = ".")

    # ── 1. Parse all sections into typed intermediate structs ────────────────
    sim_cfg  = _parse_simulation(get(d, "simulation", Dict{String,Any}()))
    phys_cfg = _parse_physics(get(d, "physics", Dict{String,Any}()))
    steric_cfg = _parse_steric(get(d, "steric", Dict{String,Any}()))
    output_cfg = _parse_output(get(d, "output", Dict{String,Any}()))

    space_dict   = _parse_space_config(d, sim_cfg.D)

    raw_fsp = get(d, "fiber_species", Dict[])
    raw_fpo = get(d, "fiber_populations", Dict[])
    raw_msp = get(d, "motor_species", Dict[])
    raw_mpo = get(d, "motor_populations", Dict[])

    fiber_species_arr = [_parse_fiber_species_entry(e, i) for (i, e) in enumerate(raw_fsp)]
    fiber_species_names = Set(s.name for s in fiber_species_arr)
    fiber_pop_arr = [_parse_fiber_population_entry(e, i, fiber_species_names)
                     for (i, e) in enumerate(raw_fpo)]

    motor_species_arr = [_parse_motor_species_entry(e, i) for (i, e) in enumerate(raw_msp)]
    motor_species_names = Set(s.name for s in motor_species_arr)
    motor_pop_arr = [_parse_motor_population_entry(e, i, motor_species_names)
                     for (i, e) in enumerate(raw_mpo)]

    isempty(fiber_species_arr) && throw(ConfigError("At least one [[fiber_species]] entry is required.", "fiber_species"))
    isempty(fiber_pop_arr) && throw(ConfigError("At least one [[fiber_populations]] entry is required.", "fiber_populations"))

    # ── 2. Resolve types D and T ─────────────────────────────────────────────
    D = sim_cfg.D
    T = sim_cfg.precision == "Float32" ? Float32 : Float64
    AT = Vector{T}

    # ── 3. Compute derived dimensions ────────────────────────────────────────
    total_fibers  = sum(p.count for p in fiber_pop_arr; init=0)
    max_n_segs    = maximum(p.n_segments for p in fiber_pop_arr; init=1)
    stride        = max_n_segs + 1 + STRIDE_PADDING   # n_segs+1 nodes + headroom
    ps_capacity   = total_fibers * stride
    fs_capacity   = total_fibers

    total_motors  = isempty(motor_pop_arr) ? 0 : sum(p.count for p in motor_pop_arr)
    N             = isempty(motor_species_arr) ? 2 : maximum(m.n_handles for m in motor_species_arr)
    N             = max(N, 1)   # N must be ≥ 1

    # ── 4. Allocate data systems ──────────────────────────────────────────────
    ps = PointSystem{D,T,AT}(ps_capacity)
    fs = FiberSystem{D,T,AT}(fs_capacity, stride)
    cs = ComplexSystem{D,T,N,AT}(max(total_motors, 1))   # at least 1 slot

    # ── 5. Build space ────────────────────────────────────────────────────────
    space = _build_space(space_dict, D, T)

    # ── 6. Build physical constants ───────────────────────────────────────────
    kB  = T(1.380649e-23 * 1e12 / 1e6)   # Boltzmann in pN·μm/K = 1.38e-11 pN·μm/K
    kBT = kB * T(phys_cfg.temperature)   # thermal energy at simulation temperature [pN·μm]
    pc  = PhysicalConstants{T}(kBT = kBT, temperature = T(phys_cfg.temperature),
                                viscosity = T(phys_cfg.viscosity))

    # ── 7. Initialize fiber geometry ──────────────────────────────────────────
    seed_geom = sim_cfg.seed_solver ⊻ 0xf00d1234   # independent RNG for geometry
    rng       = Random.Xoshiro(UInt64(seed_geom))

    fiber_species_map = Dict{String, Tuple{Int, FiberSpeciesConfig}}(
        s.name => (i, s) for (i, s) in enumerate(fiber_species_arr)
    )
    _populate_fibers!(ps, fs, fiber_pop_arr, fiber_species_map, space, rng, kBT)

    # ── 8. Initialize motor complexes ─────────────────────────────────────────
    if !isempty(motor_pop_arr)
        motor_species_map = Dict{String, Tuple{Int, MotorSpeciesConfig}}(
            s.name => (i, s) for (i, s) in enumerate(motor_species_arr)
        )
        _populate_motors!(cs, motor_pop_arr, motor_species_map, space, rng)
    end

    # ── 9. Build parameter struct arrays ─────────────────────────────────────
    fiber_type_params    = _build_fiber_type_params(fiber_species_arr, T)
    fiber_solver_params  = _build_fiber_solver_params(fiber_species_arr, T)
    motor_kinetic_params = isempty(motor_species_arr) ?
        [MotorKineticParameters{T}(k_on=0.0, k_off_0=1.0, k_step_0=0.0, F_detach=1.0,
            F_stall=Inf, step_size=0.01, binding_radius=0.05)] :
        _build_motor_kinetic_params(motor_species_arr, T)
    motor_solver_params  = isempty(motor_species_arr) ?
        [MotorSolverParameters{T}(link_stiffness=0.3, drag_coefficient=1e-3)] :
        _build_motor_solver_params(motor_species_arr, T)

    type_ids_complex = Int32.(ones(Int, max(total_motors, 1)))   # all type 1 by default
    if !isempty(motor_pop_arr)
        motor_species_map2 = Dict{String,Int}(s.name => i for (i,s) in enumerate(motor_species_arr))
        slot = 0
        for pop in motor_pop_arr
            tid = motor_species_map2[pop.species]
            for _ in 1:pop.count
                slot += 1
                type_ids_complex[slot] = Int32(tid)
            end
        end
    end

    # ── 10. Build steric parameters ───────────────────────────────────────────
    steric_params = StericsParameters{T}(
        steric_stiffness = T(steric_cfg.stiffness),
        max_cutoff       = maximum(p.steric_radius for p in fiber_type_params),
        exclusion_depth  = steric_cfg.exclusion_depth,
    )

    # ── 11. Construct engine ──────────────────────────────────────────────────
    engine = build_engine(
        ps, fs, cs, space,
        fiber_type_params, fiber_solver_params,
        motor_kinetic_params, motor_solver_params,
        steric_params, pc;
        type_ids_complex   = type_ids_complex,
        dt                 = T(sim_cfg.dt),
        boundary_stiffness = T(sim_cfg.boundary_stiffness),
        use_thermal_noise  = sim_cfg.use_thermal,
        use_steric_forces  = sim_cfg.use_sterics,
        use_kinetics       = sim_cfg.use_kinetics,
        rng_seed_solver        = sim_cfg.seed_solver,
        rng_seed_kinetic       = sim_cfg.seed_kinetic,
        kinetic_capacity   = sim_cfg.kinetic_event_capacity,
    )

    # ── 12. Set up output writers ─────────────────────────────────────────────
    callbacks = Function[]
    writers   = _build_writers(output_cfg, D, T, callbacks)

    return (engine, writers, callbacks)
end

# ============================================================================
# Config Validation
# ============================================================================

"""
    validate_config(filepath::AbstractString) -> Bool

Parse and structurally validate a TOML configuration file WITHOUT constructing
the engine (no memory allocation). Prints all detected errors and returns
`true` if valid, `false` if any errors are found.

Useful as a pre-flight check before launching a long simulation.

# Examples
```julia
if validate_config("sim.toml")
    engine, writers, cbs = parse_simulation("sim.toml")
    run!(engine, 100_000; callbacks=cbs)
else
    println("Fix the config before running.")
end
```
"""
function validate_config(filepath::AbstractString) :: Bool
    isfile(filepath) || (println("ERROR: File not found: $filepath"); return false)
    d = try
        TOML.parsefile(filepath)
    catch e
        println("TOML parse error: ", e)
        return false
    end

    errors = String[]
    warnings = String[]

    # Required: [simulation].dt
    sim_d = get(d, "simulation", Dict{String,Any}())
    haskey(sim_d, "dt") || push!(errors, "Missing required field [simulation].dt")

    # Required: [space].type
    sp_d = get(d, "space", Dict{String,Any}())
    haskey(sp_d, "type") || push!(errors, "Missing required section [space] or field [space].type")

    # Required: at least one fiber species and population
    fsp = get(d, "fiber_species", Dict[])
    fpo = get(d, "fiber_populations", Dict[])
    isempty(fsp) && push!(errors, "At least one [[fiber_species]] entry is required.")
    isempty(fpo) && push!(errors, "At least one [[fiber_populations]] entry is required.")

    # Check each fiber species has required fields
    for (i, s) in enumerate(fsp)
        for req in ("name", "stretch_stiffness", "bending_rigidity",
                     "segment_rest_length", "drag_coefficient", "steric_radius")
            haskey(s, req) || push!(errors, "[[fiber_species]][$i] missing required field '$req'")
        end
        if haskey(s, "segment_rest_length") && get(s, "segment_rest_length", 0) <= 0
            push!(errors, "[[fiber_species]][$i].segment_rest_length must be positive")
        end
    end

    # Check population species references
    known_fsp = Set(get(s, "name", "") for s in fsp)
    for (i, p) in enumerate(fpo)
        sp = get(p, "species", "")
        sp in known_fsp || push!(errors, "[[fiber_populations]][$i].species='$sp' not found in [[fiber_species]]")
        get(p, "count", 0) > 0 || push!(errors, "[[fiber_populations]][$i].count must be positive")
        get(p, "n_segments", 0) > 0 || push!(errors, "[[fiber_populations]][$i].n_segments must be positive")
    end

    # Physics warnings
    phys = get(d, "physics", Dict{String,Any}())
    get(phys, "temperature", 310.0) < 0 && push!(errors, "[physics].temperature must be positive")
    get(phys, "viscosity", 0.01) <= 0   && push!(errors, "[physics].viscosity must be positive")

    println("Config validation: $filepath")
    for w in warnings; println("  WARNING: ", w); end
    for e in errors;   println("  ERROR:   ", e); end
    if isempty(errors)
        println("  ✓ No errors found ($(length(warnings)) warnings).")
        return true
    else
        println("  ✗ $(length(errors)) error(s) found.")
        return false
    end
end

# ============================================================================
# write_example_config — Template Generator
# ============================================================================

"""
    write_example_config(filepath::String; D::Int=3, n_fibers::Int=50,
                          n_motors::Int=20, include_motors::Bool=true)

Write a complete, annotated example J-Cytosim TOML configuration file to
`filepath`. The generated file is a valid simulation configuration that can
be run directly, and serves as a starting point for customization.

# Arguments
- `filepath`: Output path (e.g. `"example_sim.toml"`).
- `D`: Spatial dimension to use in the example (2 or 3). Default: `3`.
- `n_fibers`: Number of example actin fibers. Default: `50`.
- `n_motors`: Number of example kinesin motors. Default: `20`.
- `include_motors`: If `false`, omit motor species/population sections. Default: `true`.

# Examples
```julia
write_example_config("my_first_sim.toml")
engine, writers, cbs = parse_simulation("my_first_sim.toml")
```
"""
function write_example_config(
        filepath      :: String;
        D             :: Int  = 3,
        n_fibers      :: Int  = 50,
        n_motors      :: Int  = 20,
        include_motors :: Bool = true,
)
    he = D == 3 ? "[5.0, 5.0, 5.0]" : "[5.0, 5.0]"
    open(filepath, "w") do io
        print(io, """
# J-Cytosim Configuration File — Generated by write_example_config
# All lengths in μm, forces in pN, time in s, energies in pN·μm.

[simulation]
D          = $D           # Spatial dimension (2 or 3)
precision  = "Float64"    # "Float64" (default) or "Float32" (GPU runs)
dt         = 1.0e-5       # Integration timestep [s]
boundary_stiffness = 1000.0  # Confinement penalty stiffness [pN/μm]
use_thermal  = true       # Brownian thermal noise
use_sterics  = true       # Excluded-volume repulsion
use_kinetics = true       # Stochastic motor kinetics
seed_solver  = 12345      # RNG seed for thermal noise
seed_kinetic = 67890      # RNG seed for Gillespie SSA

[physics]
temperature = 310.0       # Temperature [K] (physiological)
viscosity   = 0.01        # Cytoplasmic viscosity [pN·s/μm²]

[space]
type        = "BoxSpace"
half_extent = $he  # Half-side lengths [μm]

# ──────────────────────────────────────────────────────────────
# Fiber Species — define one [[fiber_species]] per filament type
# ──────────────────────────────────────────────────────────────
[[fiber_species]]
name                = "actin"
stretch_stiffness   = 5000.0     # Hookean spring constant [pN/μm]
bending_rigidity    = 0.073      # κ [pN·μm²]  (L_p ≈ 17 μm at 310K)
segment_rest_length = 0.100      # h [μm]  (100 nm per bead)
drag_coefficient    = 0.001      # γ per node [pN·s/μm]
steric_radius       = 0.004      # r_c [μm]  (4 nm actin diameter/2)

[[fiber_species]]
name                = "microtubule"
stretch_stiffness   = 1.0e5
bending_rigidity    = 22.0       # L_p ≈ 5300 μm
segment_rest_length = 0.100
drag_coefficient    = 0.019
steric_radius       = 0.012      # 12 nm MT radius

# ──────────────────────────────────────────────────────────────
# Fiber Populations
# ──────────────────────────────────────────────────────────────
[[fiber_populations]]
species    = "actin"
count      = $n_fibers     # Number of fibers
n_segments = 10            # Segments per fiber (n_segments+1 nodes)
geometry   = "straight_random"   # Options: straight_random, straight_x/y/z, random_coil, bundle_x
""")

        if include_motors
            print(io, """
# ──────────────────────────────────────────────────────────────
# Motor Species
# ──────────────────────────────────────────────────────────────
[[motor_species]]
name            = "kinesin"
k_on            = 5.0        # Per-site binding rate [s⁻¹]
k_off_0         = 1.0        # Zero-force unbinding rate [s⁻¹]
k_step_0        = 100.0      # Zero-load stepping rate [s⁻¹]
F_detach        = 3.0        # Bell detachment force [pN]
F_stall         = 6.0        # Stall force [pN]
step_size       = 0.008      # Step size [μm] (8 nm per step)
binding_radius  = 0.05       # Capture radius [μm]
directionality  = 1          # +1 = plus-end, -1 = minus-end, 0 = non-directional
link_stiffness  = 0.3        # Stalk spring constant [pN/μm]
motor_drag      = 0.002      # Motor body drag [pN·s/μm]
n_handles       = 2          # Handles per complex (N type parameter)

[[motor_populations]]
species = "kinesin"
count   = $n_motors

""")
        end

        print(io, """
[steric]
stiffness       = 500.0    # Global steric repulsion constant [pN/μm]
exclusion_depth = 2        # Bonded-pair exclusion depth

[output]
trajectory_file     = "output/trajectory.h5"   # "" to disable
format              = "hdf5"                    # "hdf5", "vtk", "xyz", "csv"
frame_interval      = 100                       # Steps between frames
stats_file          = "output/stats.csv"        # "" to disable
stats_interval      = 50
include_forces      = false
include_velocities  = true
checkpoint_dir      = "output/checkpoints/"    # "" to disable
checkpoint_interval = 10000
""")
    end

    @info "Example config written to: $filepath"
    return nothing
end
