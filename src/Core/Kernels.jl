#=
================================================================================
 Core/Kernels.jl  —  J-Cytosim KernelAbstractions.jl Parallel Kernel Layer
================================================================================

 MODULE PURPOSE
 --------------
 This file lifts the SERIAL reference implementations from Mechanics/ and
 Mechanics/Solvers.jl into PARALLEL, backend-agnostic compute kernels via
 KernelAbstractions.jl (KA). The kernels in this file execute identically on:
   - CPU (multi-threaded via Julia's task system)
   - CUDA GPU (via CUDA.jl backend)
   - ROCm GPU (via AMDGPU.jl backend)
   - Apple Metal (via Metal.jl backend)
   - Intel oneAPI (via oneAPI.jl backend)

 Every `@kernel` function in this file is prefixed with `_` to indicate it is
 an INTERNAL implementation detail. Users and the Engine (Core/Engine.jl) call
 the PUBLIC `launch_*!` wrappers and the PUBLIC `*_parallel!` dispatch
 functions defined at the bottom of this file.


 PARALLELISM MODEL
 -----------------
 The simulation has THREE natural levels of data parallelism, each exploited
 by a distinct kernel granularity:

 1. FIBER-LEVEL PARALLELISM (one work-item per fiber):
    Used by: `_elastic_stretch_kernel!`, `_elastic_bend_kernel!`,
             `_add_thermal_noise_kernel!`
    Each work-item handles all intra-fiber computation (inner segment/triplet
    loops) for a single fiber slot. Race-condition-free because each fiber owns
    an EXCLUSIVE contiguous block of `PointSystem` node indices (the fixed-
    stride CSR layout ensures no two fibers share a node).
    ndrange = fs.capacity

 2. NODE-LEVEL PARALLELISM (one work-item per global pool node):
    Used by: `_zero_forces_kernel!`, `_integrate_positions_kernel!`
    Each work-item handles exactly ONE global pool slot. Trivially race-free
    since each node has a unique global index.
    ndrange = ps.capacity

 3. COMPLEX-LEVEL PARALLELISM (one work-item per motor complex):
    Used by: `_motor_spring_kernel!`
    Each work-item handles all bound handles of ONE motor complex. REQUIRES
    ATOMIC OPERATIONS (`Atomix.@atomic`) when writing motor spring forces to
    `ps.forces`, because multiple complexes may be bound to the same fiber
    node (e.g. two motors both attached to node 42).
    ndrange = cs.capacity


 STERIC FORCES — CPU-ONLY IN PHASE 6
 ─────────────────────────────────────
 Steric (excluded-volume) force computation via CellListMap.jl (Phase 3B) is
 NOT parallelised via KA kernels in this file. CellListMap is multi-threaded
 internally on CPU (via Julia's threading system) but does not expose a KA
 interface. The GPU path for steric forces requires a separate GPU-native
 spatial hashing or linked-cell approach (e.g. using thrust::sort_by_key +
 CUDA Morton codes), which is left for a future Phase 6C.

 The `compute_steric_forces!` function from Sterics.jl is called directly by
 the Engine for all backends, including GPU. This means GPU simulations without
 steric forces run fully on-device, while simulations WITH steric forces
 require a CPU-GPU data transfer each step for steric computation. This trade-
 off is documented in the Engine.jl module header.


 @kernel FUNCTION DESIGN RULES
 ──────────────────────────────
 All `@kernel` functions in this file follow these rules for correctness
 across all KA backends:

 1. NO HEAP ALLOCATIONS inside kernel bodies. All temporaries use `SVector`
    (stack-allocated) or scalar registers.

 2. `@Const(arr)` annotation on READ-ONLY array arguments signals to KA that
    the array will not be mutated, enabling read-only texture cache usage on
    CUDA and better alias analysis on CPU.

 3. `@inbounds` is used for all array accesses whose safety is guaranteed by
    the KA work-item index arithmetic and the CSR layout invariants.

 4. EARLY RETURN on inactive slots: `active[i] || return`. KA compiles this to
    a GPU predicated skip — no thread divergence overhead beyond the mask check.

 5. `NTuple{D,AT}` arguments: passing D-dimensional coordinate tuples as
    NTuples works in KA because D is a compile-time type parameter. The
    compiler unrolls `ntuple(...)` and `for d in 1:D` loops into D independent
    register operations. On CUDA, each `AT = CuArray{T,1}` element of the
    tuple becomes a separate device pointer in the kernel's argument struct.

 6. `Val(D)` is used for compile-time-known `ntuple` calls inside kernels.
    This ensures the tuple construction is fully unrolled.


 CALLING CONVENTION
 ───────────────────
 Every `@kernel` function is called via its corresponding `launch_*!` wrapper:

     backend = KernelAbstractions.get_backend(arr)
     kernel  = _my_kernel!(backend, WORKGROUP_SIZE)
     kernel(arg1, arg2, …; ndrange = total_elements)
     KernelAbstractions.synchronize(backend)

 The `launch_*!` wrappers handle backend extraction, argument preparation
 (e.g. precomputing per-type parameter arrays), and synchronization. The
 `*_parallel!` public API functions call the appropriate `launch_*!` wrapper
 after verifying that the system is in a valid state.


 ATOMIC OPERATIONS
 ─────────────────
 `Atomix.@atomic` is used in `_motor_spring_kernel!` for force accumulation
 to `ps.forces`. On GPU, this compiles to `atomicAdd`. On CPU, it compiles to
 `Base.Threads.atomic_add!` or equivalent. This is the only kernel requiring
 atomics because motor-to-node relationships are many-to-one (multiple motors
 can share a node), while fiber node ownership is one-to-one-exclusive.


 THERMAL NOISE KERNEL DESIGN
 ────────────────────────────
 The `_add_thermal_noise_kernel!` reads from a PRE-GENERATED noise buffer
 (filled before kernel launch by `_fill_noise_buffer!` using the backend's
 native RNG: `randn!` on CPU, or `CUDA.randn!`/`AMDGPU.randn!` on GPU).
 This decouples RNG from the force kernel, enabling the noise generation to
 use the highly optimized GPU CURAND library rather than a sequential
 software RNG.

================================================================================
=#

using KernelAbstractions
using Atomix
using StaticArrays
using LinearAlgebra
using Random

# ============================================================================
# KernelConfig — Workgroup Size and Launch Configuration
# ============================================================================

"""
    KernelConfig

Immutable configuration struct specifying workgroup (block) sizes for each
kernel category. Workgroup size is the number of work-items per GPU
threadblock (CUDA) or per Julia task batch (CPU). The optimal value depends
on the hardware and the problem size.

# Fields
- `fiber_wg::Int`: Workgroup size for fiber-level kernels (stretch, bend,
  thermal noise). Default: `64`. Optimal when `n_fibers / 64` is large (many
  full threadblocks). Reduce to `32` for very small fiber counts; increase to
  `128` if occupancy profiling shows benefit.
- `node_wg::Int`: Workgroup size for node-level kernels (zero forces,
  integrate). Default: `256`. Larger values benefit node-level kernels
  because the per-WI work (one node) is lightweight, so more parallelism
  per block improves GPU utilization.
- `complex_wg::Int`: Workgroup size for complex-level kernels (motor spring).
  Default: `64`. Motor complexes are typically fewer than fiber nodes.

# Examples
```julia
cfg = KernelConfig()                         # all defaults
cfg = KernelConfig(fiber_wg=128, node_wg=512)
```
"""
struct KernelConfig
    fiber_wg   :: Int   # workgroup size for fiber-level kernels
    node_wg    :: Int   # workgroup size for node-level kernels
    complex_wg :: Int   # workgroup size for complex-level kernels
end

KernelConfig(;
    fiber_wg   :: Int = 64,
    node_wg    :: Int = 256,
    complex_wg :: Int = 64,
) = KernelConfig(fiber_wg, node_wg, complex_wg)

"""The default `KernelConfig` used by all `launch_*!` functions when not overridden."""
const DEFAULT_KERNEL_CONFIG = KernelConfig()

function Base.show(io::IO, cfg::KernelConfig)
    print(io, "KernelConfig(fiber_wg=$(cfg.fiber_wg), node_wg=$(cfg.node_wg), complex_wg=$(cfg.complex_wg))")
end

# ============================================================================
# Backend Utilities
# ============================================================================

"""
    get_backend(ps::PointSystem) -> KernelAbstractions.Backend

Extract the KernelAbstractions compute backend from the first position array
of a `PointSystem`. Returns `CPU()` for `Vector{T}`-backed systems and the
appropriate GPU backend (e.g. `CUDABackend()`) for GPU-backed systems.

Use this to determine whether to launch KA kernels or call serial functions.

# Examples
```julia
b = get_backend(ps)
b isa KernelAbstractions.CPU    # true for CPU-backed PointSystem
```
"""
@inline get_backend(ps::PointSystem) = KernelAbstractions.get_backend(ps.positions[1])

"""
    is_gpu_backend(backend::KernelAbstractions.Backend) -> Bool

Return `true` if `backend` is a GPU accelerator (i.e. NOT `CPU()`).
Used by `*_parallel!` dispatch functions to decide whether to use
KA kernels or call CellListMap-based serial routines.
"""
@inline is_gpu_backend(b::KernelAbstractions.Backend) = !(b isa KernelAbstractions.CPU)

"""
    _precompute_type_array(params, field::Symbol, n_types::Int, AT::Type) -> Vector

Extract a scalar field from a `Vector{<:SomeParameterStruct}` into a plain
`Vector{T}` (or `AT`) suitable for passing to KA kernels as a flat lookup
array. On GPU backends, this should subsequently be adapted to `CuArray`.

# Arguments
- `params`: `AbstractVector` of parameter structs (e.g. `FiberTypeParameters`).
- `field`: The field `Symbol` to extract (e.g. `:stretch_stiffness`).
- `n_types`: Number of species types (= `length(params)`).
- `AT`: The target array type (use `Vector{T}` for CPU, adapt for GPU).

# Returns
A `Vector{T}` of length `n_types` containing `getfield(params[i], field)`
for `i in 1:n_types`.

# Examples
```julia
k_s_arr = _precompute_type_array(fiber_type_params, :stretch_stiffness, 2, Vector{Float64})
# k_s_arr[1] = actin stiffness, k_s_arr[2] = MT stiffness
```
"""
function _precompute_type_array(
        params   :: AbstractVector,
        field    :: Symbol,
        n_types  :: Int,
        ::Type{V},
) where {V<:AbstractVector}
    T = eltype(V)
    arr = Vector{T}(undef, n_types)
    for i in 1:n_types
        arr[i] = T(getfield(params[i], field))
    end
    return arr
end

# ============================================================================
# Kernel 1: _zero_forces_kernel! — Parallel Force Buffer Zeroing
# ============================================================================

"""
    _zero_forces_kernel!(forces::NTuple{D,AT})

KernelAbstractions kernel that zeros the force buffer for a single global
pool slot. One work-item per capacity slot (both active and inactive).

Zeroing ALL capacity slots (not just active ones) in a single `ndrange`
pass is faster than masked zeroing, as each WI does exactly one `= zero(T)`
write per spatial dimension — no branching, optimal memory throughput.

# Arguments
- `forces`: `NTuple{D,AT}` — the SoA force buffer `ps.forces`. Each
  component array is zeroed independently in parallel.

# Kernel Index
`g = @index(Global, Linear)` — 1-based global pool slot index, in `1:ps.capacity`.

# Launch
`ndrange = ps.capacity`
"""
@kernel function _zero_forces_kernel!(forces::NTuple{D,AT}) where {D, T, AT<:AbstractArray{T}}
    g = @index(Global, Linear)   # 1-based global point pool slot

    # Zero all D force components for this slot — D scalar writes.
    @inbounds for d in 1:D
        forces[d][g] = zero(T)
    end
end

# ============================================================================
# Kernel 2: _elastic_stretch_kernel! — Parallel Hookean Stretching
# ============================================================================

"""
    _elastic_stretch_kernel!(forces, positions, n_points, rest_length, type_id,
                              fiber_active, stretch_k, stride)

KernelAbstractions kernel computing Hookean stretching forces for ALL segments
of a SINGLE fiber (work-item = fiber slot `i`). Inner loop over `n_points[i]-1`
segments is sequential WITHIN the WI, but all fibers execute in parallel.

Race-condition-free: each fiber's segments index exclusively into its CSR node
block `[(i-1)*stride+1, i*stride]`, guaranteed disjoint from all other fibers.

# Kernel Arguments
- `forces::NTuple{D,AT}`: SoA force buffer — ACCUMULATED (`+=`).
- `positions::NTuple{D,AT}`: SoA position buffer — read-only.
- `n_points::APT_I32`: Live node count per fiber (Int32 array).
- `rest_length::AT`: Per-fiber segment rest length `h` [μm].
- `type_id::APT_I32`: Per-fiber species type ID (Int32 array).
- `fiber_active::APT_Bool`: Per-fiber activity mask.
- `stretch_k::AT`: Per-type stretching stiffness array `k_s` [pN/μm],
  indexed as `stretch_k[type_id[i]]`.
- `stride::Int32`: Fixed node block width per fiber.

# Kernel Index
`i = @index(Global, Linear)` — 1-based fiber slot index, in `1:fs.capacity`.

# Launch
`ndrange = fs.capacity`
"""
@kernel function _elastic_stretch_kernel!(
        forces       :: NTuple{D, AT},
        @Const(positions :: NTuple{D, AT}),
        @Const(n_points  :: APT_I32),
        @Const(rest_length :: AT),
        @Const(type_id   :: APT_I32),
        @Const(fiber_active :: APT_Bool),
        @Const(stretch_k :: AT),
        stride       :: Int32,
) where {D, T, AT<:AbstractArray{T}, APT_I32<:AbstractArray{Int32}, APT_Bool<:AbstractArray{Bool}}

    i = @index(Global, Linear)   # fiber slot index (1-based)

    @inbounds begin
        # Only execute if the fiber is active
        if fiber_active[i]
            nₚ = Int(n_points[i])
            
            # Only execute if there are enough points to calculate stretch
            if nₚ > 1
                h   = rest_length[i]                         # [μm]
                k_s = stretch_k[Int(type_id[i])]             # [pN/μm]

                # Base offset: first node of fiber i is at global index `base + 1`.
                base = (i - 1) * Int(stride)   # 0-based

                for j in 1:(nₚ - 1)
                    idx_a = base + j        # 1-based global pool index of proximal node
                    idx_b = base + j + 1   # 1-based global pool index of distal node

                    # Read positions as SVector{D,T} via compile-time-unrolled ntuple.
                    p_a = SVector{D,T}(ntuple(d -> positions[d][idx_a], Val(D)))
                    p_b = SVector{D,T}(ntuple(d -> positions[d][idx_b], Val(D)))

                    # Hookean pair force — @inline, zero-allocation.
                    (F_a, F_b) = _stretch_force_pair(p_a, p_b, h, k_s)

                    # Accumulate forces — safe, no atomics needed (exclusive index range).
                    for d in 1:D
                        forces[d][idx_a] += F_a[d]
                        forces[d][idx_b] += F_b[d]
                    end
                end
            end
        end
    end   # @inbounds
end

# ============================================================================
# Kernel 3: _elastic_bend_kernel! — Parallel Discrete Curvature Bending
# ============================================================================

"""
    _elastic_bend_kernel!(forces, positions, n_points, rest_length, rigidity,
                           fiber_active, stride)

KernelAbstractions kernel computing the Cytosim-canonical discrete curvature
bending forces for all interior triplets of a SINGLE fiber (one WI per fiber).
Inner loop over `n_points[i]-2` triplets is sequential; all fibers parallel.

Implements `E_bend = (κ/2h) * Σ ‖C − 2B + A‖²` per locked decision A1.
Race-condition-free for the same CSR exclusivity argument as the stretch kernel.

# Kernel Arguments
- `forces::NTuple{D,AT}`: SoA force buffer — ACCUMULATED.
- `positions::NTuple{D,AT}`: SoA positions — read-only.
- `n_points::APT_I32`: Live node count per fiber.
- `rest_length::AT`: Per-fiber segment rest length `h` [μm].
- `rigidity::AT`: Per-fiber bending rigidity `κ` [pN·μm²].
- `fiber_active::APT_Bool`: Per-fiber activity mask.
- `stride::Int32`: Fixed block width.

# Kernel Index: `i` — fiber slot (1-based). Launch `ndrange = fs.capacity`.
"""
@kernel function _elastic_bend_kernel!(
        forces       :: NTuple{D, AT},
        @Const(positions :: NTuple{D, AT}),
        @Const(n_points  :: APT_I32),
        @Const(rest_length :: AT),
        @Const(rigidity  :: AT),
        @Const(fiber_active :: APT_Bool),
        stride       :: Int32,
) where {D, T, AT<:AbstractArray{T}, APT_I32<:AbstractArray{Int32}, APT_Bool<:AbstractArray{Bool}}

    i = @index(Global, Linear)

    @inbounds begin
        # Only execute if the fiber is active
        if fiber_active[i]
            nₚ = Int(n_points[i])
            
            # Need ≥ 3 nodes for any bending force
            if nₚ >= 3   
                κ     = rigidity[i]                      # [pN·μm²]
                h     = rest_length[i]                   # [μm]
                inv_h = one(T) / h                       # [μm⁻¹] — precomputed once per WI

                base = (i - 1) * Int(stride)   # 0-based CSR base for this fiber

                # Loop over (nₚ − 2) interior triplets: j is the 1-based LOCAL index
                # of the CENTRAL node within the fiber's block.
                for j in 2:(nₚ - 1)
                    idx_A = base + j - 1   # preceding node (1-based global)
                    idx_B = base + j       # central node   (1-based global)
                    idx_C = base + j + 1   # following node (1-based global)

                    p_A = SVector{D,T}(ntuple(d -> positions[d][idx_A], Val(D)))
                    p_B = SVector{D,T}(ntuple(d -> positions[d][idx_B], Val(D)))
                    p_C = SVector{D,T}(ntuple(d -> positions[d][idx_C], Val(D)))

                    # Bending force triplet — @inline kernel from Elasticity.jl.
                    (F_A, F_B, F_C) = _bending_force_triplet(p_A, p_B, p_C, κ, inv_h)

                    for d in 1:D
                        forces[d][idx_A] += F_A[d]
                        forces[d][idx_B] += F_B[d]
                        forces[d][idx_C] += F_C[d]
                    end
                end
            end
        end
    end   # @inbounds
end

# ============================================================================
# Kernel 4: _integrate_positions_kernel! — Parallel Euler Integration
# ============================================================================

"""
    _integrate_positions_kernel!(positions, velocities, forces, active_point,
                                  fiber_of_point, drag_coeffs_per_type, type_of_fiber,
                                  fiber_of_point, dt)

KernelAbstractions kernel performing one overdamped Euler step for a SINGLE
global pool node (one WI per node slot):

    v[g]      = F[g] / γ[g]
    x[g](t+dt) = x[g](t) + v[g] · dt

Race-condition-free: each WI writes to its own unique global pool slot.

# Kernel Arguments
- `positions::NTuple{D,AT}`: SoA positions — OVERWRITTEN.
- `velocities::NTuple{D,AT}`: SoA velocities — OVERWRITTEN.
- `@Const forces::NTuple{D,AT}`: SoA total force buffer — READ-ONLY here.
- `@Const active_point::APT_Bool`: Per-node activity mask.
- `@Const fiber_type_of_node::APT_I32`: Pre-computed per-node type_id
  (fiber species ID for node g). Length = ps.capacity. Computed once at
  initialization by `precompute_fiber_type_of_node!` (see below).
- `@Const drag_coeffs::AT`: Per-type drag coefficient array [pN·s/μm],
  indexed by type_id. Length = n_species.
- `dt::T`: Integration timestep [s].

# Why `fiber_type_of_node`?
Inside a node-level kernel, computing the fiber index from node `g` (via
`(g-1) ÷ stride + 1`) and then reading `fs.type_id[fiber_i]` requires two
sequential array reads with data-dependent indexing — this is a common source
of GPU memory latency (random-access scatter). Pre-computing and caching
`fiber_type_of_node[g] = type_id[(g-1)÷stride + 1]` into a dedicated
length-`ps.capacity` array eliminates this double-dereference in the hot kernel,
at the cost of one additional initialization pass (called once at setup).

# Kernel Index: `g` — global pool slot (1-based). Launch `ndrange = ps.capacity`.
"""
@kernel function _integrate_positions_kernel!(
        positions         :: NTuple{D, AT},
        velocities        :: NTuple{D, AT},
        @Const(forces     :: NTuple{D, AT}),
        @Const(active_point         :: APT_Bool),
        @Const(fiber_type_of_node   :: APT_I32),
        @Const(drag_coeffs          :: AT),
        dt                :: T,
) where {D, T, AT<:AbstractArray{T}, APT_Bool<:AbstractArray{Bool}, APT_I32<:AbstractArray{Int32}}

    g = @index(Global, Linear)   # 1-based global pool slot

    @inbounds begin
        # Only integrate if the point is active
        if active_point[g]
            # Look up drag coefficient via precomputed node→type mapping.
            tid      = Int(fiber_type_of_node[g])    # species type ID (1-based)
            γ        = drag_coeffs[tid]              # [pN·s/μm]
            mobility = dt / γ                        # [μm/pN]
            inv_γ    = one(T) / γ                   # [1/(pN·s/μm)] = [μm/(pN·s)]

            for d in 1:D
                F_d  = forces[d][g]                  # [pN]
                v_d  = F_d * inv_γ                   # [μm/s]
                velocities[d][g] = v_d               # write velocity
                positions[d][g] += v_d * dt          # Euler step: x += v·dt [μm]
            end
        end
    end   # @inbounds
end

# ============================================================================
# Kernel 5: _motor_spring_kernel! — Parallel Motor Spring Force Assembly
# ============================================================================

"""
    _motor_spring_kernel!(ps_forces, cs_forces, cs_positions, ps_positions,
                           handles, cs_active, link_k_per_type, cs_type_id, N_handles)

KernelAbstractions kernel computing Hookean motor-stalk spring forces for all
bound handles of a SINGLE motor complex (one WI per complex slot `i`).

**REQUIRES ATOMICS**: Multiple complexes may be bound to the SAME fiber node.
Force accumulation to `ps_forces[d][g]` uses `Atomix.@atomic` to prevent
data races between concurrent WIs writing to the same node.

The equal-and-opposite reaction force on the motor body is written to
`cs_forces[i]` — safe without atomics because each WI owns its unique `i`.

# Kernel Arguments
- `ps_forces::NTuple{D,AT}`: SoA fiber node forces — ATOMICALLY ACCUMULATED.
- `cs_forces::NTuple{D,AT}`: SoA motor body net forces — DIRECTLY WRITTEN.
- `@Const cs_positions::NTuple{D,AT}`: Motor body anchor positions — read-only.
- `@Const ps_positions::NTuple{D,AT}`: Fiber node positions — read-only.
- `@Const handles::AHT`: Per-complex handle array of type `AbstractVector{NTuple{N,Int32}}`.
- `@Const cs_active::APT_Bool`: Per-complex activity mask.
- `@Const link_k_per_type::AT`: Per-type motor spring stiffness [pN/μm].
- `@Const cs_type_id::APT_I32`: Per-complex species type ID.
- `N_handles::Int32`: Compile-time-like parameter for the number of handles
  per complex (passed as `Int32` for GPU compatibility; should equal `N` from
  `ComplexSystem{D,T,N,AT}`).

# Kernel Index: `i` — complex slot (1-based). Launch `ndrange = cs.capacity`.
"""
@kernel function _motor_spring_kernel!(
        ps_forces          :: NTuple{D, AT},
        cs_body_forces     :: NTuple{D, AT},
        @Const(cs_positions :: NTuple{D, AT}),
        @Const(ps_positions :: NTuple{D, AT}),
        @Const(handles      :: AHT),
        @Const(cs_active    :: APT_Bool),
        @Const(link_k_per_type :: AT),
        @Const(cs_type_id   :: APT_I32),
        N_handles           :: Int32,
) where {D, T, AT<:AbstractArray{T},
         AHT<:AbstractArray,
         APT_Bool<:AbstractArray{Bool},
         APT_I32<:AbstractArray{Int32}}

    i = @index(Global, Linear)   # 1-based complex slot

    @inbounds begin
        # Only execute if the motor complex is active
        if cs_active[i]
            tid    = Int(cs_type_id[i])
            k_link = link_k_per_type[tid]   # [pN/μm]

            # Motor body anchor position.
            r_body = SVector{D,T}(ntuple(d -> cs_positions[d][i], Val(D)))   # [μm]

            # Handle record: NTuple{N, Int32}.
            hrec = handles[i]

            # Accumulate total spring force on motor body from all bound handles.
            body_force = zero(SVector{D,T})   # [pN]

            for k in 1:Int(N_handles)
                g = Int(hrec[k])
                g == 0 && continue   # unbound handle (continue is allowed!)

                # Fiber node position.
                r_node = SVector{D,T}(ntuple(d -> ps_positions[d][g], Val(D)))   # [μm]

                # Displacement: motor body → bound node.
                δ = r_node - r_body   # [μm]

                # Spring force on fiber node: F = −k_link · δ  [pN]
                # Spring force on motor body: F = +k_link · δ  [pN]
                F_scale = k_link   # [pN/μm]

                # Atomic accumulation to fiber node forces (other WIs may share this node).
                for d in 1:D
                    Atomix.@atomic ps_forces[d][g] += (-F_scale) * δ[d]
                end

                # Body force: accumulate across handles (private to this WI, no atomic needed).
                body_force += F_scale * δ
            end

            # Write net motor body force (non-atomic: each WI owns its unique index i).
            for d in 1:D
                cs_body_forces[d][i] = body_force[d]   # [pN]
            end
        end
    end   # @inbounds
end

# ============================================================================
# Kernel 6: _add_thermal_noise_kernel! — Parallel Brownian Noise Injection
# ============================================================================

"""
    _add_thermal_noise_kernel!(forces, noise_buf, fiber_type_of_node,
                                active_point, drag_coeffs, sigma_prefactor)

KernelAbstractions kernel injecting pre-generated Gaussian thermal noise into
the force buffer for a SINGLE global pool node (one WI per node):

    σᵢ = √(γᵢ) × sigma_prefactor               [pN]
    forces[d][g] += σᵢ × noise_buf[d][g]        [pN]

where `noise_buf[d][g] ~ N(0,1)` is pre-generated by `_fill_noise_buffer!`
using the backend's native RNG before kernel launch.

This design separates RNG from force accumulation:
  - RNG is handled by `_fill_noise_buffer!` using CUDA/ROCM/Julia's native RNG.
  - The kernel body is pure arithmetic — no RNG state, no atomics.

# Arguments
- `forces::NTuple{D,AT}`: SoA force buffer — ACCUMULATED.
- `@Const noise_buf::NTuple{D,AT}`: Pre-generated N(0,1) buffer — read-only.
- `@Const fiber_type_of_node::APT_I32`: Per-node type ID lookup [precomputed].
- `@Const active_point::APT_Bool`: Per-node activity mask.
- `@Const drag_coeffs::AT`: Per-type drag coefficients γ [pN·s/μm].
- `sigma_prefactor::T`: `= √(2 kBT / dt)` [√(pN·μm / s)]. Precomputed once
  per step by the `launch_thermal_noise!` wrapper.

# Kernel Index: `g` — global pool slot (1-based). Launch `ndrange = ps.capacity`.
"""
@kernel function _add_thermal_noise_kernel!(
        forces               :: NTuple{D, AT},
        @Const(noise_buf     :: NTuple{D, AT}),
        @Const(fiber_type_of_node :: APT_I32),
        @Const(active_point  :: APT_Bool),
        @Const(drag_coeffs   :: AT),
        sigma_prefactor      :: T,
) where {D, T, AT<:AbstractArray{T}, APT_I32<:AbstractArray{Int32}, APT_Bool<:AbstractArray{Bool}}

    g = @index(Global, Linear)

    @inbounds begin
        # Only add thermal noise if the point is active
        if active_point[g]
            tid = Int(fiber_type_of_node[g])
            γ   = drag_coeffs[tid]              # [pN·s/μm]

            # σ = √(γ × 2kBT/dt) = √(γ) × sigma_prefactor  [pN]
            σ = sqrt(γ) * sigma_prefactor

            for d in 1:D
                forces[d][g] += σ * noise_buf[d][g]   # [pN]
            end
        end
    end
end
# ============================================================================
# precompute_fiber_type_of_node! — Node→Type Precomputation
# ============================================================================

"""
    precompute_fiber_type_of_node!(out::AT_I32,
                                   fs::FiberSystem{D,T,AT}) where {D,T,AT,AT_I32}

Precompute the per-node species type ID array needed by the node-level kernels
(`_integrate_positions_kernel!`, `_add_thermal_noise_kernel!`).

For each global pool slot `g` in `1:ps.capacity`, this function determines
which fiber owns slot `g` via CSR arithmetic and reads `fs.type_id[fiber_i]`,
writing the result to `out[g]`.

This precomputation is performed ONCE at simulation initialization (and after
any `resize_buffers!` call). It eliminates the double-dereference
`type_id[(g-1)÷stride + 1]` from inside the hot node-level kernels.

# Arguments
- `out`: Pre-allocated `AbstractVector{Int32}` of length ≥ `fs.capacity × fs.stride`.
  This should be the same backend type as `fs.type_id` (CPU Vector or GPU array).
- `fs`: The `FiberSystem` providing `type_id`, `stride`, `capacity`.

# Returns
`out`, mutated in-place.

# Note
Inactive fiber slots (fs.active[i] == false) produce `out[g] = 0` for their
node range — this is safe because node-level kernels skip inactive nodes via
`active_point[g]`, never reading the type ID for inactive slots.
"""
function precompute_fiber_type_of_node!(
        out :: AbstractVector{Int32},
        fs  :: FiberSystem,
)
    @inbounds for i in 1:fs.capacity
        tid  = fs.active[i] ? fs.type_id[i] : Int32(0)
        base = (i - 1) * fs.stride   # 0-based

        for j in 0:(fs.stride - 1)
            g = base + j + 1   # 1-based global pool index
            g > length(out) && break
            out[g] = tid
        end
    end
    return out
end

# ============================================================================
# _fill_noise_buffer! — Backend-Native Gaussian Noise Generation
# ============================================================================

"""
    _fill_noise_buffer!(noise_buf::NTuple{D,AT}, rng::Random.AbstractRNG) where {D,AT}

Fill each component array of `noise_buf` with i.i.d. `N(0,1)` samples using
the backend's native random number generator:

  - **CPU** (`AT = Vector{T}`): calls `Random.randn!(rng, component)` for each
    of the D component arrays — uses Julia's fast `Xoshiro` generator.
  - **GPU** (`AT = CuArray{T,1}` etc.): calls `Random.randn!(component)` which
    dispatches to the GPU vendor's cuRAND/rocRAND library, generating all
    `capacity × D` samples in parallel on-device with no CPU-GPU transfer.

The pre-generated noise is passed to `_add_thermal_noise_kernel!` in the same
step, which scales each sample by the per-node noise amplitude σᵢ.

# Arguments
- `noise_buf`: `NTuple{D,AT}` — pre-allocated buffer of the same shape and
  backend as `ps.forces`. Each component array has length `ps.capacity`.
  Typically stored in a `ThermalNoiseCache` (see below).
- `rng`: `Random.AbstractRNG` — used ONLY for CPU backends. For GPU backends,
  `Random.randn!(gpu_array)` dispatches to the GPU-native RNG, ignoring `rng`.

# Returns
`noise_buf`, mutated in-place.

# GPU Note
On CUDA/ROCm, `Random.randn!(CuArray{T})` calls `CURAND.randn!` / `ROCRAND.randn!`
internally, which is equivalent to a separate `curandGenerateNormal` call and
generates all samples in one GPU kernel launch. This is orders of magnitude
faster than a sequential Julia RNG loop.
"""
function _fill_noise_buffer!(
        noise_buf :: NTuple{D, AT},
        rng       :: Random.AbstractRNG,
) where {D, T, AT<:AbstractVector{T}}
    for d in 1:D
        Random.randn!(rng, noise_buf[d])   # fills the CPU or GPU array in-place
    end
    return noise_buf
end

# ============================================================================
# ThermalNoiseCache — Pre-Allocated Noise Buffer
# ============================================================================

"""
    ThermalNoiseCache{D,T,AT}

Mutable container holding the pre-allocated `N(0,1)` noise buffer for the
`_add_thermal_noise_kernel!`. Constructed once at initialization and reused
(overwritten) every step by `_fill_noise_buffer!`.

# Fields
- `noise_buf::NTuple{D,AT}`: SoA buffer of random noise samples. One array
  per spatial dimension, each of length `ps.capacity`. Filled with `randn!`
  before each `launch_thermal_noise!` call.
- `fiber_type_of_node::APT_I32`: Pre-computed per-node species type ID array
  (from `precompute_fiber_type_of_node!`). Length = `ps.capacity`.
"""
mutable struct ThermalNoiseCache{D, T<:AbstractFloat, AT<:AbstractVector{T}}
    noise_buf          :: NTuple{D, AT}
    fiber_type_of_node :: AbstractVector{Int32}
end

"""
    build_thermal_noise_cache(ps::PointSystem{D,T,AT},
                               fs::FiberSystem{D,T,AT}) -> ThermalNoiseCache{D,T,AT}

Allocate a `ThermalNoiseCache` sized to `ps.capacity`, and precompute the
`fiber_type_of_node` lookup array. Call once at initialization.
"""
function build_thermal_noise_cache(
        ps :: PointSystem{D,T,AT},
        fs :: FiberSystem{D,T,AT},
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    # Allocate noise buffer with the same backend as ps.forces.
    noise_buf = ntuple(_ -> similar(AT, (ps.capacity,)), Val(D))

    # Precompute per-node type ID array (same Int32 backend as fs.type_id).
    ftn = similar(fs.type_id, (ps.capacity,))
    fill!(ftn, Int32(0))
    precompute_fiber_type_of_node!(ftn, fs)

    return ThermalNoiseCache{D,T,AT}(noise_buf, ftn)
end

# ============================================================================
# Launch Wrappers — Backend-Extracting Kernel Dispatch
# ============================================================================

"""
    launch_zero_forces!(ps::PointSystem{D,T,AT};
                        cfg::KernelConfig = DEFAULT_KERNEL_CONFIG) where {D,T,AT}

Launch `_zero_forces_kernel!` to zero ALL force buffer slots in parallel.
Equivalent to the serial `zero_forces!(ps)` from `Elasticity.jl` but
executes multi-threaded (CPU) or on-device (GPU).

Replaces `zero_forces!(ps)` in the Engine's GPU path.
"""
function launch_zero_forces!(
        ps  :: PointSystem{D,T,AT};
        cfg :: KernelConfig = DEFAULT_KERNEL_CONFIG,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    backend = KernelAbstractions.get_backend(ps.forces[1])
    kernel  = _zero_forces_kernel!(backend, cfg.node_wg)
    kernel(ps.forces; ndrange = ps.capacity)
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    launch_elastic_stretch!(ps::PointSystem{D,T,AT},
                             fs::FiberSystem{D,T,AT},
                             type_params::AbstractVector{<:FiberTypeParameters{T}};
                             cfg::KernelConfig = DEFAULT_KERNEL_CONFIG) where {D,T,AT}

Launch `_elastic_stretch_kernel!` to compute Hookean stretching forces for all
active fibers in parallel. Replaces `compute_stretch_forces!(ps, fs, type_params)`
in the Engine's GPU path.

Precomputes the per-type `stretch_k` array on the CPU and adapts it to the
correct backend (e.g. `CuArray`) before kernel launch.
"""
function launch_elastic_stretch!(
        ps          :: PointSystem{D,T,AT},
        fs          :: FiberSystem{D,T,AT},
        type_params :: AbstractVector{<:FiberTypeParameters{T}};
        cfg         :: KernelConfig = DEFAULT_KERNEL_CONFIG,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    backend = KernelAbstractions.get_backend(ps.forces[1])

    # Precompute per-type stiffness as a flat array, then adapt to target backend.
    n_types  = length(type_params)
    k_s_cpu  = _precompute_type_array(type_params, :stretch_stiffness, n_types, Vector{T})
    stretch_k = Adapt.adapt(backend, k_s_cpu)   # moves to GPU if needed

    kernel = _elastic_stretch_kernel!(backend, cfg.fiber_wg)
    kernel(
        ps.forces,
        ps.positions,
        fs.n_points,
        fs.rest_length,
        fs.type_id,
        fs.active,
        stretch_k,
        Int32(fs.stride);
        ndrange = fs.capacity,
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    launch_elastic_bend!(ps::PointSystem{D,T,AT},
                          fs::FiberSystem{D,T,AT};
                          cfg::KernelConfig = DEFAULT_KERNEL_CONFIG) where {D,T,AT}

Launch `_elastic_bend_kernel!` to compute discrete curvature bending forces for
all active fibers in parallel. Replaces `compute_bending_forces!(ps, fs)` in
the Engine's GPU path.
"""
function launch_elastic_bend!(
        ps  :: PointSystem{D,T,AT},
        fs  :: FiberSystem{D,T,AT};
        cfg :: KernelConfig = DEFAULT_KERNEL_CONFIG,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    backend = KernelAbstractions.get_backend(ps.forces[1])
    kernel  = _elastic_bend_kernel!(backend, cfg.fiber_wg)
    kernel(
        ps.forces,
        ps.positions,
        fs.n_points,
        fs.rest_length,
        fs.rigidity,
        fs.active,
        Int32(fs.stride);
        ndrange = fs.capacity,
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    launch_integrate_positions!(ps::PointSystem{D,T,AT},
                                 fs::FiberSystem{D,T,AT},
                                 fiber_params::AbstractVector{<:FiberSolverParameters{T}},
                                 tnc::ThermalNoiseCache,
                                 dt::T;
                                 cfg::KernelConfig = DEFAULT_KERNEL_CONFIG) where {D,T,AT}

Launch `_integrate_positions_kernel!` to advance ALL active node positions by
one overdamped Euler step in parallel. Replaces `integrate_positions!(ps, fs,
fiber_params, dt)` in the Engine's GPU path.

Precomputes the per-type drag coefficient array on the CPU and adapts it to
the correct backend, using the precomputed `tnc.fiber_type_of_node` lookup.
"""
function launch_integrate_positions!(
        ps           :: PointSystem{D,T,AT},
        fs           :: FiberSystem{D,T,AT},
        fiber_params :: AbstractVector{<:FiberSolverParameters{T}},
        tnc          :: ThermalNoiseCache{D,T,AT},
        dt           :: T;
        cfg          :: KernelConfig = DEFAULT_KERNEL_CONFIG,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    backend = KernelAbstractions.get_backend(ps.forces[1])

    n_types   = length(fiber_params)
    drag_cpu  = _precompute_type_array(fiber_params, :drag_coefficient, n_types, Vector{T})
    drag_dev  = Adapt.adapt(backend, drag_cpu)

    kernel = _integrate_positions_kernel!(backend, cfg.node_wg)
    kernel(
        ps.positions,
        ps.velocities,
        ps.forces,
        ps.active,
        tnc.fiber_type_of_node,
        drag_dev,
        dt;
        ndrange = ps.capacity,
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    launch_motor_spring!(ps::PointSystem{D,T,AT},
                          cs::ComplexSystem{D,T,N,AT},
                          cs_body_forces::NTuple{D,AT},
                          motor_params::AbstractVector{<:MotorSolverParameters{T}},
                          type_ids::AbstractVector{<:Integer};
                          cfg::KernelConfig = DEFAULT_KERNEL_CONFIG) where {D,T,N,AT}

Launch `_motor_spring_kernel!` to compute motor stalk spring forces in parallel.
Writes force contributions to `ps.forces` (with atomics) and motor body net
forces to `cs_body_forces` (for use by `integrate_complex_positions!`).

# Arguments
- `cs_body_forces`: Pre-allocated `NTuple{D,AT}` for motor body forces (one
  entry per `cs.capacity`). Typically `SolverCache.complex_forces` unpacked
  into a SoA NTuple for GPU compatibility.
"""
function launch_motor_spring!(
        ps               :: PointSystem{D,T,AT},
        cs               :: ComplexSystem{D,T,N,AT},
        cs_body_forces   :: NTuple{D,AT},
        motor_params     :: AbstractVector{<:MotorSolverParameters{T}},
        type_ids         :: AbstractVector{<:Integer};
        cfg              :: KernelConfig = DEFAULT_KERNEL_CONFIG,
) where {D, T<:AbstractFloat, N, AT<:AbstractVector{T}}
    backend = KernelAbstractions.get_backend(ps.forces[1])

    n_types    = length(motor_params)
    link_k_cpu = _precompute_type_array(motor_params, :link_stiffness, n_types, Vector{T})
    link_k_dev = Adapt.adapt(backend, link_k_cpu)

    type_ids_i32 = convert(Vector{Int32}, collect(type_ids))
    type_ids_dev = Adapt.adapt(backend, type_ids_i32)

    kernel = _motor_spring_kernel!(backend, cfg.complex_wg)
    kernel(
        ps.forces,
        cs_body_forces,
        cs.positions,
        ps.positions,
        cs.handles,
        cs.active,
        link_k_dev,
        type_ids_dev,
        Int32(N);
        ndrange = cs.capacity,
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
    launch_thermal_noise!(ps::PointSystem{D,T,AT},
                           tnc::ThermalNoiseCache{D,T,AT},
                           fiber_params::AbstractVector{<:FiberSolverParameters{T}},
                           pc::PhysicalConstants{T},
                           dt::T,
                           rng::Random.AbstractRNG;
                           cfg::KernelConfig = DEFAULT_KERNEL_CONFIG) where {D,T,AT}

Fill the noise buffer with `N(0,1)` samples (using the backend's native RNG),
then launch `_add_thermal_noise_kernel!` to scale and add Brownian forces
to `ps.forces` in parallel.

# Arguments
- `tnc`: `ThermalNoiseCache` holding the noise buffer and `fiber_type_of_node`
  precomputed mapping. Built by `build_thermal_noise_cache`.
- `rng`: Used only for CPU backends (ignored for GPU — GPU uses native cuRAND).
"""
function launch_thermal_noise!(
        ps           :: PointSystem{D,T,AT},
        tnc          :: ThermalNoiseCache{D,T,AT},
        fiber_params :: AbstractVector{<:FiberSolverParameters{T}},
        pc           :: PhysicalConstants{T},
        dt           :: T,
        rng          :: Random.AbstractRNG;
        cfg          :: KernelConfig = DEFAULT_KERNEL_CONFIG,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    backend = KernelAbstractions.get_backend(ps.forces[1])

    # Fill noise buffer with N(0,1) samples via backend-native RNG.
    _fill_noise_buffer!(tnc.noise_buf, rng)

    # Precompute sigma prefactor: sqrt(2kBT/dt) [pN^{1/2} μm^{1/2} s^{-1/2}].
    # Actual σ per node = sqrt(γ) × sigma_prefactor, computed inside the kernel.
    sigma_prefactor = sqrt(2 * pc.kBT / dt)   # [pN^½·μm^½·s^{-½}]

    n_types   = length(fiber_params)
    drag_cpu  = _precompute_type_array(fiber_params, :drag_coefficient, n_types, Vector{T})
    drag_dev  = Adapt.adapt(backend, drag_cpu)

    kernel = _add_thermal_noise_kernel!(backend, cfg.node_wg)
    kernel(
        ps.forces,
        tnc.noise_buf,
        tnc.fiber_type_of_node,
        ps.active,
        drag_dev,
        T(sigma_prefactor);
        ndrange = ps.capacity,
    )
    KernelAbstractions.synchronize(backend)
    return nothing
end

# ============================================================================
# Public Parallel Dispatch API — Serial (CPU) vs Kernel (GPU) Selection
# ============================================================================

"""
    compute_elastic_forces_parallel!(ps, fs, type_params;
                                      cfg = DEFAULT_KERNEL_CONFIG)

Compute elastic (stretching + bending) forces for all active fibers and
accumulate into `ps.forces`, using the best available parallelism:

- **CPU backend** (`AT = Vector{T}`): Calls the serial `compute_elastic_forces!`
  from `Mechanics/Elasticity.jl`. The serial implementation is already fast
  for CPU (CellListMap's multi-threading handles steric forces; the elastic
  pass is memory-bound rather than compute-bound and benefits from sequential
  cache prefetch).
- **GPU backend** (`AT = CuArray{T,1}`, etc.): Launches `_elastic_stretch_kernel!`
  and `_elastic_bend_kernel!` sequentially with appropriate workgroup sizes.
  GPU parallelism is over fiber slots (one WI per fiber).

Designed as a DROP-IN REPLACEMENT for `compute_elastic_forces!(ps, fs, type_params)`
that the Engine can call on either backend without branching.

# Arguments
See `compute_elastic_forces!` in `Mechanics/Elasticity.jl` for full argument
documentation. The `cfg` keyword argument is only used on GPU backends.
"""
function compute_elastic_forces_parallel!(
        ps          :: PointSystem{D,T,AT},
        fs          :: FiberSystem{D,T,AT},
        type_params :: AbstractVector{<:FiberTypeParameters{T}};
        cfg         :: KernelConfig = DEFAULT_KERNEL_CONFIG,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    backend = KernelAbstractions.get_backend(ps.forces[1])

    if is_gpu_backend(backend)
        # GPU path: launch parallel KA kernels.
        launch_elastic_stretch!(ps, fs, type_params; cfg)
        launch_elastic_bend!(ps, fs; cfg)
    else
        # CPU path: use serial (cache-friendly) reference implementation.
        compute_elastic_forces!(ps, fs, type_params)
    end
    return nothing
end

"""
    integrate_positions_parallel!(ps, fs, fiber_params, tnc, dt;
                                   cfg = DEFAULT_KERNEL_CONFIG,
                                   use_thermal = true)

Advance fiber node positions by one overdamped Euler step in parallel:

- **CPU**: Calls serial `integrate_positions!(ps, fs, fiber_params, dt)` from
  `Mechanics/Solvers.jl`. Thermal noise (if `use_thermal`) is added separately
  via the serial `add_thermal_forces!` before this call by the Engine.
- **GPU**: Launches `_integrate_positions_kernel!` (and `_add_thermal_noise_kernel!`
  if `use_thermal`), both on-device.

# Arguments
- `tnc`: `ThermalNoiseCache` — required only for GPU path (contains pre-
  generated noise buffer). Ignored on CPU path (the CPU thermal path uses
  the `SolverCache.rng` directly in `add_thermal_forces!`).
- `use_thermal`: If `true`, thermal noise is injected (GPU path only; CPU
  path assumes the Engine has already called `add_thermal_forces!`).
"""
function integrate_positions_parallel!(
        ps           :: PointSystem{D,T,AT},
        fs           :: FiberSystem{D,T,AT},
        fiber_params :: AbstractVector{<:FiberSolverParameters{T}},
        tnc          :: ThermalNoiseCache{D,T,AT},
        pc           :: PhysicalConstants{T},
        dt           :: T,
        rng          :: Random.AbstractRNG;
        cfg          :: KernelConfig = DEFAULT_KERNEL_CONFIG,
        use_thermal  :: Bool = true,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    backend = KernelAbstractions.get_backend(ps.forces[1])

    if is_gpu_backend(backend)
        if use_thermal
            launch_thermal_noise!(ps, tnc, fiber_params, pc, dt, rng; cfg)
        end
        launch_integrate_positions!(ps, fs, fiber_params, tnc, dt; cfg)
    else
        # CPU path: thermal noise already added by overdamped_step! in Solvers.jl.
        # This function only needs to advance positions.
        integrate_positions!(ps, fs, fiber_params, dt)
    end
    return nothing
end

"""
    zero_forces_parallel!(ps::PointSystem{D,T,AT};
                           cfg::KernelConfig = DEFAULT_KERNEL_CONFIG) where {D,T,AT}

Zero ALL force buffer slots in parallel. Drop-in replacement for `zero_forces!(ps)`:

- **CPU**: Calls `zero_forces!(ps)` (D calls to `fill!(arr, 0)` — maps to `memset`).
- **GPU**: Launches `_zero_forces_kernel!` — one WI per capacity slot.
"""
function zero_forces_parallel!(
        ps  :: PointSystem{D,T,AT};
        cfg :: KernelConfig = DEFAULT_KERNEL_CONFIG,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    backend = KernelAbstractions.get_backend(ps.forces[1])
    if is_gpu_backend(backend)
        launch_zero_forces!(ps; cfg)
    else
        zero_forces!(ps)
    end
    return nothing
end
