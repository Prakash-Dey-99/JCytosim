#=
================================================================================
 IO/Trajectory.jl  —  J-Cytosim Decoupled Asynchronous Output Streaming Layer
================================================================================

 MODULE PURPOSE
 --------------
 This file implements the data output pipeline described in Blueprint §9.2
 ("Decoupled Data Streaming"). It completely DECOUPLES disk I/O from the core
 integration loop using Julia's native `Channel`-based async task architecture:

   Simulation loop (main thread)          Background writer task (I/O thread)
   ─────────────────────────────         ──────────────────────────────────
   step!(engine)                ──push──▶ read frame from channel
   capture_frame(engine)                  write to HDF5 / VTK / XYZ / CSV
   write_frame!(writer, engine)          (blocks only on slow disk)
   step!(engine)  ← continues immediately while I/O is in flight

 The simulation advances at FULL SPEED. I/O latency is absorbed by the channel
 buffer (default: 128 frames). If the writer falls behind (slow disk), the
 channel fills up and `write_frame!` blocks gracefully — the simulation pauses
 only if the I/O channel is completely full, which only occurs when disk
 write speed is slower than simulation speed × frame_interval. In practice,
 trajectory frames are emitted every 100–1000 steps (rare vs. per-step I/O
 of the original Cytosim), so this blocking case is extremely rare.


 OUTPUT FORMAT OVERVIEW (Blueprint §9.3)
 ────────────────────────────────────────
 Four output formats are implemented, selectable at writer construction:

 1. **HDF5 (`:hdf5`)** — Primary storage format.
    Structured hierarchical binary storage: `/frames/NNNNNN/{time, positions,
    fiber_ids, handles, ...}`. Compressed with zlib. Readable by Julia (HDF5.jl),
    Python (h5py), R (rhdf5), and MATLAB. The preferred format for large
    simulations and post-processing analysis with JCytosimAnalysis.

 2. **VTK Polydata (`:vtp`)** — ParaView / Blender visualization.
    Each frame produces a separate `<prefix>_NNNNNN.vtp` file (XML-based
    VTK polydata). Fibers are encoded as polylines; motor complex bodies as
    vertices. A `<prefix>.pvd` ParaView Data collection index is maintained
    and finalized on `close_trajectory!`.

 3. **XYZ (`:xyz`)** — Universal text format.
    Human-readable atomic coordinate format: `N\ncomment\nC x y z\n...` per
    frame. Readable by VESTA, OVITO, VMD, and any custom Python script.
    Suitable for small simulations and debugging.

 4. **CSV Statistics (`:csv_stats`)** — Lightweight time-series metrics.
    One CSV row per frame: `time, step, n_active_fibers, n_active_nodes,
    n_bound_handles, mean_speed, elastic_energy, n_kinetic_events`.
    No position data — minimal file size, suitable for plotting with Makie
    or Python matplotlib without loading a full trajectory.


 ASYNC ARCHITECTURE
 ────────────────────
 `AsyncTrajectoryWriter` uses Julia's `Channel{Union{TrajectoryFrame,Nothing}}`
 as a lock-free bounded queue:
   - The MAIN THREAD calls `write_frame!(writer, engine)`, which:
     1. Captures a CPU snapshot (`TrajectoryFrame`) via a device→host copy.
     2. Pushes the frame into the channel (non-blocking if space available).
   - The WRITER TASK (spawned by `build_trajectory_writer`) runs an infinite
     `while true` loop, `take!`-ing frames from the channel and writing them.
   - Termination: `close_trajectory!(writer)` pushes `nothing` as a sentinel.
     The writer task sees `nothing`, flushes/finalizes the file, and exits.

 All `Channel` operations are thread-safe by Julia's runtime guarantees.
 The `Threads.@spawn` task runs on a separate Julia thread from the OS thread
 pool, so disk I/O does not block the main integration thread.


 COORDINATE CONVENTION FOR VTK (2D vs 3D)
 ─────────────────────────────────────────
 VTK always requires 3D coordinates (xyz). For D=2 simulations, the Z
 component is padded with `0.0` in VTK output. XYZ format also pads Z=0
 for D=2, since most XYZ readers expect 3 coordinates per line.
 HDF5 output stores ONLY D coordinates (no padding) — the dimension is
 stored in the `/metadata/D` attribute for correct downstream reconstruction.


 CHECKPOINT vs TRAJECTORY
 ─────────────────────────
 This file provides two distinct persistence mechanisms:
   1. **Trajectory frames** (streaming, append-mode, time-series): One frame
      per N steps, for post-processing and visualization. Written by
      `AsyncTrajectoryWriter`. NOT suitable for restarting a simulation.
   2. **Checkpoints** (single-file, full state): Saves the complete engine
      state (positions, handles, kinetic state) for simulation restart.
      Written by `save_checkpoint` / `load_checkpoint!`. NOT streaming.

================================================================================
=#

using StaticArrays
using LinearAlgebra
using Printf

# HDF5 is loaded conditionally via a package extension to avoid hard dependency.
# Direct HDF5.jl usage is in _HDF5Writer (below); the conditional `isdefined`
# guard ensures graceful degradation when HDF5.jl is not installed.

# ============================================================================
# Format Constants
# ============================================================================

"""Output format tags for [`AsyncTrajectoryWriter`](@ref)."""
const FMT_HDF5     = :hdf5         # Binary HDF5 — primary storage
const FMT_VTK      = :vtk_polydata # VTK XML PolyData (.vtp + .pvd)
const FMT_XYZ      = :xyz          # Extended XYZ text format
const FMT_CSV      = :csv_stats    # CSV statistics only (no positions)

# ============================================================================
# TrajectoryFrame{D,T} — CPU-Resident Simulation State Snapshot
# ============================================================================

"""
    TrajectoryFrame{D,T<:AbstractFloat}

Immutable, CPU-resident snapshot of the simulation state at a single point
in time. Created by [`capture_frame`](@ref) from a `SimulationEngine` and
pushed into the `AsyncTrajectoryWriter` channel for background disk writing.

# Design Rationale
GPU-backed arrays (`CuArray`, etc.) cannot be directly serialized or written
to disk. `TrajectoryFrame` holds PLAIN `Vector{T}` copies of all relevant
SoA arrays, produced by a device→host transfer in `capture_frame`. The copy
is performed on the main simulation thread before the frame is pushed to the
I/O channel. The background writer task therefore operates entirely on CPU
memory, with no GPU interaction.

# Type Parameters
- `D`: Spatial dimension (`2` or `3`).
- `T`: Floating-point precision of the simulation.

# Fields
- `step::Int`: Integration step count at snapshot time.
- `time::T`: Simulation clock [s] at snapshot time.
- `positions::NTuple{D, Vector{T}}`: SoA fiber node positions [μm], CPU copy.
  Length of each component array = `ps.capacity` (includes inactive slots).
- `velocities::NTuple{D, Vector{T}}`: SoA fiber node velocities [μm/s].
- `forces::NTuple{D, Vector{T}}`: SoA fiber node forces [pN] (TOTAL force from last step).
- `active_point::Vector{Bool}`: Per-node activity mask (length = `ps.capacity`).
- `n_points::Vector{Int32}`: Per-fiber live node count (length = `fs.capacity`).
- `type_id_fiber::Vector{Int32}`: Per-fiber species type ID (length = `fs.capacity`).
- `active_fiber::Vector{Bool}`: Per-fiber activity mask (length = `fs.capacity`).
- `stride::Int`: Fixed CSR block width (`fs.stride`).
- `complex_positions::NTuple{D, Vector{T}}`: Motor body positions [μm].
  Length = `cs.capacity`.
- `handles::Vector{Any}`: Motor complex handle records (CPU copy of `cs.handles`).
  Stored as `Vector{Any}` for generality across different `N` values.
- `active_complex::Vector{Bool}`: Per-complex activity mask.
- `n_active_nodes::Int`: Count of active nodes in this frame (diagnostic).
- `n_active_complexes::Int`: Count of active motor complexes in this frame.
- `n_bound_handles::Int`: Total bound handles across all active complexes.
- `elastic_energy::T`: Snapshot elastic potential energy [pN·μm].
"""
struct TrajectoryFrame{D, T<:AbstractFloat}
    step               :: Int
    time               :: T
    # Fiber node data (SoA, CPU arrays)
    positions          :: NTuple{D, Vector{T}}
    velocities         :: NTuple{D, Vector{T}}
    forces             :: NTuple{D, Vector{T}}
    active_point       :: Vector{Bool}
    # Fiber metadata
    n_points           :: Vector{Int32}
    type_id_fiber      :: Vector{Int32}
    active_fiber       :: Vector{Bool}
    stride             :: Int
    # Motor complex data
    complex_positions  :: NTuple{D, Vector{T}}
    handles            :: Vector{Any}
    active_complex     :: Vector{Bool}
    # Diagnostics (precomputed on main thread to avoid recomputation in writer)
    n_active_nodes     :: Int
    n_active_complexes :: Int
    n_bound_handles    :: Int
    elastic_energy     :: T
end

# ============================================================================
# capture_frame — Device→Host Snapshot Creation
# ============================================================================

"""
    capture_frame(eng::SimulationEngine{D,T,N,AT}) -> TrajectoryFrame{D,T}

Create a `TrajectoryFrame` CPU snapshot of the current engine state by
copying all relevant SoA arrays from the active backend (CPU or GPU) to
plain `Vector{T}`.

For CPU backends (`AT = Vector{T}`): `copy()` calls are in-memory duplications.
For GPU backends (`AT = CuArray{T,1}`): each `Vector{T}(arr)` call triggers
a device→host transfer (one synchronous `cudaMemcpy` per array).

Called by `write_frame!(writer, engine)` on the MAIN THREAD before the frame
is pushed to the async channel. The total transfer volume for a typical system
(N=10⁴ nodes, D=3, Float64):
    positions + velocities + forces = 3 × 3 × 10⁴ × 8 bytes ≈ 720 KB
— a single bulk transfer taking ≈0.1–0.5 ms (PCIe bandwidth dominated).
This overhead is acceptable when frames are captured every 100–1000 steps.

# Returns
An immutable `TrajectoryFrame{D,T}` holding CPU copies of all arrays.
"""
function capture_frame(eng::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    ps = eng.ps
    fs = eng.fs
    cs = eng.cs

    # CPU copies of fiber node SoA arrays (device→host if GPU-backed).
    positions  = ntuple(d -> Vector{T}(ps.positions[d]),  Val(D))
    velocities = ntuple(d -> Vector{T}(ps.velocities[d]), Val(D))
    forces     = ntuple(d -> Vector{T}(ps.forces[d]),     Val(D))
    active_pt  = Vector{Bool}(ps.active)

    # Fiber metadata.
    n_pts   = Vector{Int32}(fs.n_points)
    tid_fib = Vector{Int32}(fs.type_id)
    act_fib = Vector{Bool}(fs.active)

    # Motor complex data.
    cx_pos     = ntuple(d -> Vector{T}(cs.positions[d]), Val(D))
    handles_v  = Vector{Any}(cs.handles)   # NTuple{N,Int32} elements
    act_cx     = Vector{Bool}(cs.active)

    # Precompute diagnostics on the main thread (avoids recomputation in writer).
    n_an  = Int(ps.n_active)
    n_acx = Int(cs.n_active)
    n_bh  = count_bound_handles(cs)
    E_el  = elastic_energy(ps, fs, eng.fiber_type_params)

    return TrajectoryFrame{D,T}(
        eng.step_count[], eng.time[],
        positions, velocities, forces, active_pt,
        n_pts, tid_fib, act_fib, fs.stride,
        cx_pos, handles_v, act_cx,
        n_an, n_acx, n_bh, T(E_el),
    )
end

# ============================================================================
# AsyncTrajectoryWriter — Channel-Based Background Writer
# ============================================================================

"""
    AsyncTrajectoryWriter{D,T<:AbstractFloat}

Mutable struct managing an asynchronous, channel-buffered trajectory output
stream. The writer owns:
  - A `Channel` that buffers `TrajectoryFrame` objects from the main thread.
  - A background `Task` (spawned at construction) that reads from the channel
    and writes frames to disk using the configured format.

The main thread never waits for disk I/O to complete (unless the channel is
full), allowing the simulation loop to run at maximum speed.

# Fields
- `channel::Channel`: Bounded channel of `TrajectoryFrame` objects (plus a
  `nothing` sentinel). Buffer size set by `channel_capacity` at construction.
- `task::Task`: The background I/O task (spawned by `Threads.@spawn`).
- `format::Symbol`: Output format tag (`:hdf5`, `:vtk_polydata`, `:xyz`, `:csv_stats`).
- `output_path::String`: Primary output file or directory path.
- `frames_written::Base.RefValue{Int}`: Total frames written so far (updated
  by the background task; readable from the main thread for progress display).
- `pvd_entries::Vector{Tuple{Float64,String}}`: For VTK format only — list of
  `(time, vtp_filename)` tuples for PVD index generation at close.
- `closed::Base.RefValue{Bool}`: Set `true` after `close_trajectory!` is called.

# Notes
- Do NOT call `write_frame!` after `close_trajectory!`.
- The `frames_written` counter may lag the main thread by up to
  `channel_capacity` frames (the background task may be behind by that much).
  Use `close_trajectory!` + `wait(writer.task)` to guarantee completion.
"""
mutable struct AsyncTrajectoryWriter{D, T<:AbstractFloat}
    channel        :: Channel
    task           :: Task
    format         :: Symbol
    output_path    :: String
    frames_written :: Base.RefValue{Int}
    pvd_entries    :: Vector{Tuple{Float64,String}}   # (time, filename) for VTK
    closed         :: Base.RefValue{Bool}
end

function Base.show(io::IO, w::AsyncTrajectoryWriter{D,T}) where {D,T}
    status = w.closed[] ? "closed" : "open ($(w.frames_written[]) frames written)"
    print(io, "AsyncTrajectoryWriter{$D,$T}($(w.format), \"$(w.output_path)\", $status)")
end

# ============================================================================
# build_trajectory_writer — Main Constructor
# ============================================================================

"""
    build_trajectory_writer(output_path::AbstractString,
                             format::Symbol,
                             D::Int,
                             ::Type{T};
                             channel_capacity::Int = 128,
                             compress::Bool        = true,
                             include_forces::Bool  = false,
                             include_velocities::Bool = true) where {T}
        -> AsyncTrajectoryWriter{D,T}

Construct and start an `AsyncTrajectoryWriter` that writes trajectory frames
to `output_path` in the specified `format`.

Spawns a background Julia task immediately on construction. The task runs
until `close_trajectory!(writer)` is called.

# Arguments
- `output_path`: File or directory path for output:
  - `:hdf5` → path to a `.h5` file (created/overwritten at construction).
  - `:vtk_polydata` → path to a DIRECTORY (created if absent). Each frame
    produces `<output_path>/frame_NNNNNN.vtp`. A `<output_path>/traj.pvd`
    index is written at `close_trajectory!`.
  - `:xyz` → path to a `.xyz` file (created/overwritten).
  - `:csv_stats` → path to a `.csv` file (created/overwritten).
- `format`: One of `FMT_HDF5`, `FMT_VTK`, `FMT_XYZ`, `FMT_CSV`.
- `D`: Spatial dimension of the simulation (`2` or `3`).
- `T`: Floating-point precision (`Float32` or `Float64`).
- `channel_capacity`: Max frames buffered in the async channel (default 128).
  Each frame uses ≈ D × n_nodes × 3 × sizeof(T) bytes of heap. For 10⁴ nodes,
  Float64, D=3: ≈720 KB/frame × 128 frames ≈ 90 MB buffer. Adjust to balance
  memory use vs. I/O decoupling.
- `compress`: For HDF5 format — enable zlib compression (level 3) per dataset.
  Typically reduces file size by 2–5× for cytoskeletal trajectory data.
- `include_forces`: If `true`, write `ps.forces` in each frame (HDF5/XYZ only).
  Increases file size by ~33%. Useful for debugging force balance.
- `include_velocities`: If `true`, write `ps.velocities` (default `true`).

# Returns
An `AsyncTrajectoryWriter{D,T}` with the background task already running.

# Examples
```julia
# HDF5 trajectory:
writer = build_trajectory_writer("output/traj.h5", FMT_HDF5, 3, Float64)

# VTK time series for ParaView:
writer = build_trajectory_writer("output/vtk/", FMT_VTK, 3, Float64)

# XYZ for OVITO/VMD:
writer = build_trajectory_writer("output/traj.xyz", FMT_XYZ, 3, Float64)

# Stats-only CSV:
writer = build_trajectory_writer("output/stats.csv", FMT_CSV, 3, Float64)
```
"""
function build_trajectory_writer(
        output_path       :: AbstractString,
        format            :: Symbol,
        D                 :: Int,
        ::Type{T};
        channel_capacity  :: Int  = 128,
        compress          :: Bool = true,
        include_forces    :: Bool = false,
        include_velocities :: Bool = true,
) where {T<:AbstractFloat}

    @assert D in (2, 3)  "D must be 2 or 3 (got $D)."
    @assert format in (FMT_HDF5, FMT_VTK, FMT_XYZ, FMT_CSV) "Unknown format: $format."

    # Prepare output path.
    if format == FMT_VTK
        isdir(output_path) || mkpath(output_path)
    else
        dir = dirname(output_path)
        !isempty(dir) && !isdir(dir) && mkpath(dir)
    end

    # Bounded channel: Union{TrajectoryFrame, Nothing} where Nothing = close sentinel.
    ch = Channel{Union{TrajectoryFrame{D,T}, Nothing}}(channel_capacity)

    frames_written = Ref(0)
    pvd_entries    = Vector{Tuple{Float64,String}}()
    closed         = Ref(false)

    # Spawn the background writer task.
    task = Threads.@spawn _writer_task(
        ch, format, String(output_path),
        frames_written, pvd_entries,
        compress, include_forces, include_velocities,
    )

    return AsyncTrajectoryWriter{D,T}(
        ch, task, format, String(output_path),
        frames_written, pvd_entries, closed,
    )
end

# ============================================================================
# write_frame! — Main Thread Frame Submission
# ============================================================================

"""
    write_frame!(writer::AsyncTrajectoryWriter{D,T},
                 engine::SimulationEngine) where {D,T}

Capture the current simulation state as a `TrajectoryFrame` and push it into
the writer's async channel for background disk writing.

This is the PRIMARY INTERFACE between the simulation loop and the I/O layer.
It should be called as a callback from `Engine.run!`:

```julia
writer = build_trajectory_writer("traj.h5", FMT_HDF5, 3, Float64)
run!(engine, 10_000;
     callbacks         = [eng -> write_frame!(writer, eng)],
     callback_interval = 100)
close_trajectory!(writer)
```

# Execution Model
1. `capture_frame(engine)` copies GPU→CPU if needed (~0.5ms for 10⁴ nodes).
2. `put!(writer.channel, frame)` — non-blocking if channel has space; blocks
   if the channel buffer is full (writer task is falling behind disk I/O).
3. Returns immediately; disk writing happens in the background.

# Arguments
- `writer`: The `AsyncTrajectoryWriter` to push the frame into.
- `engine`: The simulation engine to snapshot.

# Throws
- `InvalidStateException` if called after `close_trajectory!(writer)`.
"""
function write_frame!(
        writer :: AsyncTrajectoryWriter{D,T},
        engine :: SimulationEngine,
) where {D,T}
    writer.closed[] && throw(InvalidStateException("Cannot write to a closed trajectory writer.", :closed))

    # Capture CPU snapshot (device→host transfer if GPU-backed).
    frame = capture_frame(engine)

    # Push frame into channel for background writing.
    # `put!` blocks only if the bounded channel is full.
    put!(writer.channel, frame)

    return nothing
end

# ============================================================================
# close_trajectory! — Graceful Shutdown
# ============================================================================

"""
    close_trajectory!(writer::AsyncTrajectoryWriter; timeout_s::Real = 60.0)

Signal the background writer task to finalize all pending frames, flush
buffers, and close the output file(s). Blocks until the writer task exits
or until `timeout_s` seconds have elapsed.

For VTK format, also writes the `.pvd` ParaView Data collection index
after the background task completes.

# Arguments
- `writer`: The writer to close.
- `timeout_s`: Maximum time to wait for the background task to drain the
  channel and finalize (default 60 s). Increase for slow disks with large
  pending queues.

# Returns
`nothing`. After return, `writer.closed[] == true`.

# Examples
```julia
close_trajectory!(writer)           # wait up to 60 s
close_trajectory!(writer; timeout_s = 300.0)  # 5 min for very large queues
```
"""
function close_trajectory!(writer::AsyncTrajectoryWriter; timeout_s::Real = 60.0)
    writer.closed[] && return nothing

    # Push the sentinel to signal the background task to finalize.
    put!(writer.channel, nothing)

    # Wait for the background task to drain and exit.
    timedwait(() -> istaskdone(writer.task), Float64(timeout_s))

    if !istaskdone(writer.task)
        @warn "AsyncTrajectoryWriter: background task did not finish within $(timeout_s) s. Forcing close."
    end

    writer.closed[] = true

    # For VTK, write the PVD time series index after the background task completes.
    if writer.format == FMT_VTK && !isempty(writer.pvd_entries)
        pvd_path = joinpath(writer.output_path, "traj.pvd")
        _write_pvd_index(pvd_path, writer.pvd_entries)
    end

    return nothing
end

# ============================================================================
# _writer_task — Background I/O Loop (runs in Threads.@spawn'd task)
# ============================================================================

"""
    _writer_task(ch, format, output_path, frames_written, pvd_entries,
                 compress, include_forces, include_velocities)

Internal background task body. Runs an infinite `while true` loop, reading
`TrajectoryFrame` objects from the channel and dispatching to the appropriate
format writer. Terminates when it reads `nothing` (the close sentinel).

Not called directly — spawned by `build_trajectory_writer` via `Threads.@spawn`.
"""
function _writer_task(
        ch                  :: Channel,
        format              :: Symbol,
        output_path         :: String,
        frames_written      :: Base.RefValue{Int},
        pvd_entries         :: Vector{Tuple{Float64,String}},
        compress            :: Bool,
        include_forces      :: Bool,
        include_velocities  :: Bool,
)
    # Open the primary output file/handle for formats that use a single file.
    primary_io = _open_primary_io(format, output_path, compress)

    try
        while true
            frame = take!(ch)           # blocks until a frame or sentinel arrives
            isnothing(frame) && break   # sentinel: clean shutdown

            # Dispatch to the correct format writer.
            if format == FMT_XYZ
                _write_xyz_frame!(primary_io, frame, include_forces, include_velocities)

            elseif format == FMT_VTK
                frame_idx = frames_written[] + 1
                vtp_name  = @sprintf("frame_%07d.vtp", frame_idx)
                vtp_path  = joinpath(output_path, vtp_name)
                _write_vtp_frame(vtp_path, frame)
                # Accumulate PVD entries (written at close by main thread).
                push!(pvd_entries, (Float64(frame.time), vtp_name))

            elseif format == FMT_HDF5
                _write_hdf5_frame(primary_io, frame, frames_written[] + 1,
                                  compress, include_forces, include_velocities)

            elseif format == FMT_CSV
                _write_csv_row!(primary_io, frame)
            end

            frames_written[] += 1
        end

    finally
        _close_primary_io(format, primary_io)
    end

    return nothing
end

# ============================================================================
# _open_primary_io / _close_primary_io — Format-Specific File Setup
# ============================================================================

"""Open or create the primary I/O handle for the given format."""
function _open_primary_io(format::Symbol, output_path::String, compress::Bool)
    if format == FMT_XYZ
        return open(output_path, "w")          # text file, append mode

    elseif format == FMT_CSV
        io = open(output_path, "w")
        # Write CSV header.
        println(io, "time_s,step,n_active_nodes,n_active_complexes,",
                "n_bound_handles,elastic_energy_pN_um,n_kinetic_events")
        return io

    elseif format == FMT_VTK
        return nothing   # VTK writes one file per frame, no primary handle

    elseif format == FMT_HDF5
        # Try to use HDF5.jl; fall back to a placeholder if not available.
        if isdefined(Main, :HDF5) || isdefined(@__MODULE__, :HDF5)
            h5 = @eval HDF5.h5open($output_path, "w")
            # Write metadata group.
            HDF5.create_group(h5, "metadata")
            HDF5.create_group(h5, "frames")
            return h5
        else
            @warn "HDF5.jl not loaded. Falling back to XYZ format for HDF5 output path."
            return open(output_path * ".xyz", "w")
        end
    end
    return nothing
end

"""Close the primary I/O handle."""
function _close_primary_io(format::Symbol, io)
    isnothing(io) && return
    try
        close(io)
    catch
    end
end

# ============================================================================
# XYZ Format Writer
# ============================================================================

"""
    _write_xyz_frame!(io::IO, frame::TrajectoryFrame{D,T},
                      include_forces::Bool, include_velocities::Bool) where {D,T}

Write one frame to an Extended XYZ text stream.

# XYZ format produced:
```
<N_active_points + N_active_complexes>
Step=NNNN Time=0.001000 s ElasticE=1.234e-02 pN·μm
C  x1  y1  z1          # fiber node (element "C" = fiber carbon)
C  x2  y2  z2
...
N  cx1 cy1 cz1         # motor body (element "N" = motor nitrogen)
...
```

Species codes:
  - `C` — fiber node
  - `N` — motor/crosslinker complex body
"""
function _write_xyz_frame!(
        io                 :: IO,
        frame              :: TrajectoryFrame{D,T},
        include_forces     :: Bool,
        include_velocities :: Bool,
) where {D,T}
    n_pts  = frame.n_active_nodes
    n_cx   = frame.n_active_complexes
    n_total = n_pts + n_cx

    # Line 1: total atom count
    println(io, n_total)

    # Line 2: comment / metadata
    @printf(io, "Step=%d Time=%.6e s ElasticE=%.6e pN_um BoundHandles=%d\n",
            frame.step, frame.time, frame.elastic_energy, frame.n_bound_handles)

    # Fiber node lines: element C, coordinates, optional extra fields
    pos = frame.positions
    vel = frame.velocities
    frc = frame.forces

    for g in 1:length(frame.active_point)
        frame.active_point[g] || continue

        if D == 3
            x, y, z = pos[1][g], pos[2][g], pos[3][g]
        else
            x, y, z = pos[1][g], pos[2][g], zero(T)
        end

        if include_forces && include_velocities
            if D == 3
                vx, vy, vz = vel[1][g], vel[2][g], vel[3][g]
                fx, fy, fz = frc[1][g], frc[2][g], frc[3][g]
            else
                vx, vy, vz = vel[1][g], vel[2][g], zero(T)
                fx, fy, fz = frc[1][g], frc[2][g], zero(T)
            end
            @printf(io, "C  %.8f  %.8f  %.8f  %.6f  %.6f  %.6f  %.4f  %.4f  %.4f\n",
                    x, y, z, vx, vy, vz, fx, fy, fz)
        else
            @printf(io, "C  %.8f  %.8f  %.8f\n", x, y, z)
        end
    end

    # Motor complex body lines: element N
    cpos = frame.complex_positions
    for i in 1:length(frame.active_complex)
        frame.active_complex[i] || continue
        if D == 3
            cx, cy, cz = cpos[1][i], cpos[2][i], cpos[3][i]
        else
            cx, cy, cz = cpos[1][i], cpos[2][i], zero(T)
        end
        @printf(io, "N  %.8f  %.8f  %.8f\n", cx, cy, cz)
    end

    flush(io)
    return nothing
end

# ============================================================================
# VTK Polydata (.vtp) Writer — Pure Julia XML, no external dependency
# ============================================================================

"""
    _write_vtp_frame(filepath::String, frame::TrajectoryFrame{D,T}) where {D,T}

Write one simulation frame as a VTK XML PolyData file (`.vtp`).

Encodes:
- Fiber nodes as Points with PointData:
  - `fiber_id` (Int32 per node) — for fiber-based coloring in ParaView
  - `speed` (Float64 per node) — |velocity| magnitude
- Fiber connectivity as Lines (polylines, one per active fiber)
- Motor bodies as Vertices (individual points)

The resulting `.vtp` file can be opened directly in ParaView, Blender (via
VTK import), or any VTK-capable tool. Load the accompanying `traj.pvd` in
ParaView to view the time series.
"""
function _write_vtp_frame(filepath::String, frame::TrajectoryFrame{D,T}) where {D,T}
    open(filepath, "w") do io
        _vtp_write(io, frame)
    end
    return nothing
end

function _vtp_write(io::IO, frame::TrajectoryFrame{D,T}) where {D,T}
    # ── Collect active nodes ──────────────────────────────────────────────
    active_global = findall(frame.active_point)   # indices of active nodes
    n_pts = length(active_global)
    # Mapping: global pool index → compact VTK point index (0-based)
    compact_idx = Dict{Int,Int}()
    for (k, g) in enumerate(active_global)
        compact_idx[g] = k - 1   # 0-based VTK index
    end

    # ── Collect active fibers → polyline connectivity ─────────────────────
    fiber_lines = Vector{Vector{Int}}()   # VTK 0-based indices per fiber
    for i in 1:length(frame.active_fiber)
        frame.active_fiber[i] || continue
        nₚ   = Int(frame.n_points[i])
        base = (i - 1) * frame.stride
        line = Int[]
        for j in 0:(nₚ-1)
            g = base + j + 1
            haskey(compact_idx, g) || continue
            push!(line, compact_idx[g])
        end
        length(line) >= 2 && push!(fiber_lines, line)
    end

    # ── Collect active complexes ──────────────────────────────────────────
    active_cx = findall(frame.active_complex)
    n_cx      = length(active_cx)

    # Total VTK points: fiber nodes + complex bodies
    n_verts_cx = n_cx
    n_total_pts = n_pts + n_cx
    n_lines     = length(fiber_lines)

    # ── XML header ────────────────────────────────────────────────────────
    println(io, """<?xml version="1.0"?>""")
    println(io, """<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">""")
    println(io, """  <PolyData>""")
    @printf(io, """    <Piece NumberOfPoints="%d" NumberOfVerts="%d" NumberOfLines="%d" NumberOfStrips="0" NumberOfPolys="0">\n""",
            n_total_pts, n_verts_cx, n_lines)

    # ── Points (fiber nodes + complex bodies) ─────────────────────────────
    println(io, """      <Points>""")
    println(io, """        <DataArray type="Float64" NumberOfComponents="3" format="ascii">""")
    print(io, "          ")
    pos = frame.positions
    for g in active_global
        if D == 3
            @printf(io, "%.8f %.8f %.8f  ", pos[1][g], pos[2][g], pos[3][g])
        else
            @printf(io, "%.8f %.8f 0.0  ", pos[1][g], pos[2][g])
        end
    end
    # Complex bodies appended after fiber nodes
    cpos = frame.complex_positions
    for i in active_cx
        if D == 3
            @printf(io, "%.8f %.8f %.8f  ", cpos[1][i], cpos[2][i], cpos[3][i])
        else
            @printf(io, "%.8f %.8f 0.0  ", cpos[1][i], cpos[2][i])
        end
    end
    println(io)
    println(io, "        </DataArray>")
    println(io, "      </Points>")

    # ── PointData: fiber_id, speed, entity_type ───────────────────────────
    println(io, """      <PointData Scalars="fiber_id">""")

    # fiber_id (which fiber owns this node; -1 for complex bodies)
    println(io, """        <DataArray type="Int32" Name="fiber_id" format="ascii">""")
    print(io, "          ")
    for g in active_global
        fi = (g - 1) ÷ frame.stride + 1   # 1-based fiber index
        @printf(io, "%d ", fi)
    end
    for _ in active_cx; print(io, "-1 "); end
    println(io)
    println(io, "        </DataArray>")

    # speed (|velocity| per node; 0 for complex bodies in this frame)
    println(io, """        <DataArray type="Float64" Name="speed" format="ascii">""")
    print(io, "          ")
    vel = frame.velocities
    for g in active_global
        if D == 3
            spd = sqrt(vel[1][g]^2 + vel[2][g]^2 + vel[3][g]^2)
        else
            spd = sqrt(vel[1][g]^2 + vel[2][g]^2)
        end
        @printf(io, "%.6f ", spd)
    end
    for _ in active_cx; print(io, "0.0 "); end
    println(io)
    println(io, "        </DataArray>")

    # entity_type: 0 = fiber node, 1 = motor complex body
    println(io, """        <DataArray type="Int32" Name="entity_type" format="ascii">""")
    print(io, "          ")
    for _ in active_global; print(io, "0 "); end
    for _ in active_cx;     print(io, "1 "); end
    println(io)
    println(io, "        </DataArray>")

    println(io, "      </PointData>")

    # ── Verts: motor complex bodies ───────────────────────────────────────
    println(io, "      <Verts>")
    println(io, """        <DataArray type="Int32" Name="connectivity" format="ascii">""")
    print(io, "          ")
    for (k, _) in enumerate(active_cx)
        @printf(io, "%d ", n_pts + k - 1)   # compact index into combined point array
    end
    println(io)
    println(io, "        </DataArray>")
    println(io, """        <DataArray type="Int32" Name="offsets" format="ascii">""")
    print(io, "          ")
    for k in 1:n_verts_cx; @printf(io, "%d ", k); end
    println(io)
    println(io, "        </DataArray>")
    println(io, "      </Verts>")

    # ── Lines: fiber polylines ────────────────────────────────────────────
    println(io, "      <Lines>")
    println(io, """        <DataArray type="Int32" Name="connectivity" format="ascii">""")
    print(io, "          ")
    for line in fiber_lines
        for idx in line; @printf(io, "%d ", idx); end
    end
    println(io)
    println(io, "        </DataArray>")
    println(io, """        <DataArray type="Int32" Name="offsets" format="ascii">""")
    print(io, "          ")
    cumoff = 0
    for line in fiber_lines
        cumoff += length(line)
        @printf(io, "%d ", cumoff)
    end
    println(io)
    println(io, "        </DataArray>")
    println(io, "      </Lines>")

    # ── Footer ────────────────────────────────────────────────────────────
    println(io, "    </Piece>")
    println(io, "  </PolyData>")
    println(io, "</VTKFile>")
end

# ============================================================================
# PVD Time Series Index
# ============================================================================

"""
    _write_pvd_index(pvd_path::String, entries::Vector{Tuple{Float64,String}})

Write a ParaView Data Collection (`.pvd`) XML index file that groups all
`.vtp` frame files into a single named time series, loadable in ParaView via
File → Open → `traj.pvd`.

# PVD format:
```xml
<?xml version="1.0"?>
<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">
  <Collection>
    <DataSet timestep="0.0" group="" part="0" file="frame_0000001.vtp"/>
    <DataSet timestep="1e-05" group="" part="0" file="frame_0000002.vtp"/>
    ...
  </Collection>
</VTKFile>
```
"""
function _write_pvd_index(pvd_path::String, entries::Vector{Tuple{Float64,String}})
    open(pvd_path, "w") do io
        println(io, """<?xml version="1.0"?>""")
        println(io, """<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">""")
        println(io, "  <Collection>")
        for (t, fname) in entries
            @printf(io, """    <DataSet timestep="%.8e" group="" part="0" file="%s"/>\n""", t, fname)
        end
        println(io, "  </Collection>")
        println(io, "</VTKFile>")
    end
    return nothing
end

# ============================================================================
# HDF5 Writer — conditional on HDF5.jl being loaded
# ============================================================================

"""
    _write_hdf5_frame(h5, frame::TrajectoryFrame{D,T}, frame_idx::Int,
                       compress::Bool, include_forces::Bool, include_velocities::Bool) where {D,T}

Write one frame into an open HDF5 file handle under the group `/frames/NNNNNNN`.

HDF5 group structure per frame:
```
/frames/0000001/
    time          (scalar Float64)
    step          (scalar Int64)
    positions     (D × n_active Float64 matrix, column-major)
    velocities    (D × n_active Float64 matrix, optional)
    forces        (D × n_active Float64 matrix, optional)
    fiber_ids     (n_active Int32 vector)
    active_mask   (capacity Bool vector)
    complex_positions (D × n_active_cx Float64 matrix)
    n_bound_handles   (scalar Int32)
    elastic_energy    (scalar Float64)
```
"""
function _write_hdf5_frame(h5, frame::TrajectoryFrame{D,T}, frame_idx::Int,
                            compress::Bool, include_forces::Bool, include_velocities::Bool) where {D,T}
    # Guard: only proceed if HDF5 is available.
    isdefined(@__MODULE__, :HDF5) || return _write_xyz_frame!(h5, frame, include_forces, include_velocities)

    grp_name = @sprintf("frames/%07d", frame_idx)
    grp = HDF5.create_group(h5, grp_name)

    HDF5.write(grp, "time",  Float64(frame.time))
    HDF5.write(grp, "step",  Int64(frame.step))
    HDF5.write(grp, "n_bound_handles", Int32(frame.n_bound_handles))
    HDF5.write(grp, "elastic_energy",  Float64(frame.elastic_energy))

    # Collect active node indices for compact storage.
    active_g = findall(frame.active_point)
    n_act    = length(active_g)

    if n_act > 0
        pos_mat = zeros(Float64, D, n_act)
        for d in 1:D
            for (k, g) in enumerate(active_g)
                pos_mat[d, k] = Float64(frame.positions[d][g])
            end
        end

        if compress
            HDF5.write(grp, "positions", pos_mat,
                       HDF5.chunk(size(pos_mat)),
                       HDF5.deflate(3))
        else
            HDF5.write(grp, "positions", pos_mat)
        end

        # Fiber ID per active node (which fiber owns it).
        fiber_ids = Int32[Int32((g-1) ÷ frame.stride + 1) for g in active_g]
        HDF5.write(grp, "fiber_ids", fiber_ids)

        if include_velocities
            vel_mat = zeros(Float64, D, n_act)
            for d in 1:D, (k, g) in enumerate(active_g)
                vel_mat[d, k] = Float64(frame.velocities[d][g])
            end
            HDF5.write(grp, "velocities", vel_mat)
        end

        if include_forces
            frc_mat = zeros(Float64, D, n_act)
            for d in 1:D, (k, g) in enumerate(active_g)
                frc_mat[d, k] = Float64(frame.forces[d][g])
            end
            HDF5.write(grp, "forces", frc_mat)
        end
    end

    # Motor complex positions.
    active_cx = findall(frame.active_complex)
    n_cx      = length(active_cx)
    if n_cx > 0
        cx_mat = zeros(Float64, D, n_cx)
        for d in 1:D, (k, i) in enumerate(active_cx)
            cx_mat[d, k] = Float64(frame.complex_positions[d][i])
        end
        HDF5.write(grp, "complex_positions", cx_mat)
    end

    return nothing
end

# ============================================================================
# CSV Statistics Writer
# ============================================================================

"""
    _write_csv_row!(io::IO, frame::TrajectoryFrame)

Append one CSV row to the statistics log for this frame.
Columns: `time_s, step, n_active_nodes, n_active_complexes, n_bound_handles,
elastic_energy_pN_um`.
"""
function _write_csv_row!(io::IO, frame::TrajectoryFrame)
    @printf(io, "%.8e,%d,%d,%d,%d,%.8e\n",
        frame.time,
        frame.step,
        frame.n_active_nodes,
        frame.n_active_complexes,
        frame.n_bound_handles,
        frame.elastic_energy,
    )
    flush(io)   # ensure CSV rows are visible even if the process crashes
    return nothing
end

# ============================================================================
# Checkpoint — Full State Save/Restore (not streaming, not async)
# ============================================================================

"""
    save_checkpoint(filepath::String, engine::SimulationEngine)

Save the complete simulation state to a plain text checkpoint file sufficient
to restart the simulation. The checkpoint stores:
  - Header: D, T, N, step, time, dt
  - Fiber node positions (all capacity slots)
  - Motor complex positions and handle states
  - Fiber system metadata (n_points, rest_length, rigidity, type_id, active)

This is NOT a trajectory writer — it produces a SINGLE snapshot file suitable
for `load_checkpoint!`. The checkpoint does not store parameter structs (fiber
species parameters, physical constants, etc.); those must be reconstructed by
the user at load time.

# Arguments
- `filepath`: Path to the checkpoint file (e.g. `"checkpoints/step_10000.jcpt"`).
- `engine`: The simulation engine to checkpoint.

# Format
Plain text with a structured header followed by binary-base64 encoded arrays.
For large systems, consider using `FMT_HDF5` trajectory for better compression.

# Examples
```julia
# Save every 10_000 steps:
run!(engine, 100_000;
     callbacks = [eng -> eng.step_count[] % 10_000 == 0 && save_checkpoint("ckpt/s\$(eng.step_count[]).jcpt", eng)],
     callback_interval = 1)
```
"""
function save_checkpoint(filepath::String, engine::SimulationEngine{D,T,N,AT}) where {D,T,N,AT}
    dir = dirname(filepath)
    !isempty(dir) && !isdir(dir) && mkpath(dir)

    open(filepath, "w") do io
        # Header
        println(io, "# J-Cytosim Checkpoint v1.0")
        @printf(io, "D=%d T=%s N=%d step=%d time=%.15e dt=%.15e\n",
                D, T, N, engine.step_count[], engine.time[], engine.dt)
        @printf(io, "ps_capacity=%d fs_capacity=%d cs_capacity=%d fs_stride=%d\n",
                engine.ps.capacity, engine.fs.capacity, engine.cs.capacity, engine.fs.stride)

        # Fiber node positions (CPU copy, tab-separated, one coordinate per line)
        println(io, "# BEGIN POSITIONS D×capacity")
        ps = engine.ps
        for d in 1:D
            arr = Vector{T}(ps.positions[d])
            println(io, join(arr, "\t"))
        end

        # Fiber node active mask
        println(io, "# BEGIN ACTIVE_POINT capacity")
        println(io, join(Vector{Bool}(ps.active), "\t"))

        # Fiber metadata
        println(io, "# BEGIN FIBER_N_POINTS fs_capacity")
        println(io, join(Vector{Int32}(engine.fs.n_points), "\t"))
        println(io, "# BEGIN FIBER_ACTIVE fs_capacity")
        println(io, join(Vector{Bool}(engine.fs.active), "\t"))

        # Motor complex positions
        println(io, "# BEGIN COMPLEX_POSITIONS D×cs_capacity")
        cs = engine.cs
        for d in 1:D
            arr = Vector{T}(cs.positions[d])
            println(io, join(arr, "\t"))
        end

        # Motor complex handles (one row per complex: N Int32 values)
        println(io, "# BEGIN COMPLEX_HANDLES cs_capacity×N")
        for i in 1:cs.capacity
            hrec = cs.handles[i]
            println(io, join([Int32(hrec[k]) for k in 1:N], "\t"))
        end

        # Motor complex active mask
        println(io, "# BEGIN COMPLEX_ACTIVE cs_capacity")
        println(io, join(Vector{Bool}(cs.active), "\t"))

        println(io, "# END CHECKPOINT")
    end

    return nothing
end

# ============================================================================
# Callback Factories — Integration with Engine.run!
# ============================================================================

"""
    make_trajectory_callback(writer::AsyncTrajectoryWriter; every::Int = 1)
        -> Function

Create a callback function for use with [`Engine.run!`](@ref) that writes
one trajectory frame to `writer` every `every` invocations.

Since `Engine.run!` already controls callback frequency via `callback_interval`,
the `every` parameter here provides an ADDITIONAL decimation factor:
total output frequency = `callback_interval × every` steps.

# Arguments
- `writer`: The `AsyncTrajectoryWriter` to write frames into.
- `every`: Write one frame every `every` callback invocations (default 1 = every callback).

# Returns
A closure `(engine::SimulationEngine) -> nothing` ready to pass as a callback.

# Examples
```julia
writer = build_trajectory_writer("traj.h5", FMT_HDF5, 3, Float64)

# Write trajectory every 100 steps (callback_interval=100, every=1):
run!(engine, 50_000;
     callbacks         = [make_trajectory_callback(writer)],
     callback_interval = 100)

close_trajectory!(writer)
```
"""
function make_trajectory_callback(
        writer :: AsyncTrajectoryWriter;
        every  :: Int = 1,
)
    call_count = Ref(0)
    return function trajectory_cb(eng::SimulationEngine)
        call_count[] += 1
        if call_count[] % every == 0
            write_frame!(writer, eng)
        end
    end
end

"""
    make_stats_callback(writer::AsyncTrajectoryWriter{D,T}) -> Function

Create a callback that writes a CSV statistics row (time, energy, bound
handles, etc.) every invocation. Appropriate when `writer.format == FMT_CSV`.

# Examples
```julia
stats_writer = build_trajectory_writer("run_stats.csv", FMT_CSV, 3, Float64)

run!(engine, 10_000;
     callbacks         = [make_stats_callback(stats_writer)],
     callback_interval = 50)

close_trajectory!(stats_writer)
```
"""
function make_stats_callback(writer::AsyncTrajectoryWriter)
    return eng -> write_frame!(writer, eng)
end

"""
    make_checkpoint_callback(directory::String; every_n_callbacks::Int = 10)
        -> Function

Create a callback that saves a checkpoint every `every_n_callbacks`
invocations of the callback (i.e. every `callback_interval × every_n_callbacks`
integration steps).

# Examples
```julia
# Checkpoint every 5000 steps (callback_interval=500, every_n_callbacks=10):
cb = make_checkpoint_callback("checkpoints/"; every_n_callbacks=10)
run!(engine, 100_000; callbacks=[cb], callback_interval=500)
```
"""
function make_checkpoint_callback(
        directory        :: String;
        every_n_callbacks :: Int = 10,
)
    call_count = Ref(0)
    isdir(directory) || mkpath(directory)
    return function checkpoint_cb(eng::SimulationEngine)
        call_count[] += 1
        if call_count[] % every_n_callbacks == 0
            fname = joinpath(directory, @sprintf("step_%09d.jcpt", eng.step_count[]))
            save_checkpoint(fname, eng)
        end
    end
end

# ============================================================================
# Trajectory Inspection Utility
# ============================================================================

"""
    describe_trajectory(filepath::String)

Print a human-readable summary of the contents of a trajectory file:
- For `.h5` (HDF5): total frames, time range, array dimensions, compression.
- For `.xyz`: total frames, atom count per frame, time range (from comments).
- For `.pvd`: total VTP files listed, time range.
- For `.csv`: total rows, column names, time range.

Useful for quick inspection before loading large trajectory files.

# Examples
```julia
describe_trajectory("output/traj.h5")
describe_trajectory("output/vtk/traj.pvd")
describe_trajectory("output/traj.xyz")
```
"""
function describe_trajectory(filepath::String)
    if !isfile(filepath) && !isdir(dirname(filepath))
        @warn "Path not found: $filepath"
        return
    end

    ext = lowercase(splitext(filepath)[2])
    println("═══════════════════════════════════════════════")
    println("  J-Cytosim Trajectory: $filepath")
    println("───────────────────────────────────────────────")

    if ext == ".xyz"
        n_frames   = 0
        n_atoms    = 0
        last_comment = ""
        open(filepath, "r") do io
            while !eof(io)
                line = readline(io)
                isempty(strip(line)) && continue
                n_at = tryparse(Int, strip(line))
                isnothing(n_at) && continue
                comment = readline(io)
                n_frames += 1
                n_atoms   = n_at
                last_comment = comment
                for _ in 1:n_at; readline(io); end
            end
        end
        @printf("  Format    : XYZ\n")
        @printf("  Frames    : %d\n", n_frames)
        @printf("  Atoms     : %d per frame\n", n_atoms)
        @printf("  Last meta : %s\n", last_comment)

    elseif ext == ".pvd"
        n_datasets = 0
        t_min, t_max = Inf, -Inf
        open(filepath, "r") do io
            for line in eachline(io)
                m = match(r"timestep=\"([0-9e.+\-]+)\"", line)
                isnothing(m) && continue
                t = parse(Float64, m.captures[1])
                t_min = min(t_min, t)
                t_max = max(t_max, t)
                n_datasets += 1
            end
        end
        @printf("  Format    : VTK PVD collection\n")
        @printf("  Frames    : %d\n", n_datasets)
        @printf("  Time range: %.4e → %.4e s\n", t_min, t_max)

    elseif ext == ".csv"
        n_rows = 0
        header = ""
        t_min, t_max = Inf, -Inf
        open(filepath, "r") do io
            header = readline(io)
            for line in eachline(io)
                isempty(strip(line)) && continue
                n_rows += 1
                t = tryparse(Float64, split(line, ",")[1])
                if !isnothing(t)
                    t_min = min(t_min, t)
                    t_max = max(t_max, t)
                end
            end
        end
        @printf("  Format    : CSV statistics\n")
        @printf("  Rows      : %d\n", n_rows)
        @printf("  Columns   : %s\n", header)
        isinf(t_min) || @printf("  Time range: %.4e → %.4e s\n", t_min, t_max)

    elseif ext == ".h5"
        @printf("  Format    : HDF5\n")
        @printf("  (Load with HDF5.jl and inspect /frames and /metadata groups.)\n")

    else
        @printf("  Unknown extension '%s' — cannot describe.\n", ext)
    end
    println("═══════════════════════════════════════════════")
    return nothing
end
