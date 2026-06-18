#=
================================================================================
 Visualization/Dashboard.jl  —  J-Cytosim Live Dashboard & Rendering Layer
================================================================================

 MODULE PURPOSE
 ──────────────
 This file implements all visualization utilities for J-Cytosim: live
 interactive dashboards, static snapshot renderers, statistical time-series
 plots, animation recorders, and a terminal ASCII fallback for headless
 environments.

 The visualization layer is built on the MAKIE ecosystem (Makie.jl), which
 provides a unified plotting API across three backends:
   - GLMakie   — native OpenGL window (desktop, fastest interactive)
   - WGLMakie  — WebGL in Jupyter Lab / Pluto notebooks
   - CairoMakie — vector/raster export (SVG, PDF, PNG, no interactivity)

 All Makie calls are CONDITIONAL on whether Makie is loaded in the calling
 session. If neither GLMakie, WGLMakie, nor CairoMakie is loaded, the module
 falls back to a pure-Julia terminal (ASCII) renderer that works in any
 environment, including HPC cluster head nodes with no display.


 LIVE DASHBOARD ARCHITECTURE (Observable Pattern)
 ──────────────────────────────────────────────────
 The live dashboard uses Makie's `Observable{T}` reactive primitives:

   1. `build_dashboard(engine)` — creates a `Figure` with multiple panels and
      wraps the visualized data (fiber node positions, motor positions, energy
      time series) in `Observable` objects.

   2. `update_dashboard!(dashboard, engine)` — called from a callback inside
      `run!` every N steps. It updates the `Observable` values in-place:
          `dashboard.fiber_points[] = _extract_fiber_points(engine.ps, engine.fs)`
      Makie's reactive graph automatically re-draws only the affected plot
      elements — no full redraw each update.

   3. `make_visualization_callback(dashboard; every=50)` — returns a closure
      for direct use in `Engine.run!`'s `callbacks` vector.

 This architecture keeps the simulation loop fully decoupled from the GUI
 thread: `Observable` updates are thread-safe and Makie's rendering runs in
 its own event loop.


 DASHBOARD PANELS
 ─────────────────
 The standard dashboard layout (3D simulation):

   ┌──────────────────────────┬────────────────────┐
   │  3D FIBER NETWORK        │  ENERGY HISTORY    │
   │  (fiber polylines +      │  (elastic energy   │
   │   motor scatter)         │   vs time)         │
   ├──────────────────────────┼────────────────────┤
   │  NODE SPEED HEATMAP      │  BINDING STATS     │
   │  (fiber colored by |v|)  │  (bound/unbound    │
   │                          │   handle fraction) │
   └──────────────────────────┴────────────────────┘

 For 2D simulations, the 3D panel becomes a 2D Axis instead.


 TERMINAL FALLBACK
 ──────────────────
 `render_terminal(engine; width=80, height=24)` produces a character-art
 projection of the simulation state using Unicode block characters. Works
 in any Julia REPL or HPC terminal without any plotting library.


 ANIMATION RECORDING
 ────────────────────
 `record_animation(engine, filepath, n_steps; fps=30, step_interval=10)`
 runs the simulation while capturing dashboard frames via `Makie.record`,
 producing an MP4 or GIF directly.

================================================================================
=#

using StaticArrays
using LinearAlgebra
using Printf

# ============================================================================
# Makie Availability Detection
# ============================================================================

"""
    _makie_module() -> Module or nothing

Return the loaded Makie backend module (GLMakie, WGLMakie, or CairoMakie)
if any is available in the current Julia session, or `nothing` if none is
loaded. Checks in order of interactive preference.
"""
function _makie_module()
    for name in (:GLMakie, :WGLMakie, :CairoMakie, :Makie)
        isdefined(Main, name) && return getfield(Main, name)
    end
    return nothing
end

"""
    makie_available() -> Bool

Return `true` if any Makie backend is loaded in the current session.

# Examples
```julia
using GLMakie   # or WGLMakie, CairoMakie
makie_available()   # true
```
"""
makie_available() = !isnothing(_makie_module())

"""
    _require_makie(fn_name::String)

Throw an `ErrorException` with a helpful install message if no Makie backend
is loaded. Called at the top of every interactive visualization function.
"""
function _require_makie(fn_name::String)
    makie_available() && return
    error("""
$fn_name requires a Makie backend. Install and load one of:
    using GLMakie    # native desktop window (recommended for interactive use)
    using WGLMakie   # Jupyter Lab / Pluto notebook
    using CairoMakie # static PNG/SVG/PDF export (no window)

Install: `import Pkg; Pkg.add("GLMakie")`
""")
end

# ============================================================================
# Color Palettes & Style Constants
# ============================================================================

"""JCytosim default fiber species color palette (RGBA tuples, values in [0,1])."""
const FIBER_COLORS = [
    (0.22f0, 0.55f0, 0.85f0, 0.9f0),   # actin-blue
    (0.85f0, 0.33f0, 0.22f0, 0.9f0),   # microtubule-red
    (0.28f0, 0.72f0, 0.42f0, 0.9f0),   # green (IF)
    (0.75f0, 0.55f0, 0.10f0, 0.9f0),   # gold
    (0.60f0, 0.30f0, 0.75f0, 0.9f0),   # purple
    (0.90f0, 0.60f0, 0.20f0, 0.9f0),   # orange
]

"""Motor complex body color."""
const MOTOR_COLOR  = (0.95f0, 0.85f0, 0.10f0, 1.0f0)   # bright yellow

"""Fiber line width in points."""
const FIBER_LINEWIDTH = 2.0f0

"""Motor scatter marker size."""
const MOTOR_MARKERSIZE = 8.0f0

"""Background color for the 3D panel."""
const BG_COLOR = (0.08f0, 0.08f0, 0.12f0, 1.0f0)

# ============================================================================
# Data Extraction Utilities (CPU, no Makie dependency)
# ============================================================================

"""
    _extract_fiber_points(ps::PointSystem{D,T,AT}, fs::FiberSystem{D,T,AT},
                           type_id_filter::Union{Int,Nothing}=nothing)
        -> Vector{NTuple{D,Float32}}

Extract fiber node positions as a flat `Vector` of D-tuples with `NaN`
sentinels between fibers (the standard Makie multi-line format).

For D=2 returns `Vector{NTuple{2,Float32}}`; for D=3 returns
`Vector{NTuple{3,Float32}}`. Caller converts to Makie `Point2f` / `Point3f`.

# Arguments
- `type_id_filter`: If not `nothing`, include only fibers with
  `fs.type_id[i] == type_id_filter`. Use to render different species
  with different styles.
"""
function _extract_fiber_points(
        ps             :: PointSystem{D,T,AT},
        fs             :: FiberSystem{D,T,AT},
        type_id_filter :: Union{Int,Nothing} = nothing,
) where {D, T<:AbstractFloat, AT<:AbstractVector{T}}
    # Pre-count active nodes for pre-allocation.
    n_pts = sum(
        Int(fs.n_points[i]) + 1   # +1 for NaN sentinel
        for i in 1:fs.capacity
        if fs.active[i] && (isnothing(type_id_filter) || Int(fs.type_id[i]) == type_id_filter),
        init = 0,
    )

    if D == 3
        pts = Vector{Tuple{Float32,Float32,Float32}}(undef, n_pts)
    else
        pts = Vector{Tuple{Float32,Float32}}(undef, n_pts)
    end

    idx = 0
    @inbounds for i in 1:fs.capacity
        fs.active[i] || continue
        (!isnothing(type_id_filter) && Int(fs.type_id[i]) != type_id_filter) && continue

        nₚ   = Int(fs.n_points[i])
        base = (i - 1) * fs.stride

        for j in 0:(nₚ - 1)
            g = base + j + 1
            idx += 1
            if D == 3
                pts[idx] = (Float32(ps.positions[1][g]),
                             Float32(ps.positions[2][g]),
                             Float32(ps.positions[3][g]))
            else
                pts[idx] = (Float32(ps.positions[1][g]),
                             Float32(ps.positions[2][g]))
            end
        end

        # NaN sentinel to break the polyline between fibers.
        idx += 1
        pts[idx] = D == 3 ? (NaN32, NaN32, NaN32) : (NaN32, NaN32)
    end

    return pts[1:idx]
end

"""
    _extract_motor_positions(cs::ComplexSystem{D,T,N,AT})
        -> Vector{NTuple{D,Float32}}

Extract active motor complex body positions as a flat position vector.
"""
function _extract_motor_positions(cs::ComplexSystem{D,T,N,AT}) where {D,T,N,AT}
    n_act = Int(cs.n_active)
    if D == 3
        pts = Vector{Tuple{Float32,Float32,Float32}}(undef, n_act)
    else
        pts = Vector{Tuple{Float32,Float32}}(undef, n_act)
    end

    k = 0
    @inbounds for i in 1:cs.capacity
        cs.active[i] || continue
        k += 1
        if D == 3
            pts[k] = (Float32(cs.positions[1][i]),
                       Float32(cs.positions[2][i]),
                       Float32(cs.positions[3][i]))
        else
            pts[k] = (Float32(cs.positions[1][i]),
                       Float32(cs.positions[2][i]))
        end
    end

    return pts[1:k]
end

"""
    _extract_node_speeds(ps::PointSystem{D,T,AT}, fs::FiberSystem{D,T,AT})
        -> (positions::Vector, speeds::Vector{Float32})

Extract active node positions and their scalar speed magnitudes for
speed-heatmap rendering. Returns parallel vectors.
"""
function _extract_node_speeds(
        ps :: PointSystem{D,T,AT},
        fs :: FiberSystem{D,T,AT},
) where {D,T,AT}
    n_act = Int(ps.n_active)
    if D == 3
        positions = Vector{Tuple{Float32,Float32,Float32}}(undef, n_act)
    else
        positions = Vector{Tuple{Float32,Float32}}(undef, n_act)
    end
    speeds = Vector{Float32}(undef, n_act)

    k = 0
    @inbounds for i in 1:fs.capacity
        fs.active[i] || continue
        nₚ   = Int(fs.n_points[i])
        base = (i - 1) * fs.stride
        for j in 0:(nₚ-1)
            g = base + j + 1
            ps.active[g] || continue
            k += 1
            if D == 3
                positions[k] = (Float32(ps.positions[1][g]),
                                 Float32(ps.positions[2][g]),
                                 Float32(ps.positions[3][g]))
                spd = sqrt(ps.velocities[1][g]^2 + ps.velocities[2][g]^2 + ps.velocities[3][g]^2)
            else
                positions[k] = (Float32(ps.positions[1][g]),
                                 Float32(ps.positions[2][g]))
                spd = sqrt(ps.velocities[1][g]^2 + ps.velocities[2][g]^2)
            end
            speeds[k] = Float32(spd)
        end
    end

    return positions[1:k], speeds[1:k]
end

# ============================================================================
# DashboardState — Observable Container for Live Updates
# ============================================================================

"""
    DashboardState{D}

Mutable container holding all Makie `Observable` objects for the live
simulation dashboard. The `Figure` and all plot elements reference these
observables; updating them via `update_dashboard!` triggers immediate
reactive re-rendering.

# Fields
- `figure`: The Makie `Figure` object (top-level window/canvas).
- `fiber_points_obs`: `Observable{Vector}` of fiber polyline points (with NaN
  separators). Updated each refresh with current node positions.
- `motor_points_obs`: `Observable{Vector}` of motor body positions.
- `node_speeds_obs`: Pair `(positions_obs, speeds_obs)` for the speed heatmap.
- `time_history`: `Observable{Vector{Float64}}` — simulation time [s] for each snapshot.
- `energy_history`: `Observable{Vector{Float64}}` — elastic energy [pN·μm] per snapshot.
- `bound_fraction_history`: `Observable{Vector{Float64}}` — fraction of handles bound.
- `mean_speed_history`: `Observable{Vector{Float64}}` — mean node speed [μm/s].
- `title_obs`: `Observable{String}` — dashboard title updated with current time/step.
- `D`: Spatial dimension (`2` or `3`). Determines Axis vs Axis3 layout.
- `max_history`: Maximum number of history points kept before rolling.
"""
mutable struct DashboardState{D}
    figure                :: Any   # Makie.Figure
    fiber_points_obs      :: Any   # Observable{Vector{Point{D,Float32}}}
    motor_points_obs      :: Any   # Observable{Vector{Point{D,Float32}}}
    node_positions_obs    :: Any   # Observable{Vector{Point{D,Float32}}}
    node_speeds_obs       :: Any   # Observable{Vector{Float32}}
    time_history          :: Any   # Observable{Vector{Float64}}
    energy_history        :: Any   # Observable{Vector{Float64}}
    bound_fraction_history :: Any  # Observable{Vector{Float64}}
    mean_speed_history    :: Any   # Observable{Vector{Float64}}
    title_obs             :: Any   # Observable{String}
    D                     :: Int
    max_history           :: Int
end

function Base.show(io::IO, d::DashboardState{D}) where {D}
    mk = _makie_module()
    avail = isnothing(mk) ? "(Makie not loaded)" : "($(nameof(mk)) backend)"
    print(io, "DashboardState{$D} $avail")
end

# ============================================================================
# build_dashboard — Construct Live Dashboard
# ============================================================================

"""
    build_dashboard(engine::SimulationEngine{D,T,N,AT};
                    max_history::Int = 500,
                    resolution::Tuple{Int,Int} = (1200, 800),
                    title::String = "J-Cytosim Live Dashboard") -> DashboardState{D}

Construct a live Makie dashboard for the given simulation engine.

Creates a `Figure` with four panels (network view, energy history, speed
heatmap, binding statistics) and wraps all visualized data in `Observable`
objects. The returned `DashboardState` should be passed to
`update_dashboard!` each time you want to refresh the display, and to
`make_visualization_callback` to integrate with `Engine.run!`.

# Arguments
- `engine`: The simulation engine to visualize.
- `max_history`: Maximum number of historical data points kept for time-
  series panels (older points are dropped in a rolling-window fashion).
- `resolution`: Window size `(width, height)` in pixels.
- `title`: Figure title string.

# Returns
A `DashboardState{D}` with all observables initialized to the engine's
current state.

# Requires
A Makie backend must be loaded (`using GLMakie`, `WGLMakie`, or `CairoMakie`).

# Examples
```julia
using GLMakie
engine, _, _ = parse_simulation("sim.toml")
dash = build_dashboard(engine; resolution=(1400, 900))
display(dash.figure)

run!(engine, 100_000;
     callbacks = [make_visualization_callback(dash; every=100)],
     callback_interval = 1)
```
"""
function build_dashboard(
        engine      :: SimulationEngine{D,T,N,AT};
        max_history :: Int   = 500,
        resolution  :: Tuple{Int,Int} = (1200, 800),
        title       :: String = "J-Cytosim Live Dashboard",
) where {D, T, N, AT}
    _require_makie("build_dashboard")
    Mk = _makie_module()

    # ── Extract initial data ────────────────────────────────────────────────
    init_fiber_pts  = _extract_fiber_points(engine.ps, engine.fs)
    init_motor_pts  = _extract_motor_positions(engine.cs)
    init_node_pos, init_node_spd = _extract_node_speeds(engine.ps, engine.fs)

    # ── Create observables ─────────────────────────────────────────────────
    # Convert raw tuples to Makie Point types using eval to avoid hard dependency.
    PointT = D == 3 ? Mk.Point3f : Mk.Point2f

    fiber_pts_obs  = Mk.Observable(PointT.(init_fiber_pts))
    motor_pts_obs  = Mk.Observable(PointT.(init_motor_pts))
    node_pos_obs   = Mk.Observable(PointT.(init_node_pos))
    node_spd_obs   = Mk.Observable(Vector{Float32}(init_node_spd))

    t_hist   = Mk.Observable([engine.time[]])
    e_hist   = Mk.Observable([Float64(elastic_energy(engine.ps, engine.fs, engine.fiber_type_params))])
    bf_hist  = Mk.Observable([_bound_fraction(engine.cs)])
    ms_hist  = Mk.Observable([Float64(mean_node_speed(engine.ps))])
    title_ob = Mk.Observable(title)

    # ── Build Figure layout ────────────────────────────────────────────────
    fig = Mk.Figure(resolution = resolution, backgroundcolor = :black)

    # Top-level title
    Mk.Label(fig[0, 1:2], title_ob; fontsize=18, color=:white,
             font=:bold, tellwidth=false)

    # Panel 1: 3D/2D network view
    if D == 3
        ax1 = Mk.Axis3(fig[1,1];
            backgroundcolor = Mk.RGBAf(BG_COLOR...),
            xlabel="x (μm)", ylabel="y (μm)", zlabel="z (μm)",
            xlabelcolor=:lightgray, ylabelcolor=:lightgray, zlabelcolor=:lightgray,
            xticklabelcolor=:lightgray, yticklabelcolor=:lightgray, zticklabelcolor=:lightgray,
        )
    else
        ax1 = Mk.Axis(fig[1,1];
            backgroundcolor = Mk.RGBAf(BG_COLOR...),
            xlabel="x (μm)", ylabel="y (μm)",
            xlabelcolor=:lightgray, ylabelcolor=:lightgray,
        )
    end
    Mk.lines!(ax1, fiber_pts_obs; color=Mk.RGBAf(FIBER_COLORS[1]...), linewidth=FIBER_LINEWIDTH)
    Mk.scatter!(ax1, motor_pts_obs; color=Mk.RGBAf(MOTOR_COLOR...), markersize=MOTOR_MARKERSIZE)

    # Panel 2: Energy history
    ax2 = Mk.Axis(fig[1,2];
        xlabel="Time (s)", ylabel="Elastic Energy (pN·μm)",
        title="Elastic Energy", titlecolor=:lightgray,
        xlabelcolor=:lightgray, ylabelcolor=:lightgray,
        backgroundcolor=Mk.RGBAf(0.1f0, 0.1f0, 0.15f0, 1.0f0),
    )
    Mk.lines!(ax2, t_hist, e_hist; color=:cyan, linewidth=1.5)

    # Panel 3: Node speed heatmap (scatter colored by speed)
    if D == 3
        ax3 = Mk.Axis3(fig[2,1];
            backgroundcolor = Mk.RGBAf(BG_COLOR...),
            xlabel="x (μm)", ylabel="y (μm)", zlabel="z (μm)",
            xlabelcolor=:lightgray, ylabelcolor=:lightgray, zlabelcolor=:lightgray,
        )
    else
        ax3 = Mk.Axis(fig[2,1];
            backgroundcolor = Mk.RGBAf(BG_COLOR...),
            xlabel="x (μm)", ylabel="y (μm)",
        )
    end
    speed_sc = Mk.scatter!(ax3, node_pos_obs;
        color      = node_spd_obs,
        colormap   = :plasma,
        markersize = 4,
    )
    Mk.Colorbar(fig[2,1][1,2], speed_sc; label="Speed (μm/s)", labelcolor=:lightgray)

    # Panel 4: Binding fraction history
    ax4 = Mk.Axis(fig[2,2];
        xlabel="Time (s)", ylabel="Bound fraction",
        title="Motor Binding", titlecolor=:lightgray,
        ylims=(0.0, 1.0),
        xlabelcolor=:lightgray, ylabelcolor=:lightgray,
        backgroundcolor=Mk.RGBAf(0.1f0, 0.1f0, 0.15f0, 1.0f0),
    )
    Mk.lines!(ax4, t_hist, bf_hist; color=:orange, linewidth=1.5)

    # Resize columns equally
    Mk.colsize!(fig.layout, 1, Mk.Relative(0.6))

    return DashboardState{D}(
        fig,
        fiber_pts_obs, motor_pts_obs,
        node_pos_obs, node_spd_obs,
        t_hist, e_hist, bf_hist, ms_hist,
        title_ob, D, max_history,
    )
end

# ============================================================================
# update_dashboard! — Reactive State Refresh
# ============================================================================

"""
    update_dashboard!(dash::DashboardState{D}, engine::SimulationEngine) where {D}

Refresh all observables in `dash` with the current state of `engine`.
Makie's reactive graph triggers re-rendering of all connected plot elements
automatically upon observable update.

Call this from a callback inside `Engine.run!` (see `make_visualization_callback`)
or manually after `step!(engine)` for interactive exploration.

All array copies happen on the CALLING THREAD (typically the main simulation
thread). For GPU-backed engines, this triggers device→host transfers of the
position and velocity arrays.

# Returns
`dash`, for chaining convenience.
"""
function update_dashboard!(dash::DashboardState{D}, engine::SimulationEngine) where {D}
    makie_available() || return dash
    Mk = _makie_module()
    PointT = D == 3 ? Mk.Point3f : Mk.Point2f

    # Update fiber and motor positions.
    dash.fiber_points_obs[] = PointT.(_extract_fiber_points(engine.ps, engine.fs))
    dash.motor_points_obs[] = PointT.(_extract_motor_positions(engine.cs))

    node_pos, node_spd = _extract_node_speeds(engine.ps, engine.fs)
    dash.node_positions_obs[] = PointT.(node_pos)
    dash.node_speeds_obs[]    = node_spd

    # Append to history (rolling window).
    t   = engine.time[]
    E   = Float64(elastic_energy(engine.ps, engine.fs, engine.fiber_type_params))
    bf  = _bound_fraction(engine.cs)
    v̄   = Float64(mean_node_speed(engine.ps))

    _append_history!(dash.time_history,           t,  dash.max_history)
    _append_history!(dash.energy_history,          E,  dash.max_history)
    _append_history!(dash.bound_fraction_history,  bf, dash.max_history)
    _append_history!(dash.mean_speed_history,      v̄,  dash.max_history)

    # Update title with current time and step.
    dash.title_obs[] = @sprintf("J-Cytosim — t=%.4e s  |  step=%d  |  bound=%.1f%%",
                                 t, engine.step_count[], 100*bf)

    return dash
end

"""    _append_history!(obs, val, max_len) — append `val` to a rolling history observable."""
function _append_history!(obs, val, max_len::Int)
    arr = copy(obs[])
    push!(arr, val)
    length(arr) > max_len && popfirst!(arr)
    obs[] = arr
end

"""    _bound_fraction(cs) — fraction of active handles that are bound."""
function _bound_fraction(cs::ComplexSystem{D,T,N,AT}) where {D,T,N,AT}
    n_total = 0
    n_bound = 0
    @inbounds for i in 1:cs.capacity
        cs.active[i] || continue
        rec = cs.handles[i]
        for k in 1:N
            n_total += 1
            n_bound += (rec[k] != Int32(0)) ? 1 : 0
        end
    end
    return n_total > 0 ? Float64(n_bound) / Float64(n_total) : 0.0
end

# ============================================================================
# Static Snapshot Rendering
# ============================================================================

"""
    render_snapshot(engine::SimulationEngine{D,T,N,AT};
                    resolution=(800,600), colorby=:species,
                    show_motors=true, show_speeds=false,
                    title="") -> Figure

Render a single static snapshot of the simulation state and return the
Makie `Figure`. Useful for publication-quality figures and quick inspection
without setting up a live dashboard.

# Arguments
- `colorby`: How to color fiber nodes:
  - `:species` — one color per fiber species (default).
  - `:speed` — color nodes by `|velocity|` using the `:plasma` colormap.
  - `:fiber` — one color per fiber (index-based).
- `show_motors`: Render motor complex bodies as scatter points (default `true`).
- `show_speeds`: Add a speed colorbar (only meaningful when `colorby=:speed`).

# Returns
A Makie `Figure`. Call `display(fig)` to show it, or
`Makie.save("snapshot.png", fig)` to export.

# Examples
```julia
using CairoMakie
fig = render_snapshot(engine; colorby=:speed, title="t=1.0 ms")
save("snapshot.png", fig; px_per_unit=2)
```
"""
function render_snapshot(
        engine     :: SimulationEngine{D,T,N,AT};
        resolution :: Tuple{Int,Int} = (800, 600),
        colorby    :: Symbol = :species,
        show_motors :: Bool  = true,
        show_speeds :: Bool  = false,
        title       :: String = "",
) where {D,T,N,AT}
    _require_makie("render_snapshot")
    Mk = _makie_module()
    PointT = D == 3 ? Mk.Point3f : Mk.Point2f

    fig = Mk.Figure(resolution=resolution, backgroundcolor=:black)
    ax  = D == 3 ?
        Mk.Axis3(fig[1,1]; backgroundcolor=Mk.RGBAf(BG_COLOR...),
                  xlabel="x (μm)", ylabel="y (μm)", zlabel="z (μm)") :
        Mk.Axis(fig[1,1];  backgroundcolor=Mk.RGBAf(BG_COLOR...),
                 xlabel="x (μm)", ylabel="y (μm)")

    if colorby == :speed
        node_pos, node_spd = _extract_node_speeds(engine.ps, engine.fs)
        if !isempty(node_pos)
            sc = Mk.scatter!(ax, PointT.(node_pos);
                color=node_spd, colormap=:plasma, markersize=3)
            show_speeds && Mk.Colorbar(fig[1,2], sc; label="Speed (μm/s)")
        end
    else
        # Plot per-species with distinct colors.
        n_species = length(engine.fiber_type_params)
        for s in 1:n_species
            pts = _extract_fiber_points(engine.ps, engine.fs, s)
            isempty(pts) && continue
            col = FIBER_COLORS[mod1(s, length(FIBER_COLORS))]
            Mk.lines!(ax, PointT.(pts); color=Mk.RGBAf(col...), linewidth=FIBER_LINEWIDTH)
        end
    end

    if show_motors
        mpts = _extract_motor_positions(engine.cs)
        !isempty(mpts) && Mk.scatter!(ax, PointT.(mpts);
            color=Mk.RGBAf(MOTOR_COLOR...), markersize=MOTOR_MARKERSIZE, marker=:diamond)
    end

    if !isempty(title)
        Mk.Label(fig[0,1], title; fontsize=14, color=:white, tellwidth=false)
    end

    return fig
end

"""
    save_snapshot(engine::SimulationEngine, filepath::String; kwargs...)

Render and immediately save a static snapshot to `filepath`.
The file format is inferred from the extension (`.png`, `.svg`, `.pdf`).

# Examples
```julia
using CairoMakie
save_snapshot(engine, "output/t1ms.png"; resolution=(1200,900), colorby=:speed)
```
"""
function save_snapshot(engine::SimulationEngine, filepath::String; kwargs...)
    _require_makie("save_snapshot")
    Mk = _makie_module()
    fig = render_snapshot(engine; kwargs...)
    Mk.save(filepath, fig)
    @info "Snapshot saved: $filepath"
    return nothing
end

# ============================================================================
# Statistics Plot
# ============================================================================

"""
    plot_statistics(stats_history::Vector{<:EngineStats};
                    resolution=(1000, 700)) -> Figure

Plot a four-panel time-series figure from a vector of `EngineStats` snapshots
collected during a simulation run.

# Arguments
- `stats_history`: A `Vector{EngineStats{T}}` collected by a stats-recording
  callback (see `make_stats_recording_callback`).

# Returns
A Makie `Figure` with panels for:
  1. Elastic energy [pN·μm] vs time
  2. Mean node speed [μm/s] vs time
  3. Bound handle count vs time
  4. KMC events per step vs time

# Examples
```julia
using CairoMakie
stats = EngineStats[]
record_cb = make_stats_recording_callback(stats)
run!(engine, 10_000; callbacks=[record_cb], callback_interval=100)
fig = plot_statistics(stats)
save("stats.pdf", fig)
```
"""
function plot_statistics(
        stats_history :: Vector{<:EngineStats};
        resolution    :: Tuple{Int,Int} = (1000, 700),
)
    _require_makie("plot_statistics")
    Mk = _makie_module()

    times    = [s.time          for s in stats_history]
    energies = [s.elastic_energy for s in stats_history]
    speeds   = [s.mean_speed    for s in stats_history]
    n_bound  = [s.n_bound_handles for s in stats_history]
    n_events = [s.n_kinetic_events for s in stats_history]

    fig = Mk.Figure(resolution=resolution)

    ax1 = Mk.Axis(fig[1,1]; xlabel="t (s)", ylabel="Elastic E (pN·μm)", title="Elastic Energy")
    Mk.lines!(ax1, times, energies; color=:steelblue)

    ax2 = Mk.Axis(fig[1,2]; xlabel="t (s)", ylabel="|v̄| (μm/s)", title="Mean Node Speed")
    Mk.lines!(ax2, times, speeds; color=:tomato)

    ax3 = Mk.Axis(fig[2,1]; xlabel="t (s)", ylabel="Bound handles", title="Motor Binding")
    Mk.lines!(ax3, times, n_bound; color=:orange)

    ax4 = Mk.Axis(fig[2,2]; xlabel="t (s)", ylabel="Events / step", title="KMC Events")
    Mk.barplot!(ax4, times, n_events; color=:mediumpurple)

    Mk.linkxaxes!(ax1, ax2, ax3, ax4)
    return fig
end

# ============================================================================
# Animation Recording
# ============================================================================

"""
    record_animation(engine::SimulationEngine, filepath::String, n_steps::Int;
                     fps::Int = 30, step_interval::Int = 10,
                     resolution=(800,600), colorby::Symbol=:species) -> Nothing

Run the simulation for `n_steps` steps while recording a video animation.
One frame is captured every `step_interval` integration steps.

The output format is inferred from `filepath`:
  - `.mp4` — H.264 video (requires FFMPEG in PATH)
  - `.gif` — animated GIF

# Arguments
- `engine`: The simulation engine (mutated by running).
- `filepath`: Output file path.
- `n_steps`: Total integration steps to run.
- `fps`: Video frame rate.
- `step_interval`: Integration steps between recorded frames.
- `resolution`, `colorby`: Passed to `render_snapshot` for each frame.

# Example
```julia
using GLMakie
record_animation(engine, "output/cytosim.mp4", 10_000;
                 fps=30, step_interval=20, colorby=:speed)
```
"""
function record_animation(
        engine        :: SimulationEngine,
        filepath      :: String,
        n_steps       :: Int;
        fps           :: Int    = 30,
        step_interval :: Int    = 10,
        resolution    :: Tuple{Int,Int} = (800, 600),
        colorby       :: Symbol = :species,
)
    _require_makie("record_animation")
    Mk = _makie_module()

    # Build the figure once; we'll update its observables each frame.
    dash = build_dashboard(engine; max_history=1000, resolution=resolution)

    n_frames = cld(n_steps, step_interval)
    @info "Recording $n_frames frames at $fps fps → $filepath"

    Mk.record(dash.figure, filepath, 1:n_frames; framerate=fps) do frame_idx
        # Run step_interval steps then update the dashboard.
        for _ in 1:step_interval
            step!(engine)
        end
        update_dashboard!(dash, engine)
    end

    @info "Animation saved: $filepath"
    return nothing
end

# ============================================================================
# Callback Factories
# ============================================================================

"""
    make_visualization_callback(dash::DashboardState; every::Int = 50) -> Function

Create a callback function for use with `Engine.run!` that refreshes the
live dashboard every `every` invocations of the callback.

The total visual update frequency in simulation steps is:
    `callback_interval × every`

Keep `every ≥ 10` for smooth performance — updating observables faster than
the display's refresh rate (~60 Hz) wastes CPU time.

# Examples
```julia
using GLMakie
dash = build_dashboard(engine)
display(dash.figure)

run!(engine, 100_000;
     callbacks         = [make_visualization_callback(dash; every=50)],
     callback_interval = 10)   # update dashboard every 500 steps
```
"""
function make_visualization_callback(dash::DashboardState; every::Int = 50)
    call_count = Ref(0)
    return function viz_cb(eng::SimulationEngine)
        call_count[] += 1
        if call_count[] % every == 0
            update_dashboard!(dash, eng)
        end
    end
end

"""
    make_stats_recording_callback(buffer::Vector{<:EngineStats}) -> Function

Create a callback that appends an `EngineStats` snapshot to `buffer` on each
invocation. The accumulated buffer can later be passed to `plot_statistics`.

# Examples
```julia
stats = EngineStats[]
run!(engine, 50_000; callbacks=[make_stats_recording_callback(stats)], callback_interval=200)
fig = plot_statistics(stats)
```
"""
function make_stats_recording_callback(buffer::Vector)
    return function stats_record_cb(eng::SimulationEngine)
        push!(buffer, collect_stats(eng))
    end
end

# ============================================================================
# Terminal / ASCII Fallback Renderer
# ============================================================================

"""
    render_terminal(engine::SimulationEngine{D,T,N,AT};
                    width::Int = 80, height::Int = 24,
                    projection::Symbol = :xy) -> String

Render a Unicode block-character projection of the simulation state suitable
for display in any terminal. Works with no plotting library installed.

Each fiber node is projected onto the chosen 2D plane and represented as a
block character `█`. Motor bodies are shown as `◆`. The confining box (if
any) is shown as a border.

# Arguments
- `width`, `height`: Terminal character dimensions (default 80×24).
- `projection`: Which plane to project onto for 3D simulations:
  `:xy` (default), `:xz`, or `:yz`.

# Returns
A `String` containing the rendered frame. Print it with `println(render_terminal(engine))`.

# Examples
```julia
# Print a live terminal animation:
run!(engine, 10_000;
     callbacks = [eng -> (print(\"\\e[H\"); println(render_terminal(eng)))],
     callback_interval = 100)
```
"""
function render_terminal(
        engine     :: SimulationEngine{D,T,N,AT};
        width      :: Int    = 80,
        height     :: Int    = 24,
        projection :: Symbol = :xy,
) where {D,T,N,AT}
    ps = engine.ps
    fs = engine.fs
    cs = engine.cs

    # Determine projection axes.
    ax1, ax2 = if D == 2
        1, 2
    elseif projection == :xy
        1, 2
    elseif projection == :xz
        1, 3
    else  # :yz
        2, 3
    end
    ax1 = min(ax1, D)
    ax2 = min(ax2, D)

    # Find bounding box from active nodes.
    xmin, xmax = Inf, -Inf
    ymin, ymax = Inf, -Inf
    @inbounds for g in 1:ps.capacity
        ps.active[g] || continue
        x, y = Float64(ps.positions[ax1][g]), Float64(ps.positions[ax2][g])
        xmin = min(xmin, x); xmax = max(xmax, x)
        ymin = min(ymin, y); ymax = max(ymax, y)
    end
    isinf(xmin) && return "(no active nodes)"

    # Add 5% margin.
    Δx = max(xmax - xmin, 0.01); Δy = max(ymax - ymin, 0.01)
    xmin -= 0.05*Δx; xmax += 0.05*Δx
    ymin -= 0.05*Δy; ymax += 0.05*Δy

    # Allocate character grid.
    grid = fill(' ', height, width)
    for col in 1:width; grid[1,col] = grid[height,col] = '─'; end
    for row in 1:height; grid[row,1] = grid[row,width] = '│'; end
    grid[1,1] = grid[1,width] = grid[height,1] = grid[height,width] = '+'

    # Helper: world coords → grid indices.
    to_grid = (x, y) -> begin
        col = clamp(round(Int, (x - xmin) / (xmax - xmin) * (width  - 2)) + 2, 2, width  - 1)
        row = clamp(round(Int, (1.0 - (y - ymin) / (ymax - ymin)) * (height - 2)) + 2, 2, height - 1)
        (row, col)
    end

    # Plot fiber nodes.
    @inbounds for i in 1:fs.capacity
        fs.active[i] || continue
        nₚ = Int(fs.n_points[i]); base = (i-1)*fs.stride
        for j in 0:(nₚ-1)
            g = base + j + 1
            ps.active[g] || continue
            x = Float64(ps.positions[ax1][g])
            y = Float64(ps.positions[ax2][g])
            row, col = to_grid(x, y)
            grid[row, col] = '█'
        end
    end

    # Plot motor bodies.
    @inbounds for i in 1:cs.capacity
        cs.active[i] || continue
        x = Float64(cs.positions[min(ax1,D)][i])
        y = Float64(cs.positions[min(ax2,D)][i])
        row, col = to_grid(x, y)
        grid[row, col] = '◆'
    end

    # Build output string.
    buf = IOBuffer()
    proj_name = D == 2 ? "XY" : String(projection)
    @printf(buf, "  J-Cytosim  t=%.4e s  step=%d  proj=%s  [█=fiber ◆=motor]\n",
            engine.time[], engine.step_count[], proj_name)
    for row in 1:height
        println(buf, String(grid[row, :]))
    end

    return String(take!(buf))
end

"""
    make_terminal_callback(; every::Int=1, projection::Symbol=:xy) -> Function

Create a callback that clears the terminal and prints an ASCII visualization
of the simulation state. Works in any REPL or terminal without Makie.

# Examples
```julia
run!(engine, 10_000;
     callbacks = [make_terminal_callback(projection=:xz)],
     callback_interval = 200)
```
"""
function make_terminal_callback(; every::Int = 1, projection::Symbol = :xy)
    call_count = Ref(0)
    return function term_cb(eng::SimulationEngine)
        call_count[] += 1
        if call_count[] % every == 0
            print("\e[H\e[2J")   # ANSI: move cursor home + clear screen
            print(render_terminal(eng; projection=projection))
        end
    end
end

# ============================================================================
# Summary Display Utility
# ============================================================================

"""
    show_stats_table(stats_history::Vector{<:EngineStats})

Print a formatted ASCII table summarizing a `EngineStats` history vector.
Includes min/max/mean for energy, speed, and bound handles.

# Examples
```julia
stats = EngineStats[]
run!(engine, 10_000; callbacks=[make_stats_recording_callback(stats)], callback_interval=100)
show_stats_table(stats)
```
"""
function show_stats_table(stats_history::Vector{<:EngineStats{T}}) where {T}
    isempty(stats_history) && (println("(no stats recorded)"); return)

    energies = [s.elastic_energy for s in stats_history]
    speeds   = [s.mean_speed     for s in stats_history]
    n_bound  = [s.n_bound_handles for s in stats_history]
    t_span   = stats_history[end].time - stats_history[1].time

    println("═══════════════════════════════════════════════════════")
    println("  J-Cytosim Statistics Summary")
    @printf("  Frames: %d  |  Time span: %.4e s\n", length(stats_history), t_span)
    println("───────────────────────────────────────────────────────")
    @printf("  %-22s  %12s  %12s  %12s\n", "Quantity", "Min", "Mean", "Max")
    println("  " * "─"^60)
    @printf("  %-22s  %12.4e  %12.4e  %12.4e\n",
            "Elastic Energy (pN·μm)", minimum(energies), sum(energies)/length(energies), maximum(energies))
    @printf("  %-22s  %12.4e  %12.4e  %12.4e\n",
            "Mean Speed (μm/s)", minimum(speeds), sum(speeds)/length(speeds), maximum(speeds))
    @printf("  %-22s  %12d  %12.1f  %12d\n",
            "Bound Handles", minimum(n_bound), sum(n_bound)/length(n_bound), maximum(n_bound))
    println("═══════════════════════════════════════════════════════")
    return nothing
end
