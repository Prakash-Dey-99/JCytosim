module JCytosim

# Import libraries configured via our terminal setup
using LinearAlgebra, Statistics, Printf, Random, TOML
using StaticArrays, KernelAbstractions, Adapt, Atomix, CellListMap

# Include files in strict execution dependency order
include("Common/Types.jl")
include("Geometry/Spaces.jl")
include("Kinetics/Stochastic.jl")
include("Mechanics/Elasticity.jl")
include("Mechanics/Sterics.jl")
include("Mechanics/Solvers.jl")
include("Core/Kernels.jl")
include("Core/Engine.jl")
include("IO/Trajectory.jl")
include("IO/Parser.jl")
include("Visualization/Dashboard.jl")

# Export public API
export parse_simulation, step!, run!, equilibrate!, reset_time!
export PointSystem, FiberSystem, ComplexSystem, SimulationEngine
export SphereSpace, BoxSpace, CylinderSpace
export make_trajectory_callback, close_trajectory!

end # module JCytosim