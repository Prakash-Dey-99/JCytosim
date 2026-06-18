using Documenter
using JCytosim

makedocs(
    sitename = "JCytosim.jl Documentation",
    modules  = [JCytosim],
    remotes  = nothing,
    checkdocs = :none,
    warnonly  = true,
    pages    = [
        "Home"                => "index.md",
        "Data Types & Common" => "types.md",
        "Geometry & Spaces"   => "geometry.md",
        "Mechanics & Solvers" => "mechanics.md",
        "Kinetics"            => "kinetics.md",
        "Simulation Core"     => "core.md",
        "I/O & Trajectories"  => "io.md",
        "Visualization"       => "visualization.md",
    ]
)

deploydocs(
    repo = "github.com/yourusername/JCytosim.jl.git",
    devbranch = "main"
)