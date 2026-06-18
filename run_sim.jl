# run_sim.jl
using JCytosim

function execute_run()
    println("======================================================")
    println("          Running External J-Cytosim Module          ")
    println("======================================================")

    # 1. Parse layout
    engine, writers = parse_simulation("config.toml")

    # 2. Relax constraints
    println("\n[Protocol] Relaxing initial system...")
    equilibrate!(engine, 400; convergence_tol = 1e-4, check_interval = 100, verbose = true)

    # 3. Setup streaming callbacks
    callbacks = make_trajectory_callback.(writers)

    # 4. Integrate
    println("\n[Protocol] Running production steps...")
    @time run!(engine, 2000; callbacks = callbacks, callback_interval = 100)

    # 5. Shutdown streams
    close_trajectory!.(writers)
    println("\nExecution complete. Output captured.")
end

execute_run()