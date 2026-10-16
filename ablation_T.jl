using NPZ
include("ablation_common.jl")

name   = ARGS[1]
best_k = parse(Int, ARGS[2])

target_label = parse(Int, split(name, "-")[3][end:end])
reps = npzread("output/$(name)/label_$(target_label)_reps.npy")'
eps = parse(Int, match(r"[0-9]+$", name).match)

println("=== T ablation at k=$best_k (full pipeline) ===")
for T in [1, 3, 5, 10, 20]
    kept = rcov_quantum_filter_mt(reps, eps, best_k; iters=T)
    poison_removed = sum((.! kept)[end-eps+1:end])
    clean_removed = round(Int, 1.5*eps) - poison_removed
    println("T=$T -> poison_removed=$poison_removed, clean_removed=$clean_removed")
end