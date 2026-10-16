using NPZ, Random, StatsBase, Statistics
include("ablation_common.jl")

name         = ARGS[1]
best_k_dkk17 = parse(Int, ARGS[2])
best_k_mt    = parse(Int, ARGS[3])
n_trials     = 10

target_label = parse(Int, split(name, "-")[3][end:end])
reps = npzread("output/$(name)/label_$(target_label)_reps.npy")'
d, n = size(reps)
eps = parse(Int, match(r"[0-9]+$", name).match)
n_clean = n - eps

clean_reps  = reps[:, 1:n_clean]
poison_reps = reps[:, n_clean+1:end]

results_dkk17 = Float64[]
results_mt    = Float64[]

for seed in 1:n_trials
    Random.seed!(seed)
    boot_idx = sample(1:n_clean, n_clean; replace=true)
    reps_trial = hcat(clean_reps[:, boot_idx], poison_reps)

    kept_dkk17 = rcov_quantum_filter_dkk17(reps_trial, eps, best_k_dkk17)
    poison_removed_dkk17 = sum((.! kept_dkk17)[end-eps+1:end])
    push!(results_dkk17, poison_removed_dkk17)

    kept_mt = rcov_quantum_filter_mt(reps_trial, eps, best_k_mt)
    poison_removed_mt = sum((.! kept_mt)[end-eps+1:end])
    push!(results_mt, poison_removed_mt)

    println("seed=$seed -> DKK17=$poison_removed_dkk17, MT=$poison_removed_mt")
end

println("DKK17: mean=$(mean(results_dkk17)) std=$(std(results_dkk17))")
println("MT:    mean=$(mean(results_mt)) std=$(std(results_mt))")