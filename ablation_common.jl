include("util.jl")
include("my_estimator.jl")
include("dkk17.jl")

function rcov_quantum_filter_mt(reps, eps, k, α=4, τ=0.1; limit1=2, limit2=1.5, iters=5, ridge=1e-6)
    d, n = size(reps)
    reps_pca, U = pca(reps, k)
    selected = robust_mahalanobis_iterate(reps_pca, eps/n, τ, nothing; iters=iters, limit=round(Int, limit1*eps), ridge=ridge)
    reps_pca_selected = reps_pca[:, selected]
    Σ = cov(reps_pca_selected', corrected=false)
    reps_estimated_white = Σ^(-1/2)*reps_pca
    Σ′ = cov(reps_estimated_white')
    M = exp(α*(Σ′- I)/(opnorm(Σ′) - 1))
    M /= tr(M)
    estimated_poison_ind = k_lowest_ind(-[x'M*x for x in eachcol(reps_estimated_white)], round(Int, limit2*eps))
    return .! estimated_poison_ind
end

function rcov_quantum_filter_dkk17(reps, eps, k, α=4, τ=0.1; limit1=2, limit2=1.5)
    d, n = size(reps)
    reps_pca, U = pca(reps, k)
    selected = cov_estimation_iterate(reps_pca, eps/n, τ, nothing, limit=round(Int, limit1*eps))
    reps_pca_selected = reps_pca[:, selected]
    Σ = cov(reps_pca_selected', corrected=false)
    reps_estimated_white = Σ^(-1/2)*reps_pca
    Σ′ = cov(reps_estimated_white')
    M = exp(α*(Σ′- I)/(opnorm(Σ′) - 1))
    M /= tr(M)
    estimated_poison_ind = k_lowest_ind(-[x'M*x for x in eachcol(reps_estimated_white)], round(Int, limit2*eps))
    return .! estimated_poison_ind
end