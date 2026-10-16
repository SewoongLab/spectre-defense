using Statistics: median

function timed_median_call(f, args...; n_reps=5, kwargs...)
    times = Float64[]
    result = nothing
    for _ in 1:n_reps
        t = @elapsed (result = f(args...; kwargs...))
        push!(times, t)
    end
    return result, median(times)
end