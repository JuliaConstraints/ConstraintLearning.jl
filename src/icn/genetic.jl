struct ICNGeneticOptimizer <: ICNOptimizer
    global_iter::Int
    local_iter::Int
    memoize::Bool
    pop_size::Int
    sampler::Union{Nothing, Function}
end

"""Configure the genetic learning backend from CompositionalNetworks."""
function ICNGeneticOptimizer(;
        global_iter = Threads.nthreads(),
        local_iter = 64,
        memoize = false,
        pop_size = 64,
        sampler = nothing
)
    return ICNGeneticOptimizer(global_iter, local_iter, memoize, pop_size, sampler)
end

function _icn_backend(optimizer::ICNGeneticOptimizer)
    return GeneticOptimizer(optimizer.global_iter, optimizer.local_iter, optimizer.memoize,
        optimizer.pop_size, optimizer.sampler)
end

"""Configure an ICN metric and optimizer. Defaults to Hamming distance and genetic search."""
ICNConfig(; metric = :hamming, optimizer = ICNGeneticOptimizer()) = ICNConfig(
    metric, optimizer)
