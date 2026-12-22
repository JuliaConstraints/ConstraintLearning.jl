"""Configure the local-search learning backend from CompositionalNetworks."""
struct ICNLocalSearchOptimizer <: ICNOptimizer
    options::LocalSearchSolvers.Options

    function ICNLocalSearchOptimizer(options = LocalSearchSolvers.Options(log_to_file = false))
        new(options)
    end
end

_icn_backend(optimizer::ICNLocalSearchOptimizer) = LocalSearchOptimizer(optimizer.options)
