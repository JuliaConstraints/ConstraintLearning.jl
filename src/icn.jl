_icn_backend(optimizer::ICNOptimizer) = optimizer

function _icn_metric(metric::Symbol)
    metric === :hamming && return hamming
    metric === :manhattan && return manhattan
    metric === :minkowski && return minkowski
    metric === :zero_set_loss && return zero_set_loss
    throw(ArgumentError("Unknown ICN metric $metric"))
end

@testitem "ICN learning delegates to the current solver backends" tags=[:icn] default_imports=false begin
    using ConstraintDomains, ConstraintLearning, Test
    import CompositionalNetworks as CN
    import LocalSearchSolvers as LS

    domains = fill(domain(1:2), 2)
    passing = [[1, 2], [2, 1]]
    failing = [[1, 1], [2, 2]]
    options = LS.Options(;
        iteration = (true, 128), time_limit = (true, 10.0), log_to_file = false,
        print_level = :silent, use_progress_meter = false)
    settings = (
        ICNGeneticOptimizer(; global_iter = 2, local_iter = 3, pop_size = 6),
        ICNLocalSearchOptimizer(options),
        CN.StructuralEnumerationOptimizer(; max_candidates = 512)
    )
    for (index, optimizer) in enumerate(settings)
        candidates = Threads.Atomic{Int}(0)
        observer = _ -> Threads.atomic_add!(candidates, 1)
        network = CN.ICN(; parameters = [:dom_size, :numvars])
        learned = if index == 1
            icn(domains, allunique; configurations = (passing, failing),
                optimizer, icn = network,
                candidate_observer = observer)
        else
            icn(vcat(passing, failing), allunique; optimizer, icn = network,
                candidate_observer = observer)
        end
        @test learned isa CN.Composition
        @test candidates[] > 0
        @test all(x -> isfinite(Base.invokelatest(learned, x; dom_size = 2, numvars = 2)),
            vcat(passing, failing))
    end
    @test_throws DimensionMismatch icn(passing, [[1]])
end

_icn_metric(metric::Union{Function, Vector{Function}}) = metric

"""
    icn(solutions, violations; metric=:hamming, optimizer=ICNGeneticOptimizer(), ...)

Learn a callable penalty from labelled assignments. The returned composition can
prepare its own evaluation workspace using CompositionalNetworks.
Supply a network with `network` or the original `icn` keyword. Training copies
the supplied network. Without one, parameterized problems use the corresponding
learnable composition. Load Metaheuristics to use `ICNMetaheuristicsOptimizer`.
"""
function icn(
        X,
        X̅;
        discrete = true,
        dom_size = δ(Iterators.flatten(X), Iterators.flatten(X̅); discrete),
        metric = :hamming,
        optimizer = ICNGeneticOptimizer(),
        X_test = nothing,
        network = nothing,
        icn = nothing,
        candidate_observer = nothing,
        parameters...
)
    solutions_ = collect(X)
    violations = collect(X̅)
    isempty(solutions_) &&
        throw(ArgumentError("ICN learning requires at least one solution"))
    numvars = length(first(solutions_))
    all(x -> length(x) == numvars, Iterators.flatten((solutions_, violations))) ||
        throw(DimensionMismatch("All ICN assignments must have the same dimension"))
    configurations = Set{AbstractSolution}()
    foreach(x -> push!(configurations, Solution(collect(x))), solutions_)
    foreach(x -> push!(configurations, NonSolution(collect(x))), violations)
    isnothing(icn) || isnothing(network) ||
        throw(ArgumentError("supply only one of icn and network"))
    supplied = isnothing(network) ? icn : network
    working = if isnothing(supplied)
        isempty(parameters) ? ICN(; parameters = [:dom_size, :numvars]) :
        learnable_composition((; dom_size, parameters...))
    else
        supplied isa AbstractICN || throw(ArgumentError("network must be an AbstractICN"))
        deepcopy(supplied)
    end
    working.constants[:dom_size] = dom_size
    working.constants[:numvars] = numvars
    options = merge((; working.constants...), (; parameters...), (; dom_size, numvars))
    if !isnothing(candidate_observer)
        options = merge(options, (; candidate_observer))
    end
    trained, _ = optimize!(
        working, configurations, _icn_metric(metric), _icn_backend(optimizer); options...)
    check_weights_validity(trained, trained.weights) ||
        throw(ArgumentError("ICN optimizer returned structurally invalid weights"))
    return composition(trained)
end

function icn(
        domains::Vector{D},
        penalty::F;
        configurations = nothing,
        discrete = true,
        dom_size = nothing,
        metric = :hamming,
        optimizer = ICNGeneticOptimizer(),
        X_test = nothing,
        network = nothing,
        icn = nothing,
        candidate_observer = nothing,
        parameters...
) where {D <: AbstractDomain, F <: Function}
    if isnothing(configurations)
        configurations = explore(domains, penalty; parameters...)
    end
    X, X̅ = configurations
    if isnothing(dom_size)
        dom_size = δ(Iterators.flatten(X), Iterators.flatten(X̅); discrete)
    end
    return ConstraintLearning.icn(X, X̅; discrete, dom_size, metric, optimizer, X_test,
        network, icn, candidate_observer, parameters...)
end

function icn(
        X,
        penalty::F;
        discrete = true,
        dom_size = δ(Iterators.flatten(X); discrete),
        metric = :hamming,
        optimizer = ICNGeneticOptimizer(),
        X_test = nothing,
        param = nothing,
        parameters...
) where {F <: Function}
    solutions, violations = make_training_sets(X, penalty, param, dom_size)
    return icn(
        solutions, violations; discrete, dom_size, metric, optimizer, X_test, parameters...)
end
