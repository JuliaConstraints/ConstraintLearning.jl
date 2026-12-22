"""Configuration for learning binary ICN weights with Metaheuristics.jl."""
struct ICNMetaheuristicsOptimizer{P <: NamedTuple} <: ICNOptimizer
    algorithm::Symbol
    encoding::Symbol
    evaluations::Int
    seed::Int
    parallel_evaluation::Bool
    threads::Int
    time_limit::Float64
    threshold::Float64
    parameters::P
    telemetry::Dict{Symbol, Any}

    function ICNMetaheuristicsOptimizer(
            algorithm::Symbol = :ga;
            encoding::Symbol = algorithm === :ga ? :binary : :threshold,
            evaluations::Integer = 30_000,
            seed::Integer = 1,
            parallel_evaluation::Bool = false,
            threads::Union{Nothing, Integer} = nothing,
            time_limit::Real = Inf,
            threshold::Real = 0.5,
            parameters::NamedTuple = (;)
    )
        algorithm in (
            :ga,
            :eca,
            :de,
            :pso,
            :abc,
            :sa,
            :woa,
            :cgsa,
            :mccga,
            :brkga,
            :shade,
            :cso,
            :epsilon_de,
            :rdex
        ) || throw(ArgumentError("unsupported Metaheuristics.jl algorithm: $algorithm"))
        encoding in (:binary, :threshold) ||
            throw(ArgumentError("ICN encoding must be :binary or :threshold"))
        evaluations > 0 || throw(ArgumentError("evaluation budget must be positive"))
        0.0 <= threshold <= 1.0 || throw(ArgumentError("threshold must be in [0, 1]"))
        resolved_threads = isnothing(threads) ?
                           (parallel_evaluation ? Threads.nthreads() : 1) : Int(threads)
        resolved_threads > 0 ||
            throw(ArgumentError("ICN optimizer threads must be positive"))
        time_limit > 0 ||
            throw(ArgumentError("ICN optimizer time limit must be positive"))
        resolved_parallel = resolved_threads > 1
        algorithm === :epsilon_de && resolved_parallel &&
            throw(ArgumentError(
                "parallel epsilon-DE needs a batched constrained-objective adapter",
            ))
        return new{typeof(parameters)}(
            algorithm,
            encoding,
            Int(evaluations),
            Int(seed),
            resolved_parallel,
            resolved_threads,
            Float64(time_limit),
            Float64(threshold),
            parameters,
            Dict{Symbol, Any}()
        )
    end
end

@testitem "ICN Metaheuristics backend respects its evaluation budget" tags=[
    :icn, :metaheuristics] default_imports=false begin
    import CompositionalNetworks as CN
    import ConstraintLearning as CL
    import Metaheuristics
    import ConstraintDomains: domain
    using Test

    network = CN.ICN(
        parameters = [:dom_size, :numvars],
        layers = [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
        connection = UInt32[1, 2, 3, 4]
    )
    configurations = Set{CN.AbstractSolution}([
        CN.Solution([1, 1]),
        CN.Solution([2, 2]),
        CN.NonSolution([1, 2]),
        CN.NonSolution([2, 1])
    ])
    optimizer = CL.ICNMetaheuristicsOptimizer(
        :ga;
        evaluations = 24,
        seed = 4,
        parameters = (; N = 4, p_mutation = 0.1, p_crossover = 0.5)
    )
    learned = CN.explore_learn(
        [domain(1:2), domain(1:2)],
        values -> values[1] == values[2],
        optimizer;
        icn = network,
        configurations,
        metric_function = CN.hamming
    )
    @test learned isa Pair
    @test optimizer.telemetry[:icn_evaluations] <= 24
    @test optimizer.telemetry[:backend_evaluations] >=
          optimizer.telemetry[:icn_evaluations]
    @test !optimizer.telemetry[:time_limit_reached]
    @test haskey(optimizer.telemetry, :termination_status)
    @test optimizer.telemetry[:elapsed_seconds] >= 0

    original = copy(network.weights)
    observations = NamedTuple[]
    fit = CL.icn([[1, 1], [2, 2]], [[1, 2], [2, 1]]; optimizer, icn = network,
        candidate_observer = candidate -> push!(observations, candidate))
    @test network.weights == original
    @test 1 < length(observations) == optimizer.telemetry[:icn_evaluations] <= 24
    @test observations[1].weights !== observations[2].weights
    @test all(c -> CN.check_weights_validity(network, c.weights) == c.structural_valid,
        observations)
    @test any(
        c -> c.structural_valid && c.objective == optimizer.telemetry[:best_objective],
        observations)
    @test isfinite(Base.invokelatest(fit, [1, 1]; dom_size = 2, numvars = 2))
end

@testitem "ICN Metaheuristics configuration is declarative" default_imports=false begin
    using ConstraintLearning
    using Test

    optimizer = ICNMetaheuristicsOptimizer(:ga; evaluations = 17, seed = 3)
    @test optimizer.encoding === :binary
    @test optimizer.evaluations == 17
    @test optimizer.seed == 3
    threaded = ICNMetaheuristicsOptimizer(:ga; threads = 4)
    @test threaded.parallel_evaluation
    @test threaded.threads == 4
    limited = ICNMetaheuristicsOptimizer(:ga; time_limit = 2.5)
    @test limited.time_limit == 2.5
    @test_throws ArgumentError ICNMetaheuristicsOptimizer(:unknown)
    @test_throws ArgumentError ICNMetaheuristicsOptimizer(:ga; evaluations = 0)
    @test_throws ArgumentError ICNMetaheuristicsOptimizer(:ga; threads = 0)
    @test_throws ArgumentError ICNMetaheuristicsOptimizer(:ga; time_limit = 0)
end

@testitem "ICN Metaheuristics accepts row-major and column-major populations" tags=[
    :icn, :metaheuristics] default_imports=false begin
    import CompositionalNetworks as CN
    import ConstraintLearning as CL
    import ConstraintDomains: domain
    import Metaheuristics
    using Test

    extension = Base.get_extension(CL, :MetaheuristicsExt)
    @test extension._population_orientation(zeros(4, 18), 18) === :rows
    @test extension._population_orientation(zeros(18, 4), 18) === :columns
    @test extension._population_orientation(zeros(18, 1), 18) === :columns
    @test_throws DimensionMismatch extension._population_orientation(zeros(3, 4), 18)

    if Threads.nthreads() >= 2
        configurations = Set{CN.AbstractSolution}([
            CN.Solution([1, 1]),
            CN.Solution([2, 2]),
            CN.NonSolution([1, 2]),
            CN.NonSolution([2, 1])
        ])
        for (algorithm, parameters) in (
            (:sa, (; N = 100, tol_fun = 1.0e-3)),
            (:mccga, (; N = 24, mutation = 0.02, use_local_search = false))
        )
            network = CN.ICN(
                parameters = [:dom_size, :numvars],
                layers = [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
                connection = UInt32[1, 2, 3, 4]
            )
            optimizer = CL.ICNMetaheuristicsOptimizer(
                algorithm;
                evaluations = 24,
                seed = 7,
                threads = 2,
                parameters
            )
            learned = CN.explore_learn(
                [domain(1:2), domain(1:2)],
                values -> values[1] == values[2],
                optimizer;
                icn = network,
                configurations,
                metric_function = CN.hamming
            )
            @test learned isa Pair
            @test optimizer.telemetry[:icn_evaluations] == 24
            @test optimizer.telemetry[:exact_fixed_work]
        end
    end
end
