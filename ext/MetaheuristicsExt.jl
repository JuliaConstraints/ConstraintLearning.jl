module MetaheuristicsExt

import CompositionalNetworks as CN
import ConstraintLearning as CL
import Metaheuristics as MH

function _algorithm(config::CL.ICNMetaheuristicsOptimizer, options)
    parameters = config.parameters
    name = config.algorithm
    name === :ga && return MH.GA(; parameters..., options)
    name === :eca && return MH.ECA(; parameters..., options)
    name === :de && return MH.DE(; parameters..., options)
    name === :pso && return MH.PSO(; parameters..., options)
    name === :abc && return MH.ABC(; parameters..., options)
    name === :sa && return MH.SA(; parameters..., options)
    name === :woa && return MH.WOA(; parameters..., options)
    name === :cgsa && return MH.CGSA(; parameters..., options)
    name === :mccga && return MH.MCCGA(; parameters..., options)
    name === :brkga && return MH.BRKGA(; parameters..., options)
    name === :shade && return MH.SHADE(; parameters..., options)
    name === :cso && return MH.CSO(; parameters..., options)
    name === :epsilon_de && return MH.εDE(; parameters..., options)
    name === :rdex && return MH.RDEx(; parameters..., options)
    throw(ArgumentError("unsupported Metaheuristics.jl algorithm: $name"))
end

function _decode!(weights, values, config)
    if config.encoding === :binary
        copyto!(weights, values)
    else
        weights .= values .>= config.threshold
    end
    return weights
end

function _repair_weights!(weights::BitVector, raw, icn::CN.AbstractICN)
    start = 1
    global_code = sum(index * !iszero(value) for (index, value) in enumerate(raw))
    for (layer_index, layer) in enumerate(icn.layers)
        stop = start + icn.weightlen[layer_index] - 1
        segment = start:stop
        if layer.mutex
            chosen = if eltype(raw) <: Bool
                active = count(@view weights[segment])
                if active == 0
                    mod1(global_code + layer_index, length(segment))
                else
                    rank = mod1(global_code + layer_index, active)
                    index = start
                    while rank > 0
                        rank -= weights[index]
                        index += 1
                    end
                    index - start
                end
            else
                argmax(@view raw[segment])
            end
            fill!(@view(weights[segment]), false)
            weights[start + chosen - 1] = true
        elseif !any(@view weights[segment])
            chosen = eltype(raw) <: Bool ?
                     mod1(global_code + layer_index, length(segment)) :
                     argmax(@view raw[segment])
            weights[start + chosen - 1] = true
        end
        start = stop + 1
    end
    return weights
end

function _search_space(config::CL.ICNMetaheuristicsOptimizer, dimension::Int)
    config.encoding === :binary && return MH.BitArraySpace(dimension)
    return MH.BoxConstrainedSpace(; lb = zeros(dimension), ub = ones(dimension))
end

function _population_orientation(population::AbstractMatrix, dimension::Int)
    size(population, 2) == dimension && return :rows
    size(population, 1) == dimension && return :columns
    throw(DimensionMismatch(
        "Metaheuristics population has size $(size(population)); " *
        "one axis must match the $dimension ICN weights",
    ))
end

function CN.optimize!(
        icn::CN.AbstractICN,
        configurations::CN.Configurations,
        metric_function::Union{Function, Vector{Function}},
        config::CL.ICNMetaheuristicsOptimizer;
        candidate_observer = nothing,
        parameters...
)
    empty!(config.telemetry)
    solution_vector = [configuration.x for configuration in CN.solutions(configurations)]
    config.threads <= Threads.nthreads() || throw(ArgumentError(
        "the ICN optimizer requests $(config.threads) threads, " *
        "but Julia started with $(Threads.nthreads())",
    ))
    networks = [deepcopy(icn) for _ in 1:(config.threads)]
    state_lock = ReentrantLock()
    evaluations = Ref(0)
    best_objective = Ref(Inf)
    best_weights = BitVector(icn.weights)
    buffers = [falses(length(icn.weights)) for _ in networks]

    function evaluate_one(values, worker)
        network = networks[worker]
        admitted = lock(state_lock) do
            evaluations[] >= config.evaluations && return false
            evaluations[] += 1
            return true
        end
        admitted || return Inf
        weights = _decode!(buffers[worker], values, config)
        _repair_weights!(weights, values, icn)
        structural_valid = CN.apply!(network, weights)
        training_error = CN.training_metric_error(
            network,
            configurations,
            solution_vector,
            metric_function;
            weights_validity = structural_valid,
            parameters...
        )
        objective = Float64(training_error + CN.weights_bias(weights) +
                            CN.regularization(network))
        candidate = isnothing(candidate_observer) ? nothing :
                    (;
            weights = copy(weights),
            structural_valid,
            training_error = Float64(training_error),
            objective
        )
        lock(state_lock) do
            if structural_valid && objective < best_objective[]
                best_objective[] = objective
                copyto!(best_weights, weights)
            end
            isnothing(candidate_observer) || candidate_observer(candidate)
        end
        return objective
    end

    scalar_fitness = if config.parallel_evaluation
        function (population)
            population isa AbstractVector &&
                return evaluate_one(population, 1)
            orientation = _population_orientation(population, length(icn.weights))
            population_size = orientation === :rows ? size(population, 1) :
                              size(population, 2)
            scores = Vector{Float64}(undef, population_size)
            jobs = Channel{Int}(population_size) do channel
                foreach(index -> put!(channel, index), eachindex(scores))
            end
            worker_count = min(config.threads, population_size)
            @sync for worker in 1:worker_count
                Threads.@spawn begin
                    for index in jobs
                        values = orientation === :rows ?
                                 view(population, index, :) :
                                 view(population, :, index)
                        scores[index] = evaluate_one(values, worker)
                    end
                end
            end
            return scores
        end
    else
        values -> evaluate_one(values, 1)
    end
    fitness = config.algorithm === :epsilon_de ?
              values -> (scalar_fitness(values), [0.0], [0.0]) : scalar_fitness
    options = MH.Options(
        f_calls_limit = config.evaluations,
        iterations = config.evaluations,
        time_limit = config.time_limit,
        seed = config.seed,
        parallel_evaluation = config.parallel_evaluation,
        verbose = false
    )
    algorithm = _algorithm(config, options)
    result = MH.optimize(fitness, _search_space(config, length(icn.weights)), algorithm)
    structural_valid = CN.apply!(icn, best_weights)
    valid = CN.training_metric_valid(
        icn,
        configurations,
        solution_vector,
        metric_function;
        weights_validity = structural_valid,
        parameters...
    )
    config.telemetry[:algorithm] = config.algorithm
    config.telemetry[:encoding] = config.encoding
    config.telemetry[:requested_evaluations] = config.evaluations
    config.telemetry[:icn_evaluations] = evaluations[]
    config.telemetry[:backend_evaluations] = MH.nfes(result)
    config.telemetry[:exact_fixed_work] = evaluations[] == config.evaluations
    config.telemetry[:best_objective] = best_objective[]
    config.telemetry[:parallel_evaluation] = config.parallel_evaluation
    config.telemetry[:threads] = config.threads
    config.telemetry[:time_limit] = config.time_limit
    config.telemetry[:time_limit_reached] = result.termination_status_code == MH.TIME_LIMIT
    config.telemetry[:termination_status] = MH.termination_status_message(result)
    config.telemetry[:elapsed_seconds] = result.overall_time
    return icn => valid
end

end
