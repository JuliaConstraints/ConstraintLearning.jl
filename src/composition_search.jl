struct _CompositionSearchStopped <: Exception
    reason::Symbol
end

function _stopped_composition_preparation(error, candidates, witnesses)
    scope = (; candidates = length(candidates), witnesses = length(witnesses))
    return (; candidate = nothing, score = nothing,
        status = :unknown, termination = error.reason,
        scope, evaluations = 0, completed_evaluations = 0, counterexamples = Int[])
end

"""
    learn_icn_composition(candidates, witnesses, concept; objective, parameters=(;), kwargs...)

Search a finite grammar of callable ICN compositions. Each witness is an input
vector. A composition must return a finite nonnegative real penalty. It accepts
the witness exactly when its penalty is zero. `concept` labels witnesses
independently, and `objective` ranks compositions that agree with the oracle on
every witness. The guide orders remaining candidates by cumulative disagreement
on the seed examples and counterexamples, breaking ties in grammar order.

With `fit_guide` and `guide_indices`, use a learned classifier to break ties in
disagreement before applying grammar order. The fitting callback receives the
labelled examples and returns a Boolean classifier or `nothing` to abstain. Its
predictions at the supplied witness indices guide proposals. Fitting and probe
scoring use the search deadline and add work outside the candidate evaluation
count. Feasibility and optimality still depend on the independent oracle.

Forward `parameters` to each composition. For standard compiled ICNs, allocate
a private workspace on first use and reuse it across evaluations. Other
compositions are called through their existing callable interface. Search
budgets and the scope of an optimum follow `learn_composition`.
Time and cancellation also apply while preparing candidates and witnesses.
"""
function learn_icn_composition(
        candidates::AbstractVector, witnesses::AbstractVector, concept;
        objective, parameters::NamedTuple = (;), time_limit::Real = Inf, cancelled = nothing,
        kwargs...)
    check_stop = _composition_stop_check(time_limit, cancelled)
    result = _learn_icn_composition(candidates, witnesses, concept, objective, parameters,
        identity, check_stop; kwargs...)
    return merge(result,
        (; candidate = isnothing(result.candidate) ? nothing : result.candidate.original))
end

"""
    learn_icn_composition(parameters::NamedTuple, witnesses, concept; kwargs...)

Search the atomic ICN grammar exposed for the signature of `parameters`.
The grammar receives no constraint identifier or oracle. For the event grammar,
matrix row selection is part of the searched structure. The structural search
reports whether the supplied budget exhausted the grammar.
With `operation_slots`, supply allowable operations per slot and search their
typed input connections. The candidate cap bounds complete structural choices.
"""
function learn_icn_composition(parameters::NamedTuple, witnesses::AbstractVector, concept;
        operation_slots::Union{Nothing, Tuple} = nothing,
        max_structural_candidates::Integer, objective = nothing, kwargs...)
    if !isdefined(CompositionalNetworks, :learnable_atomic_composition)
        throw(ArgumentError("the installed CompositionalNetworks lacks the atomic composition grammar"))
    end
    if !isnothing(operation_slots)
        candidates = CompositionalNetworks.primitive_wiring_candidates(
            parameters, operation_slots;
            max_candidates = max_structural_candidates)
        rank = isnothing(objective) ?
               candidate -> length(CompositionalNetworks.composition_ir(candidate).nodes) :
               objective
        return learn_icn_composition(
            candidates, witnesses, concept; parameters, objective = rank, kwargs...)
    end
    template = CompositionalNetworks.learnable_atomic_composition(parameters)
    return learn_icn_composition(template, witnesses, concept;
        parameters, max_structural_candidates, objective = something(objective, count), kwargs...)
end

"""
    learn_icn_composition(template::AbstractICN, witnesses, concept;
        max_structural_candidates, max_selected_per_nonmutex=typemax(Int),
        objective=count, parameters=(;), kwargs...)

Search the structurally valid compact weights of a network. The required
structural budget counts weight vectors visited, including incompatible ones.
`objective` ranks verified compact weight vectors and defaults to their selected
bit count. Return both the verified callable and its replayable `weights`.
When the structural budget truncates enumeration, a verified composition is
feasible and optimality is withheld. The scope reports the number of structural
vectors visited and whether the configured grammar was enumerated in full.
Time and cancellation are shared between enumeration and search.
"""
function learn_icn_composition(template::AbstractICN, witnesses::AbstractVector, concept;
        max_structural_candidates::Integer, max_selected_per_nonmutex::Integer = typemax(Int),
        objective = count, parameters::NamedTuple = (;), time_limit::Real = Inf,
        cancelled = nothing, kwargs...)
    Base.require_one_based_indexing(witnesses)
    isempty(witnesses) && throw(ArgumentError("witness set must be nonempty"))
    max_structural_candidates > 0 ||
        throw(ArgumentError("structural candidate budget must be positive"))
    check_stop = _composition_stop_check(time_limit, cancelled)
    candidates = BitVector[]
    visited = 0
    stopped = nothing
    grammar_exhausted = try
        visit_structural_weights(template; max_selected_per_nonmutex) do weights
            check_stop()
            visited >= max_structural_candidates && return false
            visited += 1
            check_weights_validity(template, weights) && push!(candidates, copy(weights))
            true
        end
    catch error
        error isa _CompositionSearchStopped || rethrow()
        stopped = error.reason
        false
    end
    scope = (; candidates = length(candidates), witnesses = length(witnesses),
        structural_candidates = visited, grammar_exhausted)
    if stopped !== nothing || isempty(candidates)
        termination = something(stopped, grammar_exhausted ? :exhausted : :structural_limit)
        status = grammar_exhausted ? :infeasible : :unknown
        return (;
            candidate = nothing, weights = nothing, score = nothing, status, termination,
            scope, evaluations = 0, completed_evaluations = 0, counterexamples = Int[])
    end

    decode(weights) = compose(template, weights)
    result = _learn_icn_composition(candidates, witnesses, concept, objective, parameters,
        decode, check_stop; kwargs...)
    candidate = result.candidate
    status, termination = result.status, result.termination
    if !grammar_exhausted && termination === :exhausted
        status = isnothing(candidate) ? :unknown : :feasible
        termination = :structural_limit
    end
    return merge(result,
        (; candidate = isnothing(candidate) ? nothing : candidate.compiled[],
            weights = isnothing(candidate) ? nothing : candidate.original, status, termination, scope))
end

function _icn_search_workspace(candidate::Composition, input_length)
    if isdefined(CompositionalNetworks, :composition_workspace_requirements)
        requirements = CompositionalNetworks.composition_workspace_requirements(
            candidate, input_length)
        if requirements.kind !== :unknown
            return composition_workspace(candidate, input_length)
        end
    end
    return composition_workspace(candidate.network, input_length)
end

function _learn_icn_composition(candidates, witnesses, concept, objective, parameters,
        decode, check_stop; kwargs...)
    Base.require_one_based_indexing(candidates, witnesses)
    isempty(candidates) && throw(ArgumentError("composition grammar must be nonempty"))
    isempty(witnesses) && throw(ArgumentError("witness set must be nonempty"))
    haskey(parameters, :X) &&
        throw(ArgumentError("ICN search owns the evaluation workspace"))
    input_length, prepared = try
        width = 0
        for witness in witnesses
            check_stop()
            witness isa AbstractVector ||
                throw(ArgumentError("ICN witnesses must be vectors"))
            width = max(width, length(witness))
        end
        entries = map(candidates) do original
            check_stop()
            return (; original, compiled = Ref{Any}(nothing), workspace = Ref{Any}(nothing))
        end
        width, entries
    catch error
        error isa _CompositionSearchStopped || rethrow()
        return _stopped_composition_preparation(error, candidates, witnesses)
    end
    function accepts(entry, witness)
        check_stop()
        (; original, compiled, workspace) = entry
        isnothing(compiled[]) && (compiled[] = decode(original))
        check_stop()
        candidate = compiled[]
        penalty = if candidate isa Composition && candidate.network isa ICN
            if isnothing(workspace[])
                workspace[] = Some(_icn_search_workspace(candidate, input_length))
            end
            scratch = something(workspace[])
            if scratch isa CompositionalNetworks.EventProfileWorkspace
                # The profile kernels require the exact active length. The
                # largest witness already reserved capacity for this vector.
                resize!(scratch.events, 2length(witness))
            end
            Base.invokelatest(candidate, witness; X = scratch, parameters...)
        else
            Base.invokelatest(candidate, witness; parameters...)
        end
        penalty isa Real && isfinite(penalty) && penalty >= 0 ||
            throw(ArgumentError("ICN penalty must be finite, nonnegative and real"))
        return iszero(penalty)
    end
    return _learn_ranked_composition(accepts, entry -> objective(entry.original), concept,
        prepared, witnesses, check_stop, Returns(0); kwargs...)
end

"""
    learn_qubo_composition(candidates, witnesses, concept; max_auxiliary_bits, kwargs...)

Compare exact one-hot QUBOs using `learn_composition`. Each candidate provides a
`matrix` and an `offset` with finite integer or rational coefficients, and one
list of source bit indices per variable in `variables`. Bit positions absent
from these lists are auxiliary. Witnesses
give one-based domain positions in variable order, and `concept` labels those
witnesses independently.

Fix the source bits for a witness and exhaustively evaluate all auxiliary states
in integer arithmetic. A common positive denominator scales rational encodings
for this check. The objective receives the original encoding, which is also
returned. A negative energy on a tested witness is an error. A
zero minimum means acceptance. Candidates exceeding the caller's
`max_auxiliary_bits` bound are rejected before the search. Rank consistent
candidates by auxiliary bit count by default. Supply `objective(encoding)` to
rank verified encodings by a different finite real score. The proposal guide
still uses auxiliary bit count to break ties. The other keyword arguments and the scope of
the optimality claim follow `learn_composition`.
Cancellation and the search deadline are also checked between auxiliary states.
The optional `fit_guide` and `guide_indices` work as in `learn_icn_composition`.
Time and cancellation also apply while preparing encodings and witnesses.
Prediction agreement breaks ties before auxiliary bit count.
"""
function learn_qubo_composition(
        candidates::AbstractVector, witnesses::AbstractVector, concept;
        max_auxiliary_bits::Integer, time_limit::Real = Inf, cancelled = nothing, kwargs...)
    check_stop = _composition_stop_check(time_limit, cancelled)
    try
        return _learn_qubo_composition(
            candidates, witnesses, concept, check_stop; max_auxiliary_bits, kwargs...)
    catch error
        error isa _CompositionSearchStopped || rethrow()
        return _stopped_composition_preparation(error, candidates, witnesses)
    end
end

"""
    learn_qubo_composition(domains::Tuple, operands::Tuple, witnesses, concept; kwargs...)

Generate candidate coefficient programs from ordered source domains and typed
operand slots, then verify them using the regular exact QUBO search. Witnesses
contain domain positions, as in the candidate-vector method.
"""
function learn_qubo_composition(domains::Tuple, operands::Tuple,
        witnesses::AbstractVector, concept; family::Symbol = :all,
        max_candidates::Integer = 256,
        max_auxiliary_bits::Integer = 0, time_limit::Real = Inf, cancelled = nothing,
        kwargs...)
    if !isdefined(QUBOConstraints, :atomic_qubo_candidates)
        throw(ArgumentError("the installed QUBOConstraints lacks the atomic coefficient grammar"))
    end
    check_stop = _composition_stop_check(time_limit, cancelled)
    candidates = QUBOConstraints.atomic_qubo_candidates(
        domains, operands; family, max_candidates)
    try
        return _learn_qubo_composition(candidates, witnesses, concept, check_stop;
            max_auxiliary_bits, kwargs...)
    catch error
        error isa _CompositionSearchStopped || rethrow()
        return _stopped_composition_preparation(error, candidates, witnesses)
    end
end

function _integer_qubo_energy(matrix, offset, check_stop)
    matrix isa AbstractMatrix{<:Integer} && offset isa Integer && return matrix, offset
    scale = big(denominator(offset))
    iszero(scale) && throw(ArgumentError("QUBO coefficients and offset must be finite"))
    for coefficient in matrix
        check_stop()
        divisor = denominator(coefficient)
        iszero(divisor) &&
            throw(ArgumentError("QUBO coefficients and offset must be finite"))
        scale = lcm(scale, big(divisor))
    end
    scaled(coefficient) = big(numerator(coefficient)) * div(scale, denominator(coefficient))
    integer_matrix = map(matrix) do coefficient
        check_stop()
        return scaled(coefficient)
    end
    return integer_matrix, scaled(offset)
end

function _learn_qubo_composition(candidates, witnesses, concept, check_stop;
        max_auxiliary_bits::Integer, objective = nothing, kwargs...)
    max_auxiliary_bits >= 0 || throw(ArgumentError("negative auxiliary bit budget"))
    isempty(candidates) && throw(ArgumentError("QUBO grammar must be nonempty"))
    isempty(witnesses) && throw(ArgumentError("witness set must be nonempty"))
    Base.require_one_based_indexing(candidates, witnesses)
    check_stop()
    sizes = map(length, first(candidates).variables)
    !isempty(sizes) && all(>(0), sizes) ||
        throw(ArgumentError("source domains must be nonempty"))

    prepared = map(candidates) do encoding
        check_stop()
        (; matrix, offset, variables) = encoding
        matrix isa AbstractMatrix{<:Union{Integer, Rational}} &&
            offset isa Union{Integer, Rational} ||
            throw(ArgumentError("QUBO coefficients and offset must be integers or rationals"))
        Base.require_one_based_indexing(matrix)
        size(matrix, 1) == size(matrix, 2) ||
            throw(DimensionMismatch("QUBO matrix must be square"))
        collect(map(length, variables)) == collect(sizes) ||
            throw(DimensionMismatch("QUBO candidates must use the same source domain sizes"))
        source_bits = Int[]
        for group in variables
            check_stop()
            Base.require_one_based_indexing(group)
            for bit in group
                bit isa Integer && 1 <= bit <= size(matrix, 1) ||
                    throw(ArgumentError("source bit lies outside the QUBO matrix"))
                push!(source_bits, Int(bit))
            end
        end
        allunique(source_bits) || throw(ArgumentError("source bits must be distinct"))
        auxiliary = setdiff(axes(matrix, 1), source_bits)
        length(auxiliary) <= max_auxiliary_bits ||
            throw(ArgumentError("QUBO candidate exceeds auxiliary bit budget"))
        energy_matrix, integer_offset = _integer_qubo_energy(matrix, offset, check_stop)
        # Bound the absolute sum of any subset of coefficients, including the
        # offset. Both a complete energy and a single-bit change fit this bound.
        energy_offset = big(integer_offset)
        if eltype(energy_matrix) <:
           Union{Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64}
            magnitude_bound = abs(energy_offset) +
                              big(typemax(UInt64)) * big(size(matrix, 1))^2
            if magnitude_bound <= typemax(Int128)
                energy_offset = Int128(integer_offset)
            end
        end
        counter = length(auxiliary) < 8sizeof(UInt) ? UInt(1) : big(1)
        return (; encoding, auxiliary, energy_matrix, energy_offset, counter)
    end
    for witness in witnesses
        check_stop()
        length(witness) == length(sizes) ||
            throw(DimensionMismatch("witness does not match the number of source variables"))
        all(((value, width),) -> value isa Integer && 1 <= value <= width,
            zip(witness, sizes)) ||
            throw(ArgumentError("witness contains an invalid domain position"))
    end

    auxiliary_bits(candidate) = length(candidate.auxiliary)
    selected = Vector{Int}(undef, length(sizes))
    active = falses(maximum(auxiliary_bits, prepared))
    function score(candidate)
        isnothing(objective) ? auxiliary_bits(candidate) : objective(candidate.encoding)
    end
    function accepts(candidate, witness)
        (; encoding, auxiliary, energy_matrix, energy_offset, counter) = candidate
        return _qubo_accepts(energy_matrix, energy_offset, encoding.variables, auxiliary,
            witness, counter, check_stop, selected, active)
    end
    result = _learn_ranked_composition(accepts, score, concept, prepared, witnesses,
        check_stop, auxiliary_bits; kwargs...)
    return merge(result,
        (; candidate = isnothing(result.candidate) ? nothing : result.candidate.encoding))
end

function _qubo_accepts(matrix, offset::T, variables, auxiliary, witness, counter,
        check_stop, selected, active) where {T <: Integer}
    for (index, (group, value)) in enumerate(zip(variables, witness))
        selected[index] = Int(group[Int(value)])
    end
    check_stop()
    energy = offset
    for column in selected, row in selected
        energy += T(matrix[row, column])
    end
    energy >= 0 || throw(ArgumentError("negative QUBO energy on a tested witness"))
    found_zero = iszero(energy)

    # Consecutive Gray-code states differ only at the indicated auxiliary bit.
    fill!(active, false)
    for state in counter:((counter << length(auxiliary)) - counter)
        check_stop()
        position = trailing_zeros(state) + 1
        bit = auxiliary[position]
        change = T(matrix[bit, bit])
        for other in selected
            change += T(matrix[bit, other])
            change += T(matrix[other, bit])
        end
        for index in eachindex(auxiliary)
            index != position && active[index] || continue
            other = auxiliary[index]
            change += T(matrix[bit, other])
            change += T(matrix[other, bit])
        end
        energy = active[position] ? energy - change : energy + change
        active[position] = !active[position]
        energy >= 0 || throw(ArgumentError("negative QUBO energy on a tested witness"))
        found_zero |= iszero(energy)
    end
    return found_zero
end

function _learn_ranked_composition(accepts, objective, concept, prepared, witnesses,
        check_stop, tie_break; fit_guide = nothing, guide_indices = (), kwargs...)
    isnothing(fit_guide) == isempty(guide_indices) ||
        throw(ArgumentError("provide both fit_guide and nonempty guide_indices, or omit both"))
    probes = unique!(collect(Int, guide_indices))
    checkbounds(witnesses, probes)
    scores = zeros(Int, length(prepared))
    predicted_scores = isnothing(fit_guide) ? Int[] : fill(-1, length(prepared))
    scored_examples = 0
    function fit(examples, remaining)
        # Training examples are append-only and excluded candidates never return.
        for i in remaining
            check_stop()
            for j in (scored_examples + 1):length(examples)
                example = examples[j]
                scores[i] += accepts(prepared[i], example.input) != example.feasible
            end
        end
        scored_examples = length(examples)
        isnothing(fit_guide) && return nothing
        classifier = fit_guide(examples)
        check_stop()
        isnothing(classifier) && return nothing
        fill!(predicted_scores, -1)
        return map(probes) do index
            check_stop()
            return classifier(witnesses[index])::Bool
        end
    end
    function propose(predictions, grammar, remaining)
        if isnothing(predictions)
            return argmin(remaining) do i
                check_stop()
                (scores[i], tie_break(grammar[i]))
            end
        end
        minimum_disagreement = minimum(remaining) do i
            check_stop()
            scores[i]
        end
        function rank(i)
            check_stop()
            if scores[i] == minimum_disagreement && predicted_scores[i] == -1
                predicted_scores[i] = count(zip(probes, predictions)) do (index, expected)
                    check_stop()
                    return accepts(grammar[i], witnesses[index]) != expected
                end
            end
            return (scores[i], predicted_scores[i], tie_break(grammar[i]))
        end
        return argmin(rank, remaining)
    end
    return _learn_composition(
        fit, propose, accepts, objective, concept, prepared, witnesses,
        check_stop; kwargs...)
end

function _composition_stop_check(time_limit, cancelled)
    started = time_ns()
    time_limit >= 0 || throw(ArgumentError("time limit must be nonnegative"))
    seconds = Float64(time_limit)
    function check_stop()
        if cancelled !== nothing && (cancelled()::Bool)
            throw(_CompositionSearchStopped(:cancelled))
        end
        if isfinite(seconds) && (time_ns() - started) / 1e9 >= seconds
            throw(_CompositionSearchStopped(:time_limit))
        end
        return nothing
    end
    return check_stop
end

"""
    learn_composition(fit, propose, accepts, objective, concept, candidates, witnesses;
                      seed_indices=Int[], max_evaluations=length(candidates),
                      stop_at_first=false, time_limit=Inf, cancelled=nothing)

Search a finite grammar of compositions. `fit` receives labelled witness examples
as `(input, feasible)` named tuples. `propose(guide, candidates, remaining)`
selects the index of a candidate that has yet to be tested. The independent Boolean
`concept` labels witnesses, and `accepts(candidate, input)` reports the composition's
Boolean decision. A new counterexample is added to the examples used to refit
the guide. The objective ranks candidates that agree with the entire witness set.

The evaluation budget counts attempted candidate evaluations. The result also
reports `completed_evaluations`. The time limit is in seconds. It and the
optional zero-argument Boolean `cancelled` callback are checked between
callbacks and witness rows, including during incumbent verification. A running
callback can finish after the limit. On interruption, return the last fully
verified incumbent, if any. A candidate interrupted before verification or
scoring cannot become the incumbent. Source labels are computed as needed.
The seed entries, candidate IDs, and returned counterexample IDs refer to
positions in their respective input collections.
An optimum is reported only over the supplied candidates and witnesses and only
after all candidates have been evaluated. Callbacks must be deterministic and
treat candidates and witnesses as read-only.
"""
function learn_composition(
        fit, propose, accepts, objective, concept, candidates::AbstractVector,
        witnesses::AbstractVector;
        time_limit::Real = Inf,
        cancelled = nothing,
        kwargs...
)
    fit_all(examples, _) = fit(examples)
    return _learn_composition(
        fit_all, propose, accepts, objective, concept, candidates, witnesses,
        _composition_stop_check(time_limit, cancelled); kwargs...)
end

function _learn_composition(
        fit, propose, accepts, objective, concept, candidates, witnesses, check_stop;
        seed_indices = Int[],
        max_evaluations::Integer = length(candidates),
        stop_at_first::Bool = false
)
    remaining = collect(eachindex(candidates))
    isempty(remaining) && throw(ArgumentError("composition grammar must be nonempty"))
    isempty(witnesses) && throw(ArgumentError("witness set must be nonempty"))
    max_evaluations >= 0 || throw(ArgumentError("negative evaluation budget"))
    training = unique!(collect(Int, seed_indices))
    checkbounds(witnesses, training)
    seen = Set(training)
    counterexamples = Int[]
    labels = Dict{Int, Bool}()

    function label(index)
        return get!(labels, index) do
            check_stop()
            feasible = concept(witnesses[index])::Bool
            check_stop()
            feasible
        end
    end

    function disagreement(index; seek_new = false)
        candidate = candidates[index]
        known_mismatch = nothing
        for i in eachindex(witnesses)
            check_stop()
            feasible = label(i)
            decision = accepts(candidate, witnesses[i])::Bool
            check_stop()
            decision == feasible && continue
            (!seek_new || !(i in seen)) && return i
            known_mismatch = i
        end
        return known_mismatch
    end
    function assess(index)
        mismatch = disagreement(index; seek_new = true)
        isnothing(mismatch) || return (; mismatch, score = nothing)
        score = objective(candidates[index])
        check_stop()
        score isa Real && isfinite(score) ||
            throw(ArgumentError("composition objective must be finite and real"))
        return (; mismatch, score)
    end
    contract = MetaStrategist.OracleContract(
        "constraint-learning/composition"; domain = :discrete,
        constraints = true)
    bounds = (first(remaining), last(remaining))
    problem = MetaStrategist.OracleProblem(assess, i -> isnothing(disagreement(i)),
        bounds, contract; valid_domain = i -> checkbounds(Bool, candidates, i))
    session = MetaStrategist.OracleSession(problem; evaluations = max_evaluations)
    best_index = best_score = nothing
    guide = nothing
    needs_fit = true
    completed = 0
    termination = :evaluation_limit
    try
        while !isempty(remaining) && session.evaluations < session.limit
            check_stop()
            if needs_fit
                examples = [(input = deepcopy(witnesses[i]), feasible = label(i))
                            for i in training]
                check_stop()
                guide = fit(examples, remaining)
                check_stop()
                needs_fit = false
            end
            index = propose(guide, candidates, copy(remaining))
            check_stop()
            position = findfirst(==(index), remaining)
            isnothing(position) &&
                throw(ArgumentError("proposal index has already been tested or is outside the grammar"))
            index = remaining[position]
            result = MetaStrategist.evaluate!(session, index)
            if isnothing(result.mismatch)
                if isnothing(best_score) || result.score < best_score
                    check_stop()
                    MetaStrategist.oracle_result(session, index).valid ||
                        error("selected composition changed during verification")
                    best_index, best_score = index, result.score
                end
            elseif !(result.mismatch in seen)
                push!(counterexamples, result.mismatch)
                push!(training, result.mismatch)
                push!(seen, result.mismatch)
                needs_fit = true
            end
            deleteat!(remaining, position)
            completed += 1
            if stop_at_first && !isnothing(best_index) && !isempty(remaining)
                termination = :first_verified
                break
            end
        end
    catch error
        error isa _CompositionSearchStopped || rethrow()
        termination = error.reason
    end
    verified = !isnothing(best_index)
    isempty(remaining) && (termination = :exhausted)
    status = if termination === :exhausted
        verified ? :optimal : :infeasible
    else
        verified ? :feasible : :unknown
    end
    scope = (; candidates = length(candidates), witnesses = length(witnesses))
    return (; candidate = verified ? candidates[best_index] : nothing, score = best_score,
        status, termination, scope, evaluations = session.evaluations,
        completed_evaluations = completed, counterexamples)
end
