@testitem "Composition search refits on an oracle counterexample and respects its budget" begin
    using Test
    import CompositionalNetworks as CN
    import ConstraintDomains: domain
    import QUBOConstraints: QUBO_linear_sum, binarize

    witnesses = [[0, 0], [1, 0], [0, 1], [1, 1]]
    domains = fill(domain(0:1), 2)
    bits(x) = binarize(collect(x), domains; binarization = :one_hot)
    exact = QUBO_linear_sum(2, 1)
    candidates = [zero(exact), 2exact, exact]
    score(q, x) = bits(x)' * q * bits(x)
    accepts(q, x) = score(q, x) < 0
    concept(x) = sum(x) == 1
    objective(q) = sum(abs, q)
    fits = Vector{Bool}[]
    function fit(examples)
        push!(fits, [example.feasible for example in examples])
        return Dict(Tuple(example.input) => example.feasible for example in examples)
    end
    function propose(guide, grammar, remaining)
        return argmin(
            i -> count(accepts(grammar[i], input) != feasible
            for (input, feasible) in guide),
            remaining)
    end
    search(; kwargs...) = learn_composition(fit, propose, accepts, objective, concept,
        candidates, witnesses; seed_indices = [1], kwargs...)

    result = search()
    @test result.status === :optimal
    @test result.termination === :exhausted
    @test result.candidate === exact
    @test result.score == objective(exact)
    @test result.evaluations == 3
    @test result.completed_evaluations == 3
    @test result.scope == (; candidates = 3, witnesses = 4)
    @test result.counterexamples == [2]
    @test fits == [[false], [false, true]]

    first_verified = search(; stop_at_first = true)
    @test first_verified.status === :feasible
    @test first_verified.termination === :first_verified
    @test first_verified.candidate === candidates[2]
    @test first_verified.score > result.score
    @test first_verified.evaluations == 2

    limited = search(; max_evaluations = 1)
    @test limited.status === :unknown
    @test limited.termination === :evaluation_limit
    @test limited.candidate === nothing
    @test limited.evaluations == 1
    @test learn_composition(fit, propose, accepts, objective, concept, candidates[1:1],
        witnesses).status === :infeasible
    @test search(; max_evaluations = 0).evaluations == 0
    @test_throws ArgumentError learn_composition(fit, (args...) -> 0,
        accepts, objective, concept, candidates, witnesses)

    function learn_guide(examples)
        solutions = [example.input for example in examples if example.feasible]
        violations = [example.input for example in examples if !example.feasible]
        return icn(solutions, violations; metric = :zero_set_loss,
            optimizer = CN.StructuralEnumerationOptimizer(; max_candidates = 512))
    end
    function propose_with_icn(guide, grammar, remaining)
        predictions = [iszero(Base.invokelatest(guide, x; dom_size = 2, numvars = 2))
                       for x in witnesses]
        return argmin(
            i -> count(accepts(grammar[i], x) != valid
            for (x, valid) in zip(witnesses, predictions)),
            remaining)
    end
    guided = learn_composition(learn_guide, propose_with_icn, accepts, objective,
        concept, candidates, witnesses; seed_indices = [1, 2])
    @test guided.status === :optimal
    @test guided.candidate === exact
end

@testitem "Composition search preserves verified evidence when interrupted" begin
    using Test

    candidates = [3, 1]
    witnesses = [1, 2]
    propose(_, _, remaining) = first(remaining)
    unexpected(args...) = error("unexpected search callback")
    immediate = learn_composition(
        unexpected, unexpected, unexpected, unexpected, unexpected,
        candidates, witnesses; time_limit = 0)
    @test immediate.status === :unknown
    @test immediate.termination === :time_limit
    @test immediate.candidate === nothing
    @test immediate.evaluations == immediate.completed_evaluations == 0
    @test_throws ArgumentError learn_composition(
        unexpected, unexpected, unexpected, unexpected,
        unexpected, candidates, witnesses; time_limit = NaN)
    @test_throws ArgumentError learn_composition(
        unexpected, unexpected, unexpected, unexpected,
        unexpected, candidates, witnesses; time_limit = -Inf)

    stop = Ref(false)
    function accepts(candidate, _)
        candidate == 1 && (stop[] = true)
        return true
    end
    interrupted = learn_composition(identity, propose, accepts, identity, Returns(true),
        candidates, witnesses; cancelled = () -> stop[])
    @test interrupted.status === :feasible
    @test interrupted.termination === :cancelled
    @test interrupted.candidate == 3
    @test interrupted.score == 3
    @test interrupted.evaluations == 2
    @test interrupted.completed_evaluations == 1

    stop[] = false
    checks = Ref(0)
    function stop_during_verification(_, _)
        checks[] += 1
        checks[] > length(witnesses) && (stop[] = true)
        return true
    end
    unverified = learn_composition(identity, propose, stop_during_verification, identity,
        Returns(true), [3], witnesses; cancelled = () -> stop[])
    @test unverified.status === :unknown
    @test unverified.termination === :cancelled
    @test unverified.candidate === nothing
    @test unverified.evaluations == 1
    @test unverified.completed_evaluations == 0
    @test checks[] == 3

    stop[] = false
    function label_and_stop(_)
        stop[] = true
        return true
    end
    stopped_label = learn_composition(unexpected, unexpected, unexpected, unexpected,
        label_and_stop, candidates, witnesses; cancelled = () -> stop[], seed_indices = [1])
    @test stopped_label.termination === :cancelled
    @test stopped_label.evaluations == 0
    @test stopped_label.completed_evaluations == 0

    @test_throws ErrorException learn_composition(
        unexpected, propose, Returns(true), identity,
        Returns(true), candidates, witnesses)
end

@testitem "A trained QUBO guide refits after independent counterexamples" begin
    import ConstraintDomains: domain
    import QUBOConstraints: binarize, forbidden_tables_qubo
    using Test

    witnesses = [[1], [2], [3]]
    domains = [domain(1:3)]
    optimizer = QUBOGradientOptimizer(; η = 0.1, precision = 10)
    calls = Vector{Bool}[]
    function fit_guide(examples)
        push!(calls, [example.feasible for example in examples])
        allowed = [example.input for example in examples if example.feasible]
        forbidden = [example.input for example in examples if !example.feasible]
        (isempty(allowed) || isempty(forbidden)) && return nothing
        matrix = qubo(allowed, forbidden, domains; optimizer)
        energy(row) = ConstraintLearning.predict(binarize(row, domains), matrix)
        threshold = minimum(energy, forbidden)
        return row -> energy(row) < threshold
    end
    strict(row) = Int(only(row) != 1)
    relaxed(row) = Int(only(row) == 3)
    violates_seed(row) = Int(only(row) == 1)
    penalties = [strict, relaxed, violates_seed]
    encodings = map(penalties) do penalty
        conflicts = [Tuple(row) for row in witnesses if !iszero(penalty(row))]
        forbidden_tables_qubo((3,), ((; scope = (1,), conflicts),))
    end
    icn_search(oracle; kwargs...) = learn_icn_composition(penalties, witnesses, oracle;
        objective = Returns(1), seed_indices = [1, 3], kwargs...)
    qubo_search(oracle; kwargs...) = learn_qubo_composition(encodings, witnesses, oracle;
        max_auxiliary_bits = 0, seed_indices = [1, 3], kwargs...)
    permissive(row) = only(row) <= 2
    restrictive(row) = only(row) == 1
    for oracle in (permissive, restrictive)
        examples = [(; input, feasible = oracle(input)) for input in witnesses]
        classifier = fit_guide(examples)
        # Exhaustive finite source domain. A disagreement count is nonnegative,
        # so zero certifies its minimum independently of the training surrogate.
        @test count(row -> classifier(row) != oracle(row), witnesses) == 0

        allowed = filter(oracle, witnesses)
        forbidden = filter(!oracle, witnesses)
        _, penalty = ConstraintLearning.make_set_penalty(allowed, forbidden)
        encoded = [binarize(row, domains) for row in witnesses]
        targets = penalty.(witnesses)
        function squared_error(matrix)
            sum(ConstraintLearning.loss(bits, target, matrix)
            for (bits, target) in zip(encoded, targets))
        end
        # Each unary one-hot feature selects one independent coefficient.
        # With this step and quantization, a single update sets it to its target.
        calibrated = QUBOGradientOptimizer(; η = 0.5, precision = 1)
        @test squared_error(qubo(allowed, forbidden, domains; optimizer = calibrated)) == 0
        # The guide's classification score can be optimal even when its
        # returned coefficients do not attain the training loss minimum.
        @test squared_error(qubo(allowed, forbidden, domains; optimizer)) > 0
    end
    for (search, candidates) in ((icn_search, penalties), (qubo_search, encodings))
        @test search(permissive; max_evaluations = 1).status === :unknown
        empty!(calls)
        guided = search(permissive; max_evaluations = 1, fit_guide, guide_indices = [2])
        @test guided.status === :feasible && guided.candidate === candidates[2]
        @test calls == [[true, false]]

        empty!(calls)
        imperfect = search(restrictive; max_evaluations = 1, fit_guide, guide_indices = [2])
        @test imperfect.status === :unknown && imperfect.candidate === nothing
        @test imperfect.counterexamples == [2]
        empty!(calls)
        relearnt = search(restrictive; max_evaluations = 2, fit_guide, guide_indices = [2])
        @test relearnt.status === :feasible && relearnt.candidate === candidates[1]
        @test calls == [[true, false], [true, false, false]]
        @test search(restrictive; fit_guide, guide_indices = [2]).status === :optimal

        @test search(permissive; max_evaluations = 1, fit_guide = Returns(nothing),
            guide_indices = [2]).status === :unknown
        @test_throws ArgumentError search(permissive; fit_guide)
        @test_throws ArgumentError search(permissive; guide_indices = [2])
        @test_throws BoundsError search(permissive; fit_guide, guide_indices = [4])
    end
end

@testitem "A binary one-hot QUBO has an exact quadratic-loss reference" begin
    import ConstraintDomains: domain
    import QUBOConstraints: binarize
    using Test

    domains = fill(domain(1:2), 2)
    allowed = [[1, 2], [2, 1]]
    forbidden = [[1, 1], [2, 2]]
    rows = vcat(allowed, forbidden)
    encoded = [binarize(row, domains) for row in rows]
    _, penalty = ConstraintLearning.make_set_penalty(allowed, forbidden)
    targets = penalty.(rows)
    risk(matrix) = sum(ConstraintLearning.loss(bits, target, matrix)
    for (bits, target) in zip(encoded, targets))

    # Each forbidden pair activates its own interaction. Splitting its
    # coefficient between the two directions yields a symmetric reference.
    reference = zeros(Rational{Int}, 4, 4)
    reference[1, 3] = reference[3, 1] = 1 // 2
    reference[2, 4] = reference[4, 2] = 1 // 2
    @test risk(reference) == 0
    optimizer = QUBOOneHotLeastSquaresOptimizer()
    learned = qubo(allowed, forbidden, domains; optimizer)
    @test learned == reference
    @test risk(learned) == 0
    unary_domain = [domain(1:2)]
    @test qubo([[2]], last, unary_domain; optimizer) == [0 0; 0 1]
    sized_penalty(row; dom_size) = only(row) == 2 ? dom_size : 0
    @test qubo([[1], [2]], sized_penalty, unary_domain;
        optimizer, penalty_space = :source) == [0 0; 0 2]
    observations = [[1], [1], [2]]
    noisy_targets = [0, 2, 4]
    next_target = Iterators.Stateful(noisy_targets)
    noisy = qubo(observations, _ -> popfirst!(next_target), unary_domain; optimizer)
    predictions = [ConstraintLearning.predict(binarize(row, unary_domain), noisy)
                   for row in observations]
    @test predictions == [1, 1, 4]
    # The first two observations share a prediction p. Their combined
    # squared error is 2(p - 1)^2 + 2, giving a positive lower bound.
    @test sum(abs2, predictions .- noisy_targets) == 2
    precise = qubo([[1, 2]], _ -> 1 // 3, domains; optimizer)
    @test eltype(precise) === Rational{BigInt}
    @test ConstraintLearning.predict(binarize([1, 2], domains), precise) == 1 // 3
    large = floatmax(Float64)
    stable = qubo([[2], [2]], _ -> large, unary_domain; optimizer)
    @test ConstraintLearning.predict(binarize([2], unary_domain), stable) == large

    # Any additive unary score has zero mixed difference on the four rows.
    # The target has mixed difference 2, making an interaction necessary.
    @test targets[3] + targets[4] - targets[1] - targets[2] == 2
    @test risk(zeros(4, 4)) == 2

    guide = qubo(allowed, forbidden, domains;
        optimizer = QUBOGradientOptimizer(; η = 0.1, precision = 10))
    energies = [ConstraintLearning.predict(bits, guide) for bits in encoded]
    @test maximum(energies[1:2]) < minimum(energies[3:4])
    @test risk(guide) >= risk(reference)
end

@testitem "Rational one-hot certification preserves zero and sign across auxiliary states" begin
    import ConstraintDomains: domain
    import QUBOConstraints: binarize
    using Test

    domains = fill(domain(1:2), 2)
    allowed = [[1, 2], [2, 1]]
    forbidden = [[1, 1], [2, 2]]
    rows = vcat(allowed, forbidden)
    encoded = [binarize(row, domains) for row in rows]
    targets = [0, 0, 1, 1]
    function risk(matrix)
        total = 0
        for (bits, target) in zip(encoded, targets)
            energy = 0
            active = findall(!iszero, bits)
            for i in active, j in active
                energy += matrix[i, j]
            end
            total += abs2(energy - target)
        end
        return total
    end
    learned = qubo(
        allowed, forbidden, domains; optimizer = QUBOOneHotLeastSquaresOptimizer())
    learned_encoding = (; matrix = learned, offset = 0, variables = ([1, 2], [3, 4]))
    certified = learn_qubo_composition([learned_encoding], rows, allunique;
        max_auxiliary_bits = 0, objective = candidate -> risk(candidate.matrix) +
                                                         candidate.matrix[1, 3])
    @test certified.status === :optimal
    @test certified.candidate === learned_encoding
    @test certified.score == 1 // 2
    @test risk(certified.candidate.matrix) == 0

    unit = 1 // big(3)^100
    matrix = zeros(Rational{BigInt}, 3, 3)
    matrix[1, 1] = -unit
    matrix[3, 3] = 2 // 5
    encoding = (; matrix, offset = unit, variables = ([1, 2],))
    concept(row) = only(row) == 1
    result = learn_qubo_composition([encoding], [[1], [2]], concept; max_auxiliary_bits = 1)
    @test result.status === :optimal
    @test result.candidate === encoding
    @test result.score == 1

    # The first auxiliary state still has zero energy on [1]. The other
    # state has negative energy and must invalidate the candidate.
    matrix[3, 3] = -1 // 7
    @test_throws ArgumentError learn_qubo_composition([encoding], [[1], [2]], concept;
        max_auxiliary_bits = 1)
    matrix[3, 3] = 1 // 0
    @test_throws ArgumentError learn_qubo_composition([encoding], [[1], [2]], concept;
        max_auxiliary_bits = 1)
end

@testitem "A three-variable one-hot QUBO attains the exact parity loss" begin
    import ConstraintDomains: domain
    import QUBOConstraints: binarize
    using Test

    domains = fill(domain(0:1), 3)
    rows = [[x, y, z] for x in 0:1 for y in 0:1 for z in 0:1]
    allowed = filter(row -> iseven(sum(row)), rows)
    forbidden = filter(row -> isodd(sum(row)), rows)
    targets = [Int(isodd(sum(row))) for row in rows]
    optimizer = QUBOOneHotLeastSquaresOptimizer()
    matrix = qubo(allowed, forbidden, domains; optimizer)
    predictions = [ConstraintLearning.predict(binarize(row, domains), matrix)
                   for row in rows]

    # Each quadratic monomial omits at least one bit. Flipping that bit
    # cancels its contribution against the centered parity target, so the
    # squared loss of any QUBO prediction p is 2 + sum(abs2, p .- 1//2).
    @test eltype(matrix) === Rational{BigInt}
    @test matrix == transpose(matrix)
    @test all(==(1 // 2), predictions)
    @test sum(abs2, predictions .- targets) == 2
end

@testitem "ICN search verifies compiled and composed penalties using prepared workspaces" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function sum_composition()
        network = CN.ICN(; parameters = [:op, :val])
        weights = falses(length(parent(network.weights)))
        offset = 0
        for (layer, operation) in zip(
            network.layers, (:id, :sum, :sum, :condition_residual))
            weights[offset + findfirst(==(operation), collect(keys(layer.fn)))] = true
            offset += length(layer.fn)
        end
        @test CN.apply!(network, view(weights, only(parentindices(network.weights))))
        return CN.composition(network)
    end
    compiled = sum_composition()
    buffers = Any[]
    function evaluate_with_storage(x; X, parameters...)
        push!(buffers, X)
        return Base.invokelatest(compiled, x; X, parameters...)
    end
    exact = CN.Composition(
        evaluate_with_storage, compiled.ir, compiled.network, empty(compiled.cache))
    verbose = CN.AdditiveComposition(compiled, compiled)
    wrong(x; parameters...) = 0
    stopped = learn_icn_composition(
        [wrong], [[1]], _ -> error("oracle entered during preparation");
        objective = Returns(0), time_limit = 0)
    @test stopped.status === :unknown && stopped.termination === :time_limit
    @test stopped.evaluations == stopped.completed_evaluations == 0
    @test stopped.candidate === nothing && stopped.scope == (candidates = 1, witnesses = 1)
    inspected = Ref(false)
    guide(_) = function (_)
        inspected[] = true
        return true
    end
    stopped_guide = learn_icn_composition([wrong], [[1]], Returns(true);
        objective = Returns(0), fit_guide = guide, guide_indices = [1], cancelled = () -> inspected[])
    @test inspected[] && stopped_guide.status === :unknown &&
          stopped_guide.termination === :cancelled
    @test stopped_guide.evaluations == stopped_guide.completed_evaluations == 0
    candidates = [wrong, verbose, exact]
    source = only(XCSP3.parse_core_constraints(
        "<constraints><intension>eq(add(x,y),1)</intension></constraints>"))
    concept(x) = XCSP3.satisfies_intension(source, Dict("x" => x[1], "y" => x[2]))
    witnesses = [[1, 0], [0, 0], [0, 1], [1, 1]]
    parameters = (; op = (==), val = 1)
    declared = learn_icn_composition(
        [compiled], witnesses, concept; parameters, objective = Returns(1))
    @test declared.status === :optimal && declared.candidate === compiled
    objective(candidate) = candidate === exact ? 1 : 2
    result = learn_icn_composition(candidates, witnesses, concept;
        objective, parameters, seed_indices = [1])
    @test result.status === :optimal && result.candidate === exact && result.score == 1
    @test result.counterexamples == [2] && result.completed_evaluations == 3
    @test length(buffers) > length(witnesses) && first(buffers) !== nothing
    @test all(buffer -> buffer === first(buffers), buffers)
    first_verified = learn_icn_composition(candidates, witnesses, concept;
        objective, parameters, seed_indices = [1], stop_at_first = true)
    @test first_verified.status === :feasible && first_verified.candidate === verbose
    @test_throws ArgumentError learn_icn_composition(
        [Returns(-1)], witnesses, concept; objective)

    if isdefined(CN, :composition_workspace_requirements)
        event_buffers = Any[]
        function event_penalty(values; X)
            @test length(X.events) == 2length(values)
            push!(event_buffers, X.events)
            return abs(sum(values) - 1)
        end
        event_plan = CN.Composition(event_penalty, compiled.ir, compiled.network,
            empty(compiled.cache), (; kind = :events, columns = 0))
        variable_arity = [[1], [1, 0, 0], [0, 0], [0, 1, 0]]
        result = learn_icn_composition(
            [event_plan], variable_arity, values -> sum(values) == 1;
            objective = Returns(1))
        @test result.status === :optimal && result.candidate === event_plan
        @test length(event_buffers) >= length(variable_arity)
        @test all(buffer -> buffer === first(event_buffers), event_buffers)
    end
end

@testitem "ICN search enumerates structural weights and declares the grammar scope" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function subset(layer, names)
        expressions = map(names) do name
            expression = deepcopy(layer.fnexprs[findfirst(==(name), keys(layer.fn))])
            filter!(kw -> !(kw isa Expr && kw.head === :(...)), expression.kwargs)
            CN.codegen_ast(expression)
        end
        return CN.LayerCore(
            layer.name, layer.mutex, layer.argtype, NamedTuple{names}(expressions))
    end
    function template(aggregations)
        layers = [subset(CN.Transformation, (:id,)), subset(CN.Arithmetic, (:sum,)),
            subset(CN.Aggregation, aggregations), subset(
                CN.Comparison, (:condition_residual,))]
        return CN.ICN(; layers, parameters = [:op, :val])
    end
    network = template((:sum, :count_elements))
    saved = copy(network.weights)
    predicate = only(XCSP3.parse_core_constraints(
        "<constraints><intension>eq(add(x,y),1)</intension></constraints>"))
    oracle(x) = XCSP3.satisfies_intension(predicate, Dict("x" => x[1], "y" => x[2]))
    witnesses = [[0, 0], [1, 0], [0, 1], [1, 1]]
    parameters = (; op = (==), val = 1)

    chosen = learn_icn_composition(network, predicate, Dict("y" => 0:1, "x" => 0:1);
        max_witnesses = 4, max_structural_candidates = 2, parameters)
    @test chosen.status === :optimal && chosen.termination === :exhausted
    @test chosen.scope.grammar_exhausted && chosen.scope.structural_candidates == 2
    @test chosen.completed_evaluations == chosen.scope.candidates == 2
    @test chosen.variables == ["x", "y"] && chosen.scope.witnesses == 4
    @test network.weights == saved && chosen.weights == [true, true, true, false, true]
    replay = CN.compose(network, chosen.weights)
    @test all(
        x -> iszero(Base.invokelatest(replay, x; parameters...)) == oracle(x), witnesses)

    truncated = learn_icn_composition(
        network, witnesses, oracle; max_structural_candidates = 1, parameters)
    @test truncated.status === :feasible && truncated.termination === :structural_limit
    @test !truncated.scope.grammar_exhausted && truncated.scope.structural_candidates == 1
    rejected = learn_icn_composition(template((:count_elements, :sum)), witnesses, oracle;
        max_structural_candidates = 1, parameters)
    @test rejected.status === :unknown && rejected.candidate === nothing
    @test rejected.termination === :structural_limit && rejected.completed_evaluations == 1
    stopped = learn_icn_composition(network, witnesses, oracle;
        max_structural_candidates = 2, parameters, cancelled = Returns(true))
    @test stopped.status === :unknown && stopped.termination === :cancelled
    @test stopped.scope.structural_candidates == stopped.evaluations == 0
end

@testitem "Binary QUBO tables share bits and agree with XCSP3 supports and conflicts" begin
    using Test
    using LinearAlgebra: dot, issymmetric
    import QUBOConstraints: binary_tables_qubo
    import XCSP3

    wide = big(2)^80
    domains = (wide:(wide + 2), 0:2, 0:1)
    sizes = map(length, domains)
    names = ["x", "y", "z"]
    table(body) = only(XCSP3.parse_core_constraints("<constraints><extension>$body</extension></constraints>"))
    support = table("<list>x y</list><supports>($wide,*)(*,2)</supports>")
    conflict = table("<list>y z</list><conflicts>(1,*)(*,1)</conflicts>")
    repeated = table("<list>z z</list><conflicts>(1,1)</conflicts>")
    supports = [x == wide || y == 2 for x in domains[1], y in domains[2]]
    conflicts = [y != 1 && z != 1 for y in domains[2], z in domains[3]]
    diagonal = [!(a == 1 && b == 1) for a in domains[3], b in domains[3]]
    first_table = (; scope = (1, 2), allowed = supports)
    second_table = (; scope = (2, 3), allowed = conflicts)
    repeated_table = (; scope = (3, 3), allowed = diagonal)
    definition = (
        (first_table, second_table, repeated_table), (support, conflict, repeated))
    for (tables, references) in (definition, ((repeated_table,), (repeated,)), ((), ()))
        encoding = binary_tables_qubo(sizes, tables)
        @test size(encoding.matrix) == (sum(sizes), sum(sizes))
        @test issymmetric(encoding.matrix)
        for state in 0:(2^sum(sizes) - 1)
            bits = [(state >> i) & 1 for i in 0:(sum(sizes) - 1)]
            choices = map(range -> findall(isone, view(bits, range)), encoding.variables)
            feasible = false
            if all(row -> length(row) == 1, choices)
                assignment = Dict(names[i] => domains[i][only(choices[i])]
                for i in eachindex(names))
                feasible = all(
                    rule -> XCSP3.satisfies_extension(rule, assignment), references)
            end
            energy = dot(bits, encoding.matrix, bits) + encoding.offset
            @test energy >= 0
            @test iszero(energy) == feasible
        end
    end
    @test_throws ArgumentError binary_tables_qubo(
        sizes, ((; scope = (1, 4), allowed = supports),))
    @test_throws ArgumentError binary_tables_qubo(
        sizes, ((; scope = (1, 2), allowed = Int.(supports)),))
    @test_throws DimensionMismatch binary_tables_qubo(
        sizes, ((; scope = (1, 3), allowed = supports),))

    swapped = (; scope = (1, 2), allowed = permutedims(supports))
    candidates = map(tables -> binary_tables_qubo(sizes, tables),
        [(first_table,), (swapped, second_table), (first_table, second_table)])
    words = vec(collect(Iterators.product(domains...)))
    function accepts(encoding, word)
        bits = zeros(Int, sum(sizes))
        for i in eachindex(word)
            ordinal = findfirst(==(word[i]), domains[i])
            bits[encoding.variables[i][ordinal]] = 1
        end
        return iszero(dot(bits, encoding.matrix, bits) + encoding.offset)
    end
    oracle(word) = all(rule -> XCSP3.satisfies_extension(rule, Dict(zip(names, word))),
        (support, conflict))
    fit(examples) = [count(
                         example -> accepts(candidate, example.input) != example.feasible,
                         examples)
                     for candidate in candidates]
    propose(scores, _, remaining) = argmin(i -> scores[i], remaining)
    learned = learn_composition(
        fit, propose, accepts, candidate -> count(!iszero, candidate.matrix),
        oracle, candidates, words; seed_indices = [1])
    @test learned.status === :optimal
    @test learned.candidate === candidates[3]
    @test learned.completed_evaluations == length(candidates)
    @test !isempty(learned.counterexamples)
end

@testitem "Finite QUBO tables share sources and have unique zero-energy selectors" begin
    using Test
    using LinearAlgebra: dot, issymmetric
    import QUBOConstraints: finite_tables_qubo
    import XCSP3

    wide = big(2)^80
    domains = (wide:(wide + 1), 0:1, 0:1, 0:1)
    sizes = map(length, domains)
    names = ["x", "y", "z", "w"]
    table(body) = only(XCSP3.parse_core_constraints("<constraints><extension>$body</extension></constraints>"))
    left = table("<list>x y z</list><supports>($wide,0,*)($(wide + 1),1,1)</supports>")
    right = table("<list>z w z</list><conflicts>(*,1,1)</conflicts>")
    left_rows = [(1, 1, 1), (1, 1, 2), (2, 2, 2)]
    right_rows = [(1, 1, 1), (1, 2, 1), (2, 1, 2)]
    first_table = (; scope = (1, 2, 3), supports = [left_rows; left_rows[1:1]])
    second_table = (; scope = (3, 4, 3), supports = [right_rows; [(1, 2, 2)]])
    encoding = finite_tables_qubo(sizes, (first_table, second_table))
    @test encoding.supports == [left_rows, right_rows]
    @test length.(encoding.selectors) == [3, 3]
    @test issymmetric(encoding.matrix)
    bits_count = sum(sizes) + 6
    @test size(encoding.matrix) == (bits_count, bits_count)
    energy(bits) = dot(bits, encoding.matrix, bits) + encoding.offset
    zero_counts = zeros(Int, sizes)
    for state in 0:(2^bits_count - 1)
        bits = [(state >> i) & 1 for i in 0:(bits_count - 1)]
        cost = energy(bits)
        @test cost >= 0
        iszero(cost) || continue
        choices = map(range -> findall(isone, view(bits, range)), encoding.variables)
        @test all(row -> length(row) == 1, choices)
        zero_counts[map(only, choices)...] += 1
    end
    for (positions, word) in zip(CartesianIndices(sizes), Iterators.product(domains...))
        assignment = Dict(zip(names, word))
        allowed = XCSP3.satisfies_extension(left, assignment) &&
                  XCSP3.satisfies_extension(right, assignment)
        @test zero_counts[positions] == Int(allowed)
    end

    impossible = finite_tables_qubo((2,), ((; scope = (1, 1), supports = [(1, 2)]),))
    @test isempty(only(impossible.supports))
    @test isempty(only(impossible.selectors))
    for bits in ([0, 0], [1, 0], [0, 1], [1, 1])
        @test dot(bits, impossible.matrix, bits) + impossible.offset > 0
    end
    @test_throws ArgumentError finite_tables_qubo(sizes, ((; scope = (), supports = [()]),))
    @test_throws ArgumentError finite_tables_qubo(
        sizes, ((; scope = (1, 5), supports = [(1, 1)]),))
    @test_throws ArgumentError finite_tables_qubo(
        sizes, ((; scope = (1, 2), supports = [(1, 0)]),))
    @test_throws DimensionMismatch finite_tables_qubo(
        sizes, ((; scope = (1, 2), supports = [(1,)]),))
end

@testitem "Forbidden QUBO patterns share prefixes and preserve XCSP3 feasibility" begin
    using Test
    using LinearAlgebra: dot, issymmetric
    import QUBOConstraints: forbidden_tables_qubo
    import XCSP3

    wide = big(2)^80
    domains = (wide:(wide + 1), 0:1, 0:1, 0:1)
    sizes = map(length, domains)
    table(body) = only(XCSP3.parse_core_constraints("<constraints><extension>$body</extension></constraints>"))
    first_table = table("<list>x y z w</list><conflicts>" *
                        "($wide,0,0,0)($wide,0,0,1)($(wide+1),*,0,1)</conflicts>")
    second_table = table("<list>z y x</list><conflicts>(1,0,$wide)</conflicts>")
    repeated = table("<list>w w</list><conflicts>(0,1)</conflicts>")
    patterns = (
        (; scope = (1, 2, 3, 4),
            conflicts = [(1, 1, 1, 1), (1, 1, 1, 2), (2, nothing, 1, 2)]),
        (; scope = (3, 2, 1), conflicts = [(2, 1, 1)]),
        (; scope = (4, 4), conflicts = [(1, 2)])
    )
    encoding = forbidden_tables_qubo(sizes, patterns)
    @test Set(keys(encoding.prefix_bits)) == Set((
        ((1, 1), (2, 1)), ((1, 1), (2, 1), (3, 1)), ((1, 2), (3, 1))))
    @test issymmetric(encoding.matrix)
    reversed = forbidden_tables_qubo(sizes, reverse(patterns))
    @test reversed.prefix_bits == encoding.prefix_bits && reversed.matrix == encoding.matrix
    bits_count = sum(sizes) + 3
    @test size(encoding.matrix) == (bits_count, bits_count)
    zero_counts = zeros(Int, sizes)
    for state in 0:(2^bits_count - 1)
        bits = [(state >> i) & 1 for i in 0:(bits_count - 1)]
        cost = dot(bits, encoding.matrix, bits) + encoding.offset
        @test cost >= 0
        iszero(cost) || continue
        choices = map(range -> findall(isone, view(bits, range)), encoding.variables)
        @test all(row -> length(row) == 1, choices)
        zero_counts[map(only, choices)...] += 1
    end
    for (positions, word) in zip(CartesianIndices(sizes), Iterators.product(domains...))
        assignment = Dict(zip(["x", "y", "z", "w"], word))
        allowed = all(rule -> XCSP3.satisfies_extension(rule, assignment),
            (first_table, second_table, repeated))
        @test zero_counts[positions] == Int(allowed)
    end
    unary = forbidden_tables_qubo((2,), ((; scope = (1,), conflicts = [(1,)]),))
    @test isempty(unary.prefix_bits)
    @test unary.matrix[1, 1] + unary.offset == 1
    @test unary.matrix[2, 2] + unary.offset == 0
    impossible = forbidden_tables_qubo((2,), ((; scope = (1,), conflicts = [(nothing,)]),))
    @test isempty(impossible.prefix_bits)
    for bits in ([0, 0], [1, 0], [0, 1], [1, 1])
        @test dot(bits, impossible.matrix, bits) + impossible.offset > 0
    end
    @test_throws ArgumentError forbidden_tables_qubo(
        sizes, ((; scope = (1, 5), conflicts = [(1, 1)]),))
    @test_throws ArgumentError forbidden_tables_qubo(
        sizes, ((; scope = (1, 2), conflicts = [(1, 0)]),))
    @test_throws DimensionMismatch forbidden_tables_qubo(
        sizes, ((; scope = (1, 2), conflicts = [(1,)]),))
end

@testitem "Projected QUBO search chooses a smaller verified encoding" begin
    using Test
    import QUBOConstraints: finite_tables_qubo, forbidden_tables_qubo
    import XCSP3

    sizes = (2, 2, 2)
    witnesses = vec(collect(Iterators.product((1:2 for _ in sizes)...)))
    scope = (1, 2, 3)
    direct = forbidden_tables_qubo(sizes, ((; scope, conflicts = [(1, 1, 1)]),))
    complement = finite_tables_qubo(sizes,
        ((; scope, supports = filter(!=((1, 1, 1)), witnesses)),))
    too_weak = forbidden_tables_qubo(sizes, ())
    source = only(XCSP3.parse_core_constraints(
        "<constraints><extension><list>x y z</list><conflicts>(0,0,0)</conflicts></extension></constraints>"))
    oracle(witness) = XCSP3.satisfies_extension(
        source, Dict(zip(["x", "y", "z"], witness .- 1)))
    candidates = [complement, direct, too_weak]
    @test_throws ArgumentError learn_qubo_composition(
        candidates, witnesses, oracle; max_auxiliary_bits = 6)
    limited = learn_qubo_composition(candidates, witnesses, oracle;
        max_auxiliary_bits = 7, seed_indices = [8], max_evaluations = 1)
    @test limited.status === :unknown
    @test limited.termination === :evaluation_limit
    @test !isempty(limited.counterexamples)
    chosen = learn_qubo_composition(candidates, witnesses, oracle;
        max_auxiliary_bits = 7, seed_indices = [8])
    @test chosen.status === :optimal
    @test chosen.candidate === direct
    @test chosen.score == 1
    @test chosen.completed_evaluations == 3
    @test chosen.scope.witnesses == 8
    score(encoding) = encoding === complement ? 0 : 1
    reranked = learn_qubo_composition(candidates, witnesses, oracle;
        max_auxiliary_bits = 7, seed_indices = [8], objective = score)
    @test reranked.status === :optimal && reranked.candidate === complement &&
          reranked.score == 0
    @test reranked.completed_evaluations == length(candidates)
    @test_throws ArgumentError learn_qubo_composition([direct], witnesses, oracle;
        max_auxiliary_bits = 7, objective = Returns(Inf))
    @test learn_qubo_composition(
        [complement], witnesses, oracle; max_auxiliary_bits = 7).score == 7

    negative = (; matrix = [0 0; 0 -1], offset = 0, variables = [1:1])
    @test_throws ArgumentError learn_qubo_composition(
        [negative], [(1,)], Returns(true); max_auxiliary_bits = 1)
    aliased = (; matrix = zeros(Int, 2, 2), offset = 0, variables = [1:1, 1:1])
    @test_throws ArgumentError learn_qubo_composition(
        [aliased], [(1, 1)], Returns(true); max_auxiliary_bits = 1)
    @test_throws ArgumentError learn_qubo_composition(
        [direct], [(1, 0, 1)], oracle; max_auxiliary_bits = 1)
    wide = (; matrix = [typemax(Int) typemax(Int); 1 1], offset = 0, variables = [1:1, 2:2])
    @test learn_qubo_composition(
        [wide], [(1, 1)], Returns(false); max_auxiliary_bits = 0).status === :optimal
end

@testitem "QUBO projection agrees with direct energy and can stop within a witness" begin
    using Test
    using LinearAlgebra: dot

    matrix = [0 0 -7 2; 0 6 2 -4; 4 -3 2 -5; 1 4 3 0]
    function minimum_energy(matrix, witness)
        return minimum(Iterators.product(0:1, 0:1)) do (a, b)
            bits = BigInt[witness == 1, witness == 2, a, b]
            dot(bits, matrix, bits)
        end
    end
    witnesses = [(1,), (2,)]
    offset = -min(minimum_energy(matrix, 1), minimum_energy(matrix, 2))
    encoding = (; matrix, offset, variables = [1:2])
    oracle(witness) = iszero(offset + minimum_energy(matrix, only(witness)))
    @test oracle((1,)) != oracle((2,))
    result = learn_qubo_composition([encoding], witnesses, oracle; max_auxiliary_bits = 2)
    @test result.status === :optimal && result.score == 2
    no_oracle(_) = error("preparation must finish before calling the oracle")
    checks_during_preparation = Ref(0)
    for (options, reason) in (((; time_limit = 0), :time_limit),
        ((; cancelled = () -> (checks_during_preparation[] += 1) == 2), :cancelled))
        stopped = learn_qubo_composition(
            [encoding], witnesses, no_oracle; max_auxiliary_bits = 2, options...)
        @test stopped.status === :unknown && stopped.termination === reason
        @test stopped.evaluations == stopped.completed_evaluations == 0
        @test stopped.candidate === nothing &&
              stopped.scope == (candidates = 1, witnesses = 2)
    end

    scale = big(2)^140
    scaled = (; encoding..., matrix = scale .* matrix, offset = scale * offset)
    @test learn_qubo_composition(
        [scaled], witnesses, oracle; max_auxiliary_bits = 2).status === :optimal
    huge_offset = (; encoding..., offset = scale)
    @test learn_qubo_composition([huge_offset], witnesses, Returns(false);
        max_auxiliary_bits = 2).status === :optimal

    wide = zeros(Int, 4, 4)
    wide[3, 4] = wide[4, 3] = typemax(Int)
    @test learn_qubo_composition([(; encoding..., matrix = wide, offset = 0)], witnesses,
        Returns(true); max_auxiliary_bits = 2).status === :optimal
    unsigned = (; encoding..., matrix = fill(typemax(UInt64), 4, 4), offset = 0)
    @test learn_qubo_composition([unsigned], witnesses, Returns(false);
        max_auxiliary_bits = 2).status === :optimal
    negative = (;
        encoding..., matrix = [0 0; 0 typemin(Int64)], offset = 0, variables = [1:1])
    @test_throws ArgumentError learn_qubo_composition([negative], [(1,)], Returns(true);
        max_auxiliary_bits = 1)

    for auxiliary_bits in (10, 8sizeof(UInt))
        slow = (; matrix = zeros(Int, auxiliary_bits + 1, auxiliary_bits + 1),
            offset = 0, variables = [1:1])
        checks = Ref(0)
        stopped = learn_qubo_composition([slow], [(1,)], Returns(true);
            max_auxiliary_bits = auxiliary_bits, cancelled = () -> (checks[] += 1) == 100)
        @test stopped.status === :unknown && stopped.termination === :cancelled
        @test stopped.evaluations == 1 && stopped.completed_evaluations == 0
        @test isnothing(stopped.candidate)
    end
end

@testitem "ICN and QUBO budget sweeps agree with independent XCSP3 optima" begin
    using Test
    using LinearAlgebra: dot
    import CompositionalNetworks as CN
    import QUBOConstraints: finite_tables_qubo, forbidden_tables_qubo
    import XCSP3

    positions = vec(collect(Iterators.product(1:2, 1:2, 1:2)))
    witnesses = [collect(row .- 1) for row in positions]
    sizes, scope = (2, 2, 2), (1, 2, 3)
    ntuple_xml(rows) = join("(" * join(row, ',') * ")" for row in rows)
    function source_oracle(conflicts)
        source = only(XCSP3.parse_core_constraints("""
            <constraints><extension><list>x y z</list>
            <conflicts>$(ntuple_xml(conflicts))</conflicts></extension></constraints>
            """))
        return row -> XCSP3.satisfies_extension(source, Dict(zip(("x", "y", "z"), row)))
    end
    function forbid_prefix(pattern)
        penalty(row) = Int(Tuple(row) == pattern)
        return CN.RoutedComposition(penalty;
            input = CN.InputReference(collect(1:length(pattern))), parameters = (;))
    end
    ir_cost(candidate) = length(candidate.components)
    auxiliary_bits(candidate) = setdiff(
        axes(candidate.matrix, 1), reduce(vcat, candidate.variables))
    function direct_energy(candidate, row)
        auxiliary = auxiliary_bits(candidate)
        bits = zeros(Int, size(candidate.matrix, 1))
        for (domain, position) in zip(candidate.variables, row)
            bits[domain[position]] = 1
        end
        return minimum(0:((1 << length(auxiliary)) - 1)) do state
            for (shift, bit) in enumerate(auxiliary)
                bits[bit] = (state >> (shift - 1)) & 1
            end
            dot(bits, candidate.matrix, bits) + candidate.offset
        end
    end
    empty_qubo = forbidden_tables_qubo(sizes, ())
    rejects_all = forbidden_tables_qubo(
        sizes, ((; scope, conflicts = [(nothing, nothing, nothing)]),))
    cases = (
        (name = :one_conflict, rows = [(0, 0, 0)], prefixes = ((0, 0, 0),),
            qubo_conflicts = [(1, 1, 1)], qubo_first = 3, qubo_optimum = 1),
        (name = :two_conflicts, rows = [(0, 0, 0), (1, 1, 1)],
            prefixes = ((0, 0, 0), (1, 1, 1)),
            qubo_conflicts = [(1, 1, 1), (2, 2, 2)], qubo_first = 3, qubo_optimum = 2),
        (name = :shared_prefix, rows = [(0, 0, 0), (0, 0, 1)], prefixes = ((0, 0),),
            qubo_conflicts = [(1, 1, nothing)], qubo_first = 2, qubo_optimum = 0)
    )
    for case in cases
        @testset "$(case.name)" begin
            oracle = source_oracle(case.rows)
            raw = map(forbid_prefix, case.rows)
            simple = CN.AdditiveComposition(map(forbid_prefix, case.prefixes)...)
            redundant = CN.AdditiveComposition(raw..., first(raw))
            icns = [CN.AdditiveComposition(Returns(0)), redundant,
                simple, CN.AdditiveComposition(Returns(1))]
            icn_accepts(candidate, row) = iszero(candidate(row))
            icn_optimum = minimum(ir_cost(candidate)
            for candidate in icns
            if all(row -> icn_accepts(candidate, row) == oracle(row), witnesses))

            supports = finite_tables_qubo(sizes,
                ((; scope,
                    supports = filter(row -> (row .- 1) ∉ case.rows, positions)),))
            conflicts = forbidden_tables_qubo(
                sizes, ((; scope, conflicts = case.qubo_conflicts),))
            qubos = [empty_qubo, supports, conflicts, rejects_all]
            row_oracle(row) = oracle(row .- 1)
            qubo_cost(candidate) = length(auxiliary_bits(candidate))
            qubo_accepts(candidate, row) = iszero(direct_energy(candidate, row))
            qubo_optimum = minimum(qubo_cost(candidate)
            for candidate in qubos
            if all(row -> qubo_accepts(candidate, row) == row_oracle(row), positions))
            @test icn_optimum == length(case.prefixes)
            @test qubo_optimum == case.qubo_optimum

            for budget in 0:length(icns)
                icn = learn_icn_composition(icns, witnesses, oracle;
                    objective = ir_cost, max_evaluations = budget)
                qubo = learn_qubo_composition(qubos, positions, row_oracle;
                    max_auxiliary_bits = 7, max_evaluations = budget)
                @test icn.completed_evaluations == qubo.completed_evaluations == budget
                @test icn.status ===
                      (budget == 4 ? :optimal : budget >= 2 ? :feasible : :unknown)
                @test qubo.status === (budget == 4 ? :optimal :
                       budget >= case.qubo_first ? :feasible : :unknown)
                @test icn.score == (budget < 2 ? nothing :
                       budget == 2 ? ir_cost(redundant) : icn_optimum)
                @test qubo.score == (budget < case.qubo_first ? nothing : qubo_optimum)
                if icn.candidate !== nothing
                    @test all(
                        row -> icn_accepts(icn.candidate, row) == oracle(row), witnesses)
                end
                if qubo.candidate !== nothing
                    @test all(row -> qubo_accepts(qubo.candidate, row) == row_oracle(row),
                        positions)
                end
            end
        end
    end
end

@testitem "QUBO refits score only new examples for remaining candidates" begin
    using Test

    struct CountedDiagonal <: AbstractMatrix{Int}
        diagonal::Vector{Int}
        reads::Vector{Int}
    end
    Base.size(matrix::CountedDiagonal) = (length(matrix.diagonal), length(matrix.diagonal))
    function Base.getindex(matrix::CountedDiagonal, i::Int, j::Int)
        i == j || return 0
        matrix.reads[i] += 1
        return matrix.diagonal[i]
    end

    candidates = [(; matrix = CountedDiagonal(diagonal, zeros(Int, 4)), offset = 0,
                      variables = [1:4])
                  for diagonal in ([0, 1, 1, 0], [0, 0, 1, 0], zeros(Int, 4))]
    result = learn_qubo_composition(candidates, [(1,), (2,), (3,), (4,)], Returns(true);
        seed_indices = [1], max_auxiliary_bits = 0)
    @test result.status === :optimal && result.candidate === candidates[3]
    @test result.counterexamples == [2, 3]
    @test candidates[1].matrix.reads == [2, 1, 0, 0]
    @test candidates[2].matrix.reads == [2, 2, 1, 0]
    @test candidates[3].matrix.reads == [3, 3, 3, 2]
end

@testitem "XCSP3 extension tables drive bounded QUBO searches from exact domains" begin
    using Test
    import XCSP3

    table(body) = only(XCSP3.parse_core_constraints("<constraints><extension>$body</extension></constraints>"))
    @test Base.get_extension(ConstraintLearning, :ConstraintLearningXCSP3Ext) !== nothing
    wide = big(2)^80
    domains = Dict("x" => wide:(wide + 1), "y" => 0:1, "z" => 0:1)
    conflict = table("<list>x y z</list><conflicts>($wide,0,0)</conflicts>")
    chosen = learn_qubo_composition(
        conflict, domains; max_witnesses = 8, max_auxiliary_bits = 7)
    @test chosen.status === :optimal && chosen.score == 1
    @test chosen.formulation === :conflicts
    @test chosen.formulations == [:supports, :conflicts]
    @test chosen.completed_evaluations == 2 && chosen.scope.witnesses == 8
    @test chosen.variables == ["x", "y", "z"]
    @test chosen.domains == [collect(domains[name]) for name in chosen.variables]
    prefer_larger(encoding) = -size(encoding.matrix, 1)
    reranked = learn_qubo_composition(
        conflict, domains; max_witnesses = 8, max_auxiliary_bits = 7,
        objective = prefer_larger)
    @test reranked.status === :optimal && reranked.formulation === :supports
    @test reranked.score == -13 && reranked.completed_evaluations == 2
    filtered = learn_qubo_composition(
        conflict, domains; max_witnesses = 8, max_auxiliary_bits = 1,
        objective = prefer_larger)
    @test filtered.status === :optimal && filtered.formulation === :conflicts &&
          filtered.score == -7
    limited = learn_qubo_composition(
        conflict, domains; max_witnesses = 8, max_auxiliary_bits = 1)
    @test limited.status === :optimal && limited.formulations == [:conflicts]
    @test_throws ArgumentError learn_qubo_composition(
        conflict, domains; max_witnesses = 7, max_auxiliary_bits = 1)
    @test_throws ArgumentError learn_qubo_composition(
        conflict, domains; max_witnesses = 8, max_auxiliary_bits = 0)
    bad_domains = merge(domains, Dict("y" => [0, 0]))
    @test_throws ArgumentError learn_qubo_composition(conflict, bad_domains;
        max_witnesses = 8, max_auxiliary_bits = 1)

    repeats = table("<list>x y x</list><supports>($wide,0,$(wide+1))($(wide+1),1,*)</supports>")
    repeated = learn_qubo_composition(
        repeats, domains; max_witnesses = 4, max_auxiliary_bits = 0)
    @test repeated.status === :optimal && repeated.formulation === :binary &&
          repeated.score == 0
    @test repeated.variables == ["x", "y"] && repeated.scope.witnesses == 4
    compressed = table("<list>x y z</list><conflicts>({$wide,$(wide+1)},0,1)</conflicts>")
    result = learn_qubo_composition(
        compressed, domains; max_witnesses = 8, max_auxiliary_bits = 0)
    @test result.status === :optimal && result.formulation === :conflicts &&
          result.score == 0
    @test isempty(result.candidate.prefix_bits)

    interval = table("<list>x</list><supports>$wide..+infinity</supports>")
    result = learn_qubo_composition(interval, Dict("x" => (wide - 1):(wide + 1));
        max_witnesses = 3, max_auxiliary_bits = 0)
    @test result.status === :optimal && result.formulation === :conflicts &&
          result.score == 0
end

@testitem "XCSP3 relations certify ICN and QUBO on the same finite domains" begin
    using Test
    import XCSP3

    source(xml) = only(XCSP3.parse_core_constraints("<constraints>$xml</constraints>"))
    wide = big(2)^80
    expression = source("<intension>and(eq(x,$(wide+1)),eq(y,1))</intension>")
    table = source("""
        <extension><list>x y x</list>
        <supports>($wide,0,$(wide+1))($(wide+1),1,*)</supports></extension>
        """)
    domains = Dict("y" => 0:1, "x" => wide:(wide + 1))
    relaxed(x) = abs(x[2] - 1)
    exact(x) = abs(x[1] - (wide + 1)) + abs(x[2] - 1)
    for constraint in (table, expression)
        icn_result = learn_icn_composition([relaxed, exact], constraint, domains;
            max_witnesses = 4, objective = _ -> 1)
        qubo_result = learn_qubo_composition(constraint, domains;
            max_witnesses = 4, max_auxiliary_bits = 0)
        @test icn_result.status === qubo_result.status === :optimal
        @test icn_result.candidate === exact && icn_result.counterexamples == [3]
        @test icn_result.variables == qubo_result.variables == ["x", "y"]
        @test icn_result.domains == qubo_result.domains == [[wide, wide + 1], [0, 1]]
        @test icn_result.scope.witnesses == qubo_result.scope.witnesses == 4
        @test_throws ArgumentError learn_icn_composition([exact], constraint, domains;
            max_witnesses = 3, objective = _ -> 1)
    end
end

@testitem "XCSP3 instances drive ICN and QUBO searches from global constraints" begin
    using Test
    import XCSP3

    wide = big(2)^80
    source = XCSP3.parse_instance("""
        <instance format="XCSP3" type="COP">
          <variables>
            <var id="y">$wide..$(wide+1)</var>
            <var id="x">$wide..$(wide+1)</var>
            <var id="z">0 1</var>
          </variables>
          <constraints>
            <allDifferent>x y</allDifferent>
            <sum><list>x y z</list><condition>(eq,$(2wide+2))</condition></sum>
          </constraints>
          <objectives><minimize>x</minimize></objectives>
        </instance>
        """)
    prepared = XCSP3.prepare_finite_integer_verifier(source; max_assignments = 8)
    @test prepared.variables == ["y", "x", "z"]
    @test prepared.values == [[wide, wide + 1], [wide, wide + 1], [0, 1]]
    for row in Iterators.product(prepared.values...)
        assignment = Dict(zip(prepared.variables, row))
        @test prepared.feasible(assignment) ==
              XCSP3.verify_integer_assignment(source, assignment)
    end
    @test !prepared.feasible(Dict("y" => wide, "x" => wide + 1))
    @test !prepared.feasible(Dict("y" => wide + 2, "x" => wide, "z" => 0))

    sum_penalty(x) = abs(sum(x) - (2wide + 2))
    combined(x) = sum_penalty(x) + (x[1] == x[2])
    icn = learn_icn_composition([sum_penalty, combined], source;
        objective = _ -> 1, max_witnesses = 8)
    @test icn.status === :optimal && icn.candidate === combined
    @test length(icn.counterexamples) == 1
    expired = learn_icn_composition(
        [combined], source; objective = Returns(1), max_witnesses = 8, time_limit = 0)
    @test expired.status === :unknown && expired.termination === :time_limit &&
          expired.evaluations == 0
    preparation_checks = Ref(0)
    stopped = learn_icn_composition(
        [combined], source; objective = Returns(1), max_witnesses = 8,
        cancelled = () -> (preparation_checks[] += 1) == 2)
    @test stopped.status === :unknown && stopped.termination === :cancelled &&
          stopped.evaluations == 0
    @test isempty(stopped.variables) && stopped.scope.witnesses == 0
    qubo = learn_qubo_composition(source; max_witnesses = 8, max_auxiliary_bits = 2)
    @test qubo.status === :optimal && qubo.score <= 2
    domain_checks = Ref(0)
    early_qubo = learn_qubo_composition(source; max_witnesses = 8, max_auxiliary_bits = 2,
        cancelled = () -> (domain_checks[] += 1) == 6)
    @test early_qubo.status === :unknown && early_qubo.termination === :cancelled &&
          early_qubo.evaluations == 0
    @test isempty(early_qubo.formulations) && !early_qubo.scope.mixed_exhausted
    score(encoding) = size(encoding.matrix, 1) + abs(encoding.offset)
    reranked = learn_qubo_composition(
        source; max_witnesses = 8, max_auxiliary_bits = 2, objective = score)
    @test reranked.status === :optimal && reranked.score == score(reranked.candidate)
    @test reranked.completed_evaluations == length(reranked.formulations)
    @test icn.variables == qubo.variables == prepared.variables
    @test icn.scope.witnesses == qubo.scope.witnesses == 8
    @test_throws ArgumentError learn_qubo_composition(
        source; max_witnesses = 7, max_auxiliary_bits = 2)
    @test_throws ArgumentError learn_icn_composition([combined], source;
        objective = _ -> 1, max_witnesses = 8, max_variables = 2)

    oversized = XCSP3.parse_instance("""
        <instance format="XCSP3" type="CSP">
          <variables><var id="x">0..$wide</var></variables>
          <constraints/>
        </instance>
        """)
    @test_throws ArgumentError XCSP3.prepare_finite_integer_verifier(
        oversized; max_assignments = 8)
end

@testitem "XCSP3 local conflict tables compose using shared QUBO source bits" begin
    using Test
    import XCSP3

    wide = big(2)^80
    function model(extra = "")
        return XCSP3.parse_instance("""
            <instance format="XCSP3" type="CSP">
              <variables>
                <var id="x">$wide..$(wide+1)</var>
                <var id="y">$wide..$(wide+1)</var>
                <var id="z">0 1</var><var id="r">0 1</var>
              </variables>
              <constraints>
                <allDifferent>x y</allDifferent>
                <sum><list>y z</list><condition>(eq,$(wide+1))</condition></sum>
                <intension reifiedBy="r">eq(x,$(wide+1))</intension>
                $extra
              </constraints>
            </instance>
            """)
    end
    source = model()
    prepared = XCSP3.prepare_finite_integer_verifier(source; max_assignments = 16)
    @test [relation.scope for relation in prepared.local_relations()] ==
          [(1, 2), (2, 3), (1, 4)]
    result = learn_qubo_composition(source; max_witnesses = 16, max_auxiliary_bits = 0,
        max_local_assignments = 12)
    @test result.status === :optimal && result.formulation === :scoped_conflicts
    @test result.formulations == [:scoped_conflicts]
    @test result.score == 0 && result.scope.witnesses == 16
    @test size(result.candidate.matrix) == (8, 8)
    @test_throws ArgumentError learn_qubo_composition(source;
        max_witnesses = 16, max_auxiliary_bits = 0, max_local_assignments = 11)
    compared = learn_qubo_composition(source; max_witnesses = 16, max_auxiliary_bits = 2)
    @test compared.formulation === :scoped_conflicts && :supports in compared.formulations
    fallback = learn_qubo_composition(source; max_witnesses = 16, max_auxiliary_bits = 2,
        max_local_assignments = 0)
    @test fallback.status === :optimal && fallback.formulation === :supports &&
          fallback.score == 2
    contradiction = learn_qubo_composition(model("<intension>eq(0,1)</intension>");
        max_witnesses = 16, max_auxiliary_bits = 0)
    @test contradiction.status === :optimal &&
          contradiction.formulation === :scoped_conflicts
    @test contradiction.candidate.offset == result.candidate.offset + 1
end

@testitem "XCSP3 search chooses mixed support and conflict encodings" begin
    using Test
    import XCSP3

    declarations = join("<var id=\"$name\">0 1</var>"
    for name in ("a", "b", "c", "d", "e", "f"))
    instance = XCSP3.parse_instance("""
        <instance format="XCSP3" type="CSP">
          <variables>$declarations</variables>
          <constraints>
            <intension>eq(1,1)</intension>
            <sum><list>a b c</list><condition>(eq,0)</condition></sum>
            <sum><list>d e f</list><condition>(ge,1)</condition></sum>
          </constraints>
        </instance>
        """)
    result = learn_qubo_composition(instance; max_witnesses = 64, max_auxiliary_bits = 2)
    @test result.status === :optimal && result.formulation === :scoped_mixed
    @test result.formulations == [:scoped_mixed]
    @test result.score == 2 && length(result.candidate.prefix_bits) == 1
    @test result.support_constraint_indices == [2]
    @test result.scope.witnesses == 64 && result.scope.mixed_examined == 3 &&
          result.scope.mixed_exhausted

    limited = learn_qubo_composition(instance; max_witnesses = 64, max_auxiliary_bits = 2,
        max_mixed_formulations = 1)
    @test limited.status === :feasible && limited.termination === :formulation_limit
    @test limited.support_constraint_indices == [2] && limited.score == 2
    @test limited.scope.mixed_examined == 1 && !limited.scope.mixed_exhausted
    @test_throws ArgumentError learn_qubo_composition(
        instance; max_witnesses = 64, max_auxiliary_bits = 1)
    @test_throws ArgumentError learn_qubo_composition(
        instance; max_witnesses = 64, max_auxiliary_bits = 2,
        max_mixed_formulations = 0)
    checks = Ref(0)
    stopped = learn_qubo_composition(instance; max_witnesses = 64, max_auxiliary_bits = 2,
        cancelled = () -> (checks[] += 1) == 70)
    @test stopped.status === :unknown && stopped.termination === :cancelled
    @test stopped.evaluations == stopped.completed_evaluations == 0
    @test stopped.scope.witnesses == 64 && !stopped.scope.mixed_exhausted
    @test stopped.candidate === nothing && isempty(stopped.formulations)
end

@testitem "XCSP3 intension search compares decomposed and tabulated QUBOs" begin
    using Test
    import XCSP3

    predicate(xml) = only(XCSP3.parse_core_constraints("<constraints><intension>$xml</intension></constraints>"))
    wide = big(2)^80
    conjunction = predicate("<function>and(lt(x,y),eq(add(y,1),z),le(x,$wide))</function>")
    wide_domains = Dict(
        "x" => wide:(wide + 1), "y" => wide:(wide + 1), "z" => (wide + 1):(wide + 2))
    chosen = learn_qubo_composition(
        conjunction, wide_domains; max_witnesses = 8, max_auxiliary_bits = 8)
    @test chosen.status === :optimal && chosen.formulation === :conjunction &&
          chosen.score == 0
    @test chosen.formulations == [:conjunction, :supports, :conflicts]
    @test chosen.completed_evaluations == 3 && chosen.scope.witnesses == 8
    @test chosen.variables == ["x", "y", "z"]
    @test size(chosen.candidate.matrix) == (6, 6)
    under_budget = learn_qubo_composition(conjunction, wide_domains;
        max_witnesses = 8, max_auxiliary_bits = 0)
    @test under_budget.status === :optimal && under_budget.formulations == [:conjunction]
    @test_throws ArgumentError learn_qubo_composition(conjunction, wide_domains;
        max_witnesses = 7, max_auxiliary_bits = 8)

    domains = Dict("x" => 0:1, "y" => 0:1, "z" => 0:1)
    ternary = predicate("eq(add(x,y),z)")
    expired = learn_qubo_composition(ternary, domains;
        max_witnesses = 8, max_auxiliary_bits = 3, time_limit = 0)
    @test expired.status === :unknown && expired.termination === :time_limit
    @test expired.evaluations == 0 && expired.scope.witnesses == 8
    @test expired.variables == ["x", "y", "z"] && isempty(expired.domains)
    conversion_checks = Ref(0)
    early = learn_qubo_composition(
        ternary, domains; max_witnesses = 8, max_auxiliary_bits = 3,
        cancelled = () -> (conversion_checks[] += 1) == 2)
    @test early.status === :unknown && early.termination === :cancelled &&
          early.evaluations == 0
    @test early.scope.witnesses == 8 && isempty(early.domains) &&
          isempty(early.formulations)
    checks = Ref(0)
    cancelled = learn_qubo_composition(ternary, domains; max_witnesses = 8,
        max_auxiliary_bits = 3, cancelled = () -> (checks[] += 1) == 12)
    @test cancelled.status === :unknown && cancelled.termination === :cancelled
    @test isempty(cancelled.formulations) && cancelled.evaluations == 0
    tabulated = learn_qubo_composition(
        ternary, domains; max_witnesses = 8, max_auxiliary_bits = 3)
    @test tabulated.status === :optimal && tabulated.formulation === :supports &&
          tabulated.score == 3
    @test tabulated.formulations == [:supports]
    guarded = predicate("eq(if(eq(y,0),x,div(x,y)),x)")
    binary = learn_qubo_composition(
        guarded, domains; max_witnesses = 4, max_auxiliary_bits = 0)
    @test binary.status === :optimal && binary.formulation === :binary &&
          binary.scope.witnesses == 4
    @test_throws DivideError learn_qubo_composition(predicate("eq(div(x,y),x)"), domains;
        max_witnesses = 4, max_auxiliary_bits = 8)
end

@testitem "Pair relation QUBOs compose and learn the distance predicate from examples" begin
    using Test
    using LinearAlgebra: dot
    import QUBOConstraints: pair_relation_qubo
    import XCSP3

    distances = [abs(a - b) for a in 0:2, b in 0:2]
    pairs = [(i, j) for i in 1:4 for j in (i + 1):4]
    grammar = [(; left,
                   right,
                   op,
                   encoding = pair_relation_qubo(op, (3, 3, 3, 3),
                       left, distances, right, distances))
               for (i, left) in enumerate(pairs) for right in pairs[(i + 1):end]
               for op in ((<), (>), (!=), (==))]
    predicate = only(XCSP3.parse_core_constraints(
        "<constraints><intension>ne(dist(a,b),dist(c,d))</intension></constraints>"))
    oracle(x) = XCSP3.satisfies_intension(predicate, Dict(zip(["a", "b", "c", "d"], x)))
    function accepts(candidate, x)
        (; encoding, left, right) = candidate
        bits = zeros(Int, size(encoding.matrix, 1))
        for i in eachindex(x)
            bits[encoding.variables[i][x[i] + 1]] = 1
        end
        bits[encoding.left[x[left[1]] + 1, x[left[2]] + 1]] = 1
        bits[encoding.right[x[right[1]] + 1, x[right[2]] + 1]] = 1
        return iszero(dot(bits, encoding.matrix, bits) + encoding.offset)
    end
    fit(examples) = [count(
                         example -> accepts(candidate, example.input) != example.feasible,
                         examples)
                     for candidate in grammar]
    propose(scores, _, remaining) = argmin(i -> scores[i], remaining)
    values = vec(collect(Iterators.product(ntuple(_ -> 0:2, 4)...)))
    result = learn_composition(
        fit, propose, accepts, candidate -> count(!iszero, candidate.encoding.matrix),
        oracle, grammar, values; seed_indices = [1])
    @test result.status === :optimal
    @test result.termination === :exhausted
    @test result.evaluations == length(grammar) == 60
    @test result.candidate.left === (1, 2)
    @test result.candidate.right === (3, 4)
    @test result.candidate.op === (!=)
    @test length(result.counterexamples) >= 2
end
