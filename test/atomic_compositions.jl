@testitem "Core intension expression graphs in QUBO and projected bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    cases = (
        (:integer_inline, "lt(add(x,y),z)", +, (<), ((-1, 2), (0, 1), (0, 2)),
            ((-3, 4), (1, 2), (-1, 3))),
        (:integer_wrapped, "<function>eq(abs(x),z)</function>", abs, (==),
            ((-1, 2), (1, 3)), ((-3, 4), (3, 5))),
        (:piecewise_linear_integer, "eq(if(lt(x,0),neg(x),x),z)",
            x -> x < 0 ? -x : x, (==),
            ((-1, 2), (1, 3)), ((-3, 4), (3, 5))),
        (:nonzero_variable_integer_divisor, "eq(div(x,y),z)", div, (==),
            ((-3, 4), (1, 2), (-3, 2)), ((-7, 9), (-2, 3), (3, -4))),
        (:integer_nonlinear_products, "eq(mul(x,y),z)", *, (==),
            ((-1, 2), (0, 3), (0, 6)), ((-3, 4), (-2, 1), (6, -8))),
        (:bounded_integer_exponent, "eq(pow(x,y),z)", ^, (==),
            ((-1, 2), (1, 2), (1, 3)), ((-2, 3), (2, 3), (4, 27)))
    )

    function factors(domains, operation, compare)
        operands = domains[1:(end - 1)]
        states = vec([args for args in Iterators.product(operands...)])
        results = [operation(args...) for args in states]
        slot = length(domains) + 1
        tables = [(; scope = (i, slot),
                      allowed = [x == args[i]
                                 for x in operands[i], args in states])
                  for i in eachindex(operands)]
        push!(tables,
            (; scope = (slot - 1, slot),
                allowed = [compare(result, z)
                           for z in last(domains), result in results]))
        return (; tables, count = length(states))
    end

    function quadratic(domains, program)
        sizes = (map(length, domains)..., program.count)
        q = QC.binary_tables_qubo(sizes, program.tables)
        return (; q.matrix, q.offset, variables = q.variables[1:(end - 1)])
    end

    function bridge(domains, program, word)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, length(domains) + 1)
        source = MOI.VectorOfVariables(variables)
        for (; scope, allowed) in program.tables
            tuples = [(domains[first(scope)][p], k)
                      for p in axes(allowed, 1), k in axes(allowed, 2) if allowed[p, k]]
            list = XCSP3CPE.XCSP3Positions(collect(scope))
            MOI.add_constraint(
                optimizer, source, XCSP3CPE.XCSP3Extension(length(variables); list, tuples))
        end
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) == length(program.tables)
        @test MOI.get(backend, MOI.NumberOfVariables()) - length(domains) == 1
        rows = [(MOI.get(backend, MOI.ConstraintFunction(), index),
                    MOI.get(backend, MOI.ConstraintSet(), index).table)
                for index in indices]
        return p -> any(1:(program.count)) do state
            values = (word(p)..., state)
            all(rows) do (f, table)
                row = MOI.Utilities.eval_variables(v -> values[v.value], f)
                any(==(row), eachrow(table))
            end
        end
    end

    for (variant, expression, operation, comparison, training, reserved) in cases
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:intension, variant).core_section !== nothing
            rule = only(XCSP3.parse_core_constraints(
                "<constraints><intension>$expression</intension></constraints>"))
            for domains in (training, reserved)
                names = length(domains) == 2 ? ("x", "z") : ("x", "y", "z")
                word(p) = map((domain, i) -> domain[i], domains, Tuple(p))
                oracle(p) = XCSP3.satisfies_intension(rule, Dict(zip(names, word(p))))
                positions = vec([collect(p)
                                 for p in Iterators.product(map(eachindex, domains)...)])
                @test any(oracle, positions) && !all(oracle, positions)
                candidate = factors(domains, operation, comparison)
                q = quadratic(domains, candidate)
                b = bridge(domains, candidate, word)
                opposite = factors(domains, operation, (a, z) -> !comparison(a, z))
                options = domains === training ? [quadratic(domains, opposite), q] : [q]
                result = learn_qubo_composition(options, positions, oracle;
                    max_auxiliary_bits = 4, stop_at_first = true)
                @test result.candidate === q
                @test all(p -> b(p) == oracle(p), positions)
                if domains === training
                    result = learn_composition(
                        identity, (_, _, remaining) -> first(remaining),
                        (candidate, p) -> candidate(p), Returns(0), oracle,
                        [bridge(domains, opposite, word), b], positions; stop_at_first = true)
                    @test result.candidate === b
                end
            end
        end
    end
end

@testitem "Core slide in QUBO and the window-routing bridge" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function fixture(variant, heldout)
        circular = variant === :circular
        n = heldout ? 6 : 4
        stride = if variant === :linear_offset
            heldout ? 3 : 2
        elseif circular && heldout
            n - 1
        else
            1
        end
        names = ["x$i" for i in 1:n]
        alphabet = heldout ? (-2, 1) : (0, 1)
        lo, hi = alphabet
        if variant === :integer_extension
            allowed = heldout ? [(lo, hi), (hi, lo), (hi, hi)] :
                      [(lo, lo), (lo, hi), (hi, lo)]
            tuples = join("($(join(row, ',')))" for row in allowed)
            body = "<extension><list>%0 %1</list><supports>$tuples</supports></extension>"
            predicate = (a, b) -> (a, b) in allowed
        else
            target = lo + hi
            body = "<intension>eq(add(%0,%1),$target)</intension>"
            predicate = (a, b) -> a + b == target
        end
        attr = circular ? " circular=\"true\"" : ""
        xml = """
            <constraints><slide$attr><list offset="$stride">$(join(names, ' '))</list>
            $body</slide></constraints>
            """
        rule = only(XCSP3.parse_core_constraints(xml))
        positions = vec([collect(p)
                         for p in Iterators.product(fill(eachindex(alphabet), n)...)])
        word(p) = map(i -> alphabet[i], p)
        oracle(p) = XCSP3.satisfies_slide(rule, Dict(zip(names, word(p))))
        return (; n, alphabet, stride, circular, predicate, positions, word, oracle)
    end

    function local_table(data, correct)
        return [data.predicate(a, b) == correct for a in data.alphabet, b in data.alphabet]
    end

    function quadratic(data, correct)
        allowed = local_table(data, correct)
        last_start = data.circular ? data.n : data.n - 1
        tables = [(; scope = (i, mod1(i + 1, data.n)), allowed)
                  for i in 1:(data.stride):last_start]
        return QC.binary_tables_qubo(fill(length(data.alphabet), data.n), tables)
    end

    function bridge(data, correct)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3SlideBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, data.n)
        allowed = local_table(data, correct)
        tuples = [(data.alphabet[i], data.alphabet[j])
                  for i in axes(allowed, 1), j in axes(allowed, 2) if allowed[i, j]]
        template = MOI.Table([row[j] for row in tuples, j in 1:2])
        limits = (XCSP3CPE.XCSP3Positions(collect(1:(data.n))),)
        set = XCSP3CPE.XCSP3Slide(data.n; lists = limits, offsets = (data.stride,),
            collects = (2,), circular = data.circular, template)
        MOI.add_constraint(optimizer, MOI.VectorOfVariables(variables), set)
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) ==
              length(1:(data.stride):(data.circular ? data.n : data.n - 1))
        @test MOI.get(backend, MOI.NumberOfVariables()) == data.n
        rows = [(MOI.get(backend, MOI.ConstraintFunction(), index),
                    MOI.get(backend, MOI.ConstraintSet(), index).table)
                for index in indices]
        return p -> begin
            values = data.word(p)
            all(rows) do (f, table)
                row = MOI.Utilities.eval_variables(v -> values[v.value], f)
                any(==(row), eachrow(table))
            end
        end
    end

    for variant in (:integer_extension, :integer_intension, :linear_offset, :circular)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:slide, variant).core_section !== nothing
            for heldout in (false, true)
                data = fixture(variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                q = quadratic(data, true)
                b = bridge(data, true)
                candidates = heldout ? [q] : [quadratic(data, false), q]
                result = learn_qubo_composition(candidates, data.positions, data.oracle;
                    max_auxiliary_bits = 0, stop_at_first = true)
                @test result.candidate === q
                @test all(p -> b(p) == data.oracle(p), data.positions)
                if !heldout
                    result = learn_composition(
                        identity, (_, _, remaining) -> first(remaining),
                        (candidate, p) -> candidate(p), Returns(0), data.oracle,
                        [bridge(data, false), b], data.positions; stop_at_first = true)
                    @test result.candidate === b
                end
            end
        end
    end
end

@testitem "Core cumulative and packing loads in QUBO and projected bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    cases = ((:cumulative, :integer_tasks), (:knapsack, :integer_quantities),
        (:bin_packing, :uniform_condition), (:bin_packing, :limits), (:bin_packing, :loads))

    function fixture(family, variant, heldout)
        n = heldout ? 3 : 2
        names = ["x$i" for i in 1:n]
        list = join(names, ' ')
        if family === :cumulative
            domain = heldout ? (-2, -1, 0, 1, 2) : (0, 1, 2)
            lengths = heldout ? (2, 1, 0) : (2, 1)
            heights = heldout ? (3, 2, 1) : (2, 2)
            capacity = heldout ? 3 : 2
            rows = [(;
                        maps = [[start <= t < start + duration ? height : 0
                                 for start in domain]
                                for (duration, height) in zip(lengths, heights)],
                        targets = 0:capacity)
                    for t in 0:(maximum(domain) + maximum(lengths))]
            body = """
                <cumulative><origins>$list</origins><lengths>$(join(lengths, ' '))</lengths>
                <heights>$(join(heights, ' '))</heights><condition>(le,$capacity)</condition></cumulative>
                """
        elseif family === :knapsack
            domain = heldout ? (0, 1, 2) : (0, 1)
            weights = heldout ? (1, 2, 3) : (2, 3)
            profits = heldout ? (3, 1, -1) : (2, -1)
            limit, goal = heldout ? (4, 3) : (3, 1)
            rows = [
                (; maps = [[w * x for x in domain] for w in weights], targets = 0:limit),
                (; maps = [[w * x for x in domain] for w in profits],
                    targets = goal:sum(w -> max(w, 0) * maximum(domain), profits))]
            body = """
                <knapsack><list>$list</list><weights>$(join(weights, ' '))</weights>
                <condition>(le,$limit)</condition><profits>$(join(profits, ' '))</profits>
                <condition>(ge,$goal)</condition></knapsack>
                """
        else
            domain = heldout ? (-1, 0, 1) : (0, 1, 2)
            bins = variant === :uniform_condition ? domain : (0, 1)
            sizes = heldout ? (2, 1, 1) : (1, 2)
            fixed = variant === :uniform_condition ? fill(2, length(bins)) :
                    variant === :limits ? (2, 2) : heldout ? (4, 2) : (1, 2)
            rows = NamedTuple[(;
                                  maps = [[x == bin ? size : 0 for x in domain]
                                          for size in sizes],
                                  targets = variant === :loads ? (0, limit) : (0:limit))
                              for (bin, limit) in zip(bins, fixed)]
            if variant !== :uniform_condition
                push!(rows,
                    (; maps = [[Int(x ∉ bins) for x in domain] for _ in 1:n],
                        targets = (0,)))
            end
            trailer = variant === :uniform_condition ? "<condition>(le,2)</condition>" :
                      variant === :limits ? "<limits>$(join(fixed, ' '))</limits>" :
                      "<loads>$(join(fixed, ' '))</loads>"
            body = "<binPacking><list>$list</list><sizes>$(join(sizes, ' '))</sizes>$trailer</binPacking>"
        end
        rule = only(XCSP3.parse_core_constraints("<constraints>$body</constraints>"))
        positions = vec([collect(p)
                         for p in Iterators.product(fill(eachindex(domain), n)...)])
        evaluate = family === :cumulative ? XCSP3.satisfies_scheduling :
                   XCSP3.satisfies_packing
        oracle(p) = evaluate(rule, Dict(zip(names, [domain[i] for i in p])))
        return (; n, domain, positions, oracle, rows)
    end

    function projected_qubo(data, rows)
        parts = map(rows) do (; maps, targets)
            sizes = [fill(length(data.domain), data.n); length(targets)]
            base = QC._one_hot_layout(sizes, ())
            coefficients = [reduce(vcat, maps); -collect(targets)]
            matrix = BigInt.(base.matrix)
            offset = QC._place_square!(
                matrix, big(base.offset), BigInt.(coefficients), big(0))
            return (; matrix, offset, source = base.variables[1:(end - 1)],
                slack = last(base.variables))
        end
        return p -> sum(parts) do (; matrix, offset, source, slack)
            bits = zeros(Int, size(matrix, 1))
            for (group, i) in zip(source, p)
                bits[group[i]] = 1
            end
            minimum(Iterators.product(fill(0:1, length(slack))...)) do state
                bits[slack] .= state
                sum(bits .* (matrix * bits)) + offset
            end
        end
    end

    function projected_bridge(data, rows)
        # Each load row has its own auxiliary contributions.
        checks = map(rows) do (; maps, targets)
            backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
            optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
            variables = MOI.add_variables(optimizer, 2data.n)
            source = MOI.VectorOfVariables(variables)
            for i in 1:(data.n)
                tuples = collect(zip(data.domain, maps[i]))
                list = XCSP3CPE.XCSP3Positions([i, data.n + i])
                MOI.add_constraint(
                    optimizer, source, XCSP3CPE.XCSP3Extension(2data.n; list, tuples))
            end
            terms = [MOI.ScalarAffineTerm(1, variable)
                     for variable in variables[(data.n + 1):end]]
            total = MOI.add_constraint(optimizer, MOI.ScalarAffineFunction(terms, 0),
                CPE.Domain(Set{Int}(targets)))
            indices = MOI.get(backend,
                MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
            @test length(indices) == data.n
            child = [(MOI.get(backend, MOI.ConstraintFunction(), index),
                         MOI.get(backend, MOI.ConstraintSet(), index).table)
                     for index in indices]
            f = MOI.get(backend, MOI.ConstraintFunction(), total)
            set = MOI.get(backend, MOI.ConstraintSet(), total)
            options = map(unique, maps)
            return p -> any(Iterators.product(options...)) do contributions
                values = ((data.domain[i] for i in p)..., contributions...)
                lookup(v) = values[v.value]
                MOI.Utilities.eval_variables(lookup, f) in set.values || return false
                all(child) do (projection, table)
                    row = MOI.Utilities.eval_variables(lookup, projection)
                    any(==(row), eachrow(table))
                end
            end
        end
        return p -> all(check -> check(p), checks)
    end

    for (family, variant) in cases
        @testset "$family $variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            for heldout in (false, true)
                data = fixture(family, variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                q = projected_qubo(data, data.rows)
                b = projected_bridge(data, data.rows)
                energies = Dict(Tuple(p) => q(p) for p in data.positions)
                @test all(>=(0), values(energies))
                @test all(p -> iszero(energies[Tuple(p)]) == data.oracle(p), data.positions)
                @test all(p -> b(p) == data.oracle(p), data.positions)
                if !heldout
                    wrong = map(row -> (; row.maps, targets = (0,)), data.rows)
                    for (candidate, decoy, accepts) in (
                        (p -> energies[Tuple(p)], projected_qubo(data, wrong),
                            (f, p) -> iszero(f(p))),
                        (b, projected_bridge(data, wrong), (f, p) -> f(p)))
                        result = learn_composition(
                            identity, (_, _, remaining) -> first(remaining),
                            accepts, Returns(0), data.oracle, [decoy, candidate], data.positions;
                            stop_at_first = true)
                        @test result.candidate === candidate
                    end
                end
            end
        end
    end
end

@testitem "Core noOverlap and circuit in QUBO and projected table bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    variants = (:integer_tasks, :integer_boxes, :mixed_integer_task_widths,
        :mixed_integer_box_widths, :zero_not_ignored)

    function fixture(variant, heldout)
        dim = variant in (:integer_boxes, :mixed_integer_box_widths) ? 2 : 1
        variable = variant in (
            :mixed_integer_task_widths, :mixed_integer_box_widths, :zero_not_ignored)
        ignore_zero = variant !== :zero_not_ignored
        n = heldout ? 3 : 2
        names = ["x$i" for i in 1:(n * dim)]
        widths = fill(heldout ? 1 : 2, n * dim)
        text = string.(widths)
        variable && (text[end] = "d")
        function list(values)
            dim == 1 ? join(values, ' ') :
            join("($(join(row, ',')))" for row in eachcol(reshape(values, dim, :)))
        end
        xml = """
            <noOverlap zeroIgnored="$ignore_zero">
            <origins>$(list(names))</origins><lengths>$(list(text))</lengths></noOverlap>
            """
        rule = only(XCSP3.parse_core_constraints("<constraints>$xml</constraints>"))
        origins = heldout ? (-1, 0, 1) : (0, 1, 2)
        domains = (ntuple(_ -> origins, n * dim)..., (variable ? ((-1, 0, 1),) : ())...)
        names = variable ? [names; "d"] : names
        positions = vec([collect(p) for p in Iterators.product(map(eachindex, domains)...)])
        word(p) = map((d, i) -> d[i], domains, Tuple(p))
        oracle(p) = XCSP3.satisfies_scheduling(rule, Dict(zip(names, word(p))))
        return (; dim, n, domains, positions, word, oracle, widths, variable, ignore_zero)
    end

    function pair_factors(data, compare)
        (; dim, n, widths, variable, ignore_zero) = data
        factors = NamedTuple[]
        variable && push!(factors, (; scope = (n * dim + 1,), allowed = x -> only(x) >= 0))
        for j in 2:n, i in 1:(j - 1)
            left = ((i - 1) * dim + 1):(i * dim)
            right = ((j - 1) * dim + 1):(j * dim)
            dynamic = variable && j == n
            scope = dynamic ? (left..., right..., n * dim + 1) : (left..., right...)
            let left = left, right = right, dynamic = dynamic
                function allowed(x)
                    w = Tuple(widths[left])
                    v = dynamic ? (widths[right[1:(end - 1)]]..., last(x)) :
                        Tuple(widths[right])
                    ignore_zero && (any(iszero, w) || any(iszero, v)) && return true
                    return any(1:dim) do axis
                        a, b = x[axis], x[dim + axis]
                        compare(a + w[axis], b) || compare(b + v[axis], a)
                    end
                end
                push!(factors, (; scope, allowed))
            end
        end
        return factors
    end

    function circuit_fixture(variant, heldout)
        n = heldout ? 4 : 3
        shifted = variant in (:shifted_list, :shifted_constant_size, :shifted_variable_size)
        origin = shifted ? (heldout ? -3 : -1) : 0
        labels = origin:(origin + n - 1)
        variable = variant in (:variable_size, :shifted_variable_size)
        constant = variant in (:constant_size, :shifted_constant_size)
        target = heldout ? 3 : 2
        names = ["x$i" for i in 1:n]
        list = join(names, ' ')
        scope = variant === :inline_list ? list :
                "<list startIndex=\"$origin\">$list</list>"
        size = variable ? "<size>s</size>" : constant ? "<size>$target</size>" : ""
        rule = only(XCSP3.parse_core_constraints("<constraints><circuit>$scope$size</circuit></constraints>"))
        keys = variable ? [names; "s"] : names
        domains = ((origin - 1):last(labels), ntuple(_ -> labels, n - 1)...,
            (variable ? (1:n,) : ())...)
        positions = vec([collect(p) for p in Iterators.product(map(eachindex, domains)...)])
        word(p) = map((d, i) -> d[i], domains, Tuple(p))
        oracle(p) = XCSP3.satisfies_circuit(rule, Dict(zip(keys, word(p))))
        return (; n, labels, variable, constant, target, domains, positions, word, oracle)
    end

    function circuit_factors(data, correct)
        (; n, labels, variable, constant, target) = data
        factors = NamedTuple[]
        for i in 1:n
            push!(factors, (; scope = (i,), allowed = x -> only(x) in labels))
            for j in (i + 1):n
                push!(factors, (; scope = (i, j), allowed = x -> first(x) != last(x)))
            end
        end
        function size_matches(x)
            active = count(i -> x[i] != labels[i], 1:n)
            exact = variable ? active == last(x) : !constant || active == target
            return (active >= 2 && exact) == correct
        end
        push!(factors, (; scope = Tuple(1:length(data.domains)), allowed = size_matches))

        # A permutation may have several disjoint cycles. For every directed
        # cycle, forbid its arc conjunction together with an active outsider.
        # A permutation cannot move just one other node.
        for width in 2:(n - 2), cycle in Iterators.product(fill(1:n, width)...)
            allunique(cycle) && first(cycle) == minimum(cycle) || continue
            successors = ntuple(i -> labels[cycle[mod1(i + 1, width)]], width)
            for other in 1:n
                other in cycle && continue
                let successors = successors, other_label = labels[other]
                    allowed(x) = x[1:(end - 1)] != successors || last(x) == other_label
                    push!(factors, (; scope = (cycle..., other), allowed))
                end
            end
        end
        return factors
    end

    function projected_qubo(data, factors)
        parts = map(factors) do (; scope, allowed)
            domains = map(i -> data.domains[i], scope)
            sizes = map(length, domains)
            rejected = [p
                        for p in Iterators.product(map(eachindex, domains)...)
                        if
                        !allowed(map((d, i) -> d[i], domains, p))]
            encoded = QC.forbidden_tables_qubo(
                sizes, [(; scope = Tuple(eachindex(scope)), conflicts = rejected)])
            matrix = encoded.matrix
            # A product prefix links to its parent and to fixed source bits.
            # Eliminate every product bit over both Boolean states, leaf first.
            auxiliary = sort!(collect(values(encoded.prefix_bits)); rev = true)
            parents = Dict(encoded.prefix_bits[prefix] => (length(prefix) == 2 ? nothing :
                                                           encoded.prefix_bits[prefix[1:(end - 1)]])
            for prefix in keys(encoded.prefix_bits))
            @test all(i == j || iszero(matrix[i, j]) || parents[i] == j || parents[j] == i
            for i in auxiliary, j in auxiliary)
            minima = zeros(Int, sizes...)
            for p in Iterators.product(map(eachindex, domains)...)
                fixed = [group[k] for (group, k) in zip(encoded.variables, p)]
                energy = encoded.offset + sum(matrix[fixed, fixed])
                zero_cost = zeros(Int, size(matrix, 1))
                one_cost = copy(zero_cost)
                for bit in auxiliary
                    one_cost[bit] = matrix[bit, bit] + 2sum(matrix[bit, fixed])
                end
                for bit in auxiliary
                    parent = parents[bit]
                    inactive = min(zero_cost[bit], one_cost[bit])
                    if isnothing(parent)
                        energy += inactive
                    else
                        zero_cost[parent] += inactive
                        one_cost[parent] += min(
                            zero_cost[bit], one_cost[bit] + 2matrix[bit, parent])
                    end
                end
                @test energy >= 0
                minima[p...] = energy
            end
            return (; scope, minima)
        end
        return p -> sum(part.minima[(p[i] for i in part.scope)...] for part in parts)
    end

    function bridge(data, factors)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, length(data.domains))
        source = MOI.VectorOfVariables(variables)
        for (; scope, allowed) in factors
            domains = map(i -> data.domains[i], scope)
            tuples = [tuple for tuple in Iterators.product(domains...) if allowed(tuple)]
            list = XCSP3CPE.XCSP3Positions(collect(scope))
            MOI.add_constraint(
                optimizer, source, XCSP3CPE.XCSP3Extension(length(variables); list, tuples))
        end
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) == length(factors)
        @test MOI.get(backend, MOI.NumberOfVariables()) == length(variables)
        rows = [(MOI.get(backend, MOI.ConstraintFunction(), index),
                    MOI.get(backend, MOI.ConstraintSet(), index).table)
                for index in indices]
        return p -> begin
            values = data.word(p)
            all(rows) do (f, table)
                row = MOI.Utilities.eval_variables(v -> values[v.value], f)
                any(==(row), eachrow(table))
            end
        end
    end

    circuits = (:inline_list, :list, :constant_size, :variable_size, :shifted_list,
        :shifted_constant_size, :shifted_variable_size)
    cases = ((:no_overlap, variants, fixture, pair_factors, (<=), (<)),
        (:circuit, circuits, circuit_fixture, circuit_factors, true, false))
    for (family, variants, input, compile, correct, decoy_choice) in cases,
        variant in variants

        @testset "$family $variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            for heldout in (false, true)
                data = input(variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                factors = compile(data, correct)
                q = projected_qubo(data, factors)
                b = bridge(data, factors)
                @test all(p -> iszero(q(p)) == data.oracle(p), data.positions)
                @test all(p -> b(p) == data.oracle(p), data.positions)
                if !heldout
                    wrong = compile(data, decoy_choice)
                    for (candidate, decoy, accepts) in (
                        (q, projected_qubo(data, wrong), (f, p) -> iszero(f(p))),
                        (b, bridge(data, wrong), (f, p) -> f(p)))
                        result = learn_composition(
                            identity, (_, _, remaining) -> first(remaining),
                            accepts, Returns(0), data.oracle, [decoy, candidate], data.positions;
                            stop_at_first = true)
                        @test result.candidate === candidate
                    end
                end
            end
        end
    end
end

@testitem "Core language paths and precedence in QUBO and projected table bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function fixture(variant, heldout)
        n, lo = heldout ? (4, -3) : (3, 0)
        hi = lo + 1
        names = ["x$i" for i in 1:n]
        if variant === :deterministic
            edges = [("a", lo, "a"), ("a", hi, "b"), ("b", hi, "b")]
            start, finals = "a", ("b",)
        elseif variant === :nondeterministic
            edges = [("a", lo, "b"), ("a", lo, "c"), ("b", hi, "f"),
                ("c", lo, "g"), ("f", hi, "f"), ("g", lo, "g")]
            start, finals = "a", ("f", "g")
        else
            edges = [(step == 1 ? "r" : "b$(branch)s$(step-1)", lo + branch,
                         step == n ? "t" : "b$(branch)s$step")
                     for branch in 0:1 for step in 1:n]
            start, finals = "r", ("t",)
        end
        entries = join("($(join(edge, ',')))" for edge in edges)
        body = "<list>$(join(names, ' '))</list><transitions>$entries</transitions>"
        xml = variant === :layered_integer ? "<mdd>$body</mdd>" :
              "<regular>$body<start>$start</start><final>$(join(finals, ' '))</final></regular>"
        rule = only(XCSP3.parse_core_constraints("<constraints>$xml</constraints>"))
        prepared = XCSP3.prepare_language_constraint(rule)
        alphabet = (lo, hi, hi + 1)
        positions = vec([collect(p)
                         for p in Iterators.product(fill(eachindex(alphabet), n)...)])
        word(p) = map(i -> alphabet[i], p)
        oracle(p) = XCSP3.satisfies_language_constraint(prepared, Dict(zip(names, word(p))))
        return (; n, edges, start, finals, alphabet, positions, word, oracle)
    end

    function precedence_fixture(variant, heldout)
        n = heldout ? 4 : 3
        lo = heldout ? -3 : 0
        alphabet = heldout ? (lo, lo + 2, lo + 3) : (lo, lo + 1, lo + 2)
        names = ["x$i" for i in 1:n]
        explicit = variant in (:explicit, :covered)
        covered = variant === :covered
        ordered_values = explicit ? (last(alphabet), first(alphabet)) : alphabet
        list = variant === :inline_implicit ? join(names, ' ') :
               "<list>$(join(names, ' '))</list>"
        attr = covered ? " covered=\"true\"" : ""
        values = explicit ? "<values$attr>$(join(ordered_values, ' '))</values>" : ""
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><precedence>$list$values</precedence></constraints>"))
        declared = Dict(name => [(value, value) for value in alphabet] for name in names)
        positions = vec([collect(p)
                         for p in Iterators.product(fill(eachindex(alphabet), n)...)])
        word(p) = map(i -> alphabet[i], p)
        function oracle(p)
            XCSP3.satisfies_precedence(rule, Dict(zip(names, word(p))); domains = declared)
        end

        # A state records the length of the prefix already encountered.
        ranks = Dict(value => i for (i, value) in enumerate(ordered_values))
        states = 0:length(ordered_values)
        edges = [(seen, value, max(seen, get(ranks, value, 0)))
                 for seen in states,
                 value in alphabet if get(ranks, value, 0) <= seen + 1]
        finals = covered ? (last(states),) : states
        return (; n, edges, start = 0, finals, alphabet, positions, word, oracle)
    end

    function pair_factors(data, link)
        layers = Vector{eltype(data.edges)}[]
        reachable = Set([data.start])
        for step in 1:(data.n)
            arcs = [edge
                    for edge in data.edges
                    if first(edge) in reachable &&
                       (step < data.n || last(edge) in data.finals)]
            push!(layers, arcs)
            reachable = Set(last.(arcs))
        end
        n = data.n
        tables = [(; scope = (i, n + i),
                      allowed = [x == label
                                 for x in data.alphabet, (_, label, _) in layers[i]])
                  for i in 1:n]
        append!(tables,
            [(; scope = (n + i, n + i + 1),
                 allowed = [link(last(a), first(b))
                            for a in layers[i], b in layers[i + 1]]) for i in 1:(n - 1)])
        sizes = [fill(length(data.alphabet), n); length.(layers)]
        return (; tables, sizes)
    end

    function projected_qubo(data, factors)
        encoded = QC.binary_tables_qubo(factors.sizes, factors.tables)
        matrix = encoded.matrix
        n = data.n
        groups = encoded.variables
        aux = groups[(n + 1):end]
        for j in 1:n, i in 1:n
            i != j && @test all(iszero, matrix[groups[i], aux[j]])
            abs(i - j) > 1 && @test all(iszero, matrix[aux[i], aux[j]])
        end
        # Retain every binary subset, including non-one-hot auxiliary states.
        # With source bits fixed the quadratic objective is a chain of blocks.
        function subset(bits)
            [[bit for (bit, take) in zip(bits, choices) if take]
             for choices in Iterators.product(fill((false, true), length(bits))...)] |> vec
        end
        states = subset.(aux)
        internal = [[sum(matrix[a, a]) for a in choices] for choices in states]
        cross = [[2sum(matrix[a, b]) for a in states[i], b in states[i + 1]]
                 for i in 1:(n - 1)]
        return p -> begin
            source = [groups[i][p[i]] for i in 1:n]
            energy = encoded.offset + sum(matrix[source, source])
            cost = [internal[1][k] + 2sum(matrix[source[1], a])
                    for (k, a) in enumerate(states[1])]
            for i in 2:n
                cost = [internal[i][k] + 2sum(matrix[source[i], a]) +
                        minimum(cost[j] + cross[i - 1][j, k] for j in eachindex(cost))
                        for (k, a) in enumerate(states[i])]
            end
            return energy + minimum(cost)
        end
    end

    function bridge(data, factors)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, length(factors.sizes))
        domains = (ntuple(_ -> data.alphabet, data.n)...,
            (1:k for k in factors.sizes[(data.n + 1):end])...)
        source = MOI.VectorOfVariables(variables)
        for (; scope, allowed) in factors.tables
            i, j = scope
            tuples = [(domains[i][a], domains[j][b])
                      for a in axes(allowed, 1),
                      b in axes(allowed, 2) if allowed[a, b]]
            set = XCSP3CPE.XCSP3Extension(
                length(variables); list = XCSP3CPE.XCSP3Positions(collect(scope)), tuples)
            MOI.add_constraint(optimizer, source, set)
        end
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) == length(factors.tables)
        rows = [(MOI.get(backend, MOI.ConstraintFunction(), index),
                    MOI.get(backend, MOI.ConstraintSet(), index).table)
                for index in indices]
        return p -> any(Iterators.product(domains[(data.n + 1):end]...)) do arcs
            values = (data.word(p)..., arcs...)
            all(rows) do (f, table)
                row = MOI.Utilities.eval_variables(v -> values[v.value], f)
                any(==(row), eachrow(table))
            end
        end
    end

    cases = (
        (:regular, :deterministic), (:regular, :nondeterministic), (:mdd, :layered_integer),
        (:precedence, :explicit), (:precedence, :covered), (:precedence, :implicit),
        (:precedence, :inline_implicit))
    for (family, variant) in cases
        @testset "$variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            for heldout in (false, true)
                data = family === :precedence ? precedence_fixture(variant, heldout) :
                       fixture(variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                factors = pair_factors(data, (==))
                q = projected_qubo(data, factors)
                b = bridge(data, factors)
                for p in data.positions
                    expected = data.oracle(p)
                    energy = q(p)
                    @test energy >= 0
                    @test iszero(energy) == expected
                    @test b(p) == expected
                end
                if !heldout
                    wrong = pair_factors(data, (!=))
                    for (candidate, decoy, accepts) in (
                        (q, projected_qubo(data, wrong), (f, p) -> iszero(f(p))),
                        (b, bridge(data, wrong), (f, p) -> f(p)))
                        result = learn_composition(
                            identity, (_, _, remaining) -> first(remaining),
                            accepts, Returns(0), data.oracle, [decoy, candidate], data.positions;
                            stop_at_first = true)
                        @test result.candidate === candidate
                    end
                end
            end
        end
    end
end

@testitem "Core channel in QUBO and projected table bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    variants = (:involution, :inline_involution, :equal_inverse,
        :partial_inverse, :boolean_selection)
    function fixture(variant, heldout)
        n = heldout ? 3 : 2
        m = variant === :partial_inverse ? n + 1 : n
        single = variant in (:involution, :inline_involution)
        selection = variant === :boolean_selection
        first_origin = heldout && variant !== :inline_involution ? -1 : 0
        second_origin = single ? first_origin : heldout ? 2 : 0
        first_labels = first_origin:(first_origin + n - 1)
        second_labels = second_origin:(second_origin + m - 1)
        first_names = ["x$i" for i in 1:n]
        second_names = ["y$i" for i in 1:m]
        text = join(first_names, ' ')
        list = "<list startIndex=\"$first_origin\">$text</list>"
        body = if variant === :inline_involution
            text
        elseif selection
            "$list<value>selected</value>"
        elseif single
            list
        else
            "$list<list startIndex=\"$second_origin\">$(join(second_names, ' '))</list>"
        end
        rule = only(XCSP3.parse_core_constraints("<constraints><channel>$body</channel></constraints>"))
        names = single ? first_names :
                selection ? [first_names; "selected"] : [first_names; second_names]
        domains = if selection
            (-1:2, ntuple(_ -> 0:1, n - 1)..., (first_origin - 1):last(first_labels))
        else
            starts = ((second_origin - 1):last(second_labels),
                ntuple(_ -> second_labels, n - 1)...)
            single ? starts :
            (starts..., ntuple(_ -> (first_origin - 1):last(first_labels), m)...)
        end
        positions = vec([collect(p) for p in Iterators.product(map(eachindex, domains)...)])
        word(p) = map((d, i) -> d[i], domains, Tuple(p))
        oracle(p) = XCSP3.satisfies_channel(rule, Dict(zip(names, word(p))))
        return (; n, m, single, selection, first_labels,
            second_labels, domains, positions, word, oracle)
    end

    function pair_factors(data, correct)
        tables = NamedTuple[]
        function place(i, j, permitted)
            allowed = [permitted(a, b) for a in data.domains[i], b in data.domains[j]]
            push!(tables, (; scope = (i, j), allowed))
        end
        if data.selection
            slot = length(data.domains)
            for (i, label) in enumerate(data.first_labels)
                place(i,
                    slot,
                    (bit, selected) -> selected in data.first_labels &&
                        (bit == (selected == label)) == correct)
            end
        else
            for (i, first_label) in enumerate(data.first_labels)
                place(i, i, (value, _) -> value in data.second_labels)
                for (j, second_label) in enumerate(data.second_labels)
                    slot = data.single ? j : data.n + j
                    place(i,
                        slot,
                        (value, back) -> value != second_label ||
                            (back == first_label) == correct)
                end
            end
        end
        return tables
    end

    function bridge(data, tables)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, length(data.domains))
        source = MOI.VectorOfVariables(variables)
        for (; scope, allowed) in tables
            i, j = scope
            tuples = [(data.domains[i][a], data.domains[j][b])
                      for a in axes(allowed, 1), b in axes(allowed, 2) if allowed[a, b]]
            set = XCSP3CPE.XCSP3Extension(
                length(variables); list = XCSP3CPE.XCSP3Positions(collect(scope)), tuples)
            MOI.add_constraint(optimizer, source, set)
        end
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) == length(tables)
        @test MOI.get(backend, MOI.NumberOfVariables()) == length(variables)
        rows = [(MOI.get(backend, MOI.ConstraintFunction(), index),
                    MOI.get(backend, MOI.ConstraintSet(), index).table)
                for index in indices]
        return p -> begin
            values = data.word(p)
            all(rows) do (f, table)
                row = MOI.Utilities.eval_variables(v -> values[v.value], f)
                any(==(row), eachrow(table))
            end
        end
    end

    for variant in variants
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:channel, variant).core_section !== nothing
            for heldout in (false, true)
                data = fixture(variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                sizes = map(length, data.domains)
                factors = pair_factors(data, true)
                q = QC.binary_tables_qubo(sizes, factors)
                b = bridge(data, factors)
                decoy = pair_factors(data, false)
                candidates = heldout ? [q] : [QC.binary_tables_qubo(sizes, decoy), q]
                result = learn_qubo_composition(candidates, data.positions, data.oracle;
                    max_auxiliary_bits = 0, stop_at_first = true)
                @test result.candidate === q
                @test all(p -> b(p) == data.oracle(p), data.positions)
                if !heldout
                    result = learn_composition(
                        identity, (_, _, remaining) -> first(remaining),
                        (candidate, p) -> candidate(p), Returns(0), data.oracle,
                        [bridge(data, decoy), b], data.positions; stop_at_first = true)
                    @test result.candidate === b
                end
            end
        end
    end
end

@testitem "Core extrema in QUBO and projected table bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function fixture(family, variant, heldout)
        n = heldout ? 4 : 3
        viewed = variant === :integer_views
        alphabet = heldout ? (-3, -1, 1, 2) : (-2, -1, 1, 2)
        targets = viewed ? (1, 2) : (heldout ? (-1, 2) : (-1, 1))
        names = ["x$i" for i in 1:n]
        list = viewed ? ["abs($name)" for name in names] : names
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><$family><list>$(join(list, ' '))</list>
            <condition>(eq,v)</condition></$family></constraints>
            """))
        domains = (ntuple(_ -> alphabet, n)..., targets)
        positions = vec([collect(p) for p in Iterators.product(map(eachindex, domains)...)])
        word(p) = map((d, i) -> d[i], domains, Tuple(p))
        oracle(p) = XCSP3.satisfies_connection(rule, Dict(zip((names..., "v"), word(p))))
        selections = vec([(i, target) for i in 1:n, target in targets])
        return (; n, domains, positions, word, oracle,
            selections, view = viewed ? abs : identity)
    end

    function pair_factors(data, compare)
        index = length(data.domains) + 1
        tables = [(; scope = (i, index),
                      allowed = [i == selected ? data.view(x) == target :
                                 compare(data.view(x), target)
                                 for x in data.domains[i],
                      (selected, target) in data.selections]) for i in 1:(data.n)]
        push!(tables,
            (; scope = (index - 1, index),
                allowed = [x == target
                           for x in last(data.domains), (_, target) in data.selections]))
        return tables
    end

    function quadratic(data, tables)
        sizes = (map(length, data.domains)..., length(data.selections))
        q = QC.binary_tables_qubo(sizes, tables)
        return (; q.matrix, q.offset, variables = q.variables[1:(end - 1)])
    end

    function bridge(data, tables)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, length(data.domains) + 1)
        source = MOI.VectorOfVariables(variables)
        for (; scope, allowed) in tables
            tuples = [(data.domains[first(scope)][p], k)
                      for p in axes(allowed, 1), k in axes(allowed, 2) if allowed[p, k]]
            list = XCSP3CPE.XCSP3Positions(collect(scope))
            MOI.add_constraint(
                optimizer, source, XCSP3CPE.XCSP3Extension(length(variables); list, tuples))
        end
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) == length(tables)
        @test MOI.get(backend, MOI.NumberOfVariables()) - length(data.domains) == 1
        return p -> any(eachindex(data.selections)) do selection
            values = (data.word(p)..., selection)
            all(indices) do index
                f = MOI.get(backend, MOI.ConstraintFunction(), index)
                rows = MOI.get(backend, MOI.ConstraintSet(), index).table
                row = MOI.Utilities.eval_variables(v -> values[v.value], f)
                any(==(row), eachrow(rows))
            end
        end
    end

    for (family, compare, opposite) in ((:minimum, (>=), (<=)), (:maximum, (<=), (>=))),
        variant in (:integer_list, :integer_views)

        @testset "$family $variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            for heldout in (false, true)
                data = fixture(family, variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                factors = pair_factors(data, compare)
                q = quadratic(data, factors)
                b = bridge(data, factors)
                wrong = pair_factors(data, opposite)
                candidates = heldout ? [q] : [quadratic(data, wrong), q]
                result = learn_qubo_composition(candidates, data.positions, data.oracle;
                    max_auxiliary_bits = 8, stop_at_first = true)
                @test result.candidate === q
                @test all(p -> b(p) == data.oracle(p), data.positions)
                if !heldout
                    result = learn_composition(
                        identity, (_, _, remaining) -> first(remaining),
                        (candidate, p) -> candidate(p), Returns(0), data.oracle,
                        [bridge(data, wrong), b], data.positions; stop_at_first = true)
                    @test result.candidate === b
                end
            end
        end
    end
end

@testitem "Core element selection in QUBO and projected table bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    variants = (:member, :indexed_variables, :indexed_values, :legacy_value,
        :integer_matrix, :integer_matrix_values, :legacy_matrix_value)

    function fixture(variant, heldout)
        matrix = variant in (:integer_matrix, :integer_matrix_values, :legacy_matrix_value)
        member = variant === :member
        literal = variant in (:indexed_values, :integer_matrix_values)
        legacy = member || variant in (:legacy_value, :legacy_matrix_value)
        width, origin = heldout ? (3, -2) : (2, 0)
        height = matrix ? 2 : 1
        ncells = width * height
        alphabet = heldout ? (-1, 2) : (0, 1)
        constants = [alphabet[isodd(i) ? 1 : 2] for i in 1:ncells]
        entries = literal ? string.(constants) : ["x$i" for i in 1:ncells]
        indices = member ? () : matrix ? ("r", "c") : ("c",)
        extents = matrix ? (height, width) : (width,)
        access = if matrix
            rows = join("($(join(entries[(r-1)*width+1:r*width], ',')))" for r in 1:height)
            "<matrix startRowIndex=\"$origin\" startColIndex=\"$origin\">$rows</matrix>"
        else
            attr = member ? "" : " startIndex=\"$origin\""
            "<list$attr>$(join(entries, ' '))</list>"
        end
        index_xml = member ? "" : "<index>$(join(indices, ' '))</index>"
        relation = legacy ? "<value>v</value>" : "<condition>(eq,v)</condition>"
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><element>$access$index_xml$relation</element></constraints>"))
        names = (literal ? () : Tuple(entries), indices, ("v",))
        source_names = (names[1]..., names[2]..., names[3]...)
        valid_axes = map(extent -> origin:(origin + extent - 1), extents)
        index_domains = member ? () :
                        map(axis -> (first(axis) - 1):(last(axis) + 1), valid_axes)
        cell_domains = literal ? () : ntuple(_ -> alphabet, ncells)
        domains = (cell_domains..., index_domains..., alphabet)
        # Membership is an existential lookup with an index local to the composition.
        all_domains = member ? (domains..., 1:ncells) : domains
        index_slots = member ? (length(all_domains),) :
                      Tuple((length(cell_domains) + 1):(length(domains) - 1))
        positions = vec([collect(p) for p in Iterators.product(map(eachindex, domains)...)])
        word(p) = map((d, i) -> d[i], domains, Tuple(p))
        oracle(p) = XCSP3.satisfies_connection(rule, Dict(zip(source_names, word(p))))
        return (; member, literal, constants, ncells, width, origin, valid_axes,
            domains, all_domains, index_slots, positions, word, oracle)
    end

    function local_factors(data, equal)
        factors = NamedTuple[]
        if !data.member
            for (slot, bounds) in zip(data.index_slots, data.valid_axes)
                push!(factors,
                    (; scope = (slot,), permitted = values -> only(values) in bounds))
            end
        end
        for cell in 1:(data.ncells)
            target = length(data.domains)
            coordinates = data.member ? (cell,) :
                          length(data.index_slots) == 1 ?
                          (data.origin + cell - 1,) :
                          (data.origin + (cell - 1) ÷ data.width,
                data.origin + (cell - 1) % data.width)
            scope = data.literal ? (data.index_slots..., target) :
                    (data.index_slots..., target, cell)
            arity = length(coordinates)
            let coordinates = coordinates, constant = data.constants[cell]
                function permitted(values)
                    values[1:arity] == coordinates || return true
                    expected = data.literal ? constant : last(values)
                    return (values[arity + 1] == expected) == equal
                end
                push!(factors, (; scope, permitted))
            end
        end
        return factors
    end

    function conflicts(domains, permitted)
        return [p
                for p in Iterators.product(map(eachindex, domains)...)
                if
                !permitted(map((domain, index) -> domain[index], domains, p))]
    end

    function quadratic(data, factors)
        if data.member
            tables = [(; scope,
                          conflicts = conflicts(
                              map(i -> data.all_domains[i], scope), permitted))
                      for (; scope, permitted) in factors]
            model = QC.forbidden_tables_qubo(
                map(length, data.all_domains), tables; max_auxiliary_bits = 8)
            combined = (;
                model.matrix, model.offset, variables = model.variables[1:(end - 1)])
            return combined
        end
        # Indexed cases have one independent set of auxiliaries per local factor.
        terms = map(factors) do (; scope, permitted)
            domains = map(i -> data.all_domains[i], scope)
            sizes = map(length, domains)
            table = (;
                scope = Tuple(eachindex(scope)), conflicts = conflicts(domains, permitted))
            model = QC.forbidden_tables_qubo(sizes, [table]; max_auxiliary_bits = 8)
            auxiliary = setdiff(
                axes(model.matrix, 1), reduce(vcat, collect.(model.variables)))
            bits = zeros(Int, size(model.matrix, 1))
            minima = zeros(Int, sizes...)
            for p in Iterators.product(map(eachindex, domains)...)
                fill!(bits, 0)
                for (i, k) in enumerate(p)
                    bits[model.variables[i][k]] = 1
                end
                energy = minimum(Iterators.product(fill(
                    0:1, length(auxiliary))...)) do state
                    bits[auxiliary] .= state
                    sum(bits .* (model.matrix * bits)) + model.offset
                end
                @test energy >= 0
                minima[p...] = energy
            end
            return (; scope, minima)
        end
        return p -> sum(term.minima[(p[i] for i in term.scope)...] for term in terms)
    end

    function projected_bridge(data, factors)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, length(data.all_domains))
        source = MOI.VectorOfVariables(variables)
        for (; scope, permitted) in factors
            domains = map(i -> data.all_domains[i], scope)
            tuples = [values
                      for values in Iterators.product(domains...) if permitted(values)]
            set = XCSP3CPE.XCSP3Extension(
                length(variables); list = XCSP3CPE.XCSP3Positions(collect(scope)), tuples)
            MOI.add_constraint(optimizer, source, set)
        end
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) == length(factors)
        @test MOI.get(backend, MOI.NumberOfVariables()) - length(data.domains) ==
              Int(data.member)
        witnesses = data.member ? [(i,) for i in 1:(data.ncells)] : [()]
        return p -> any(witnesses) do witness
            word = (data.word(p)..., witness...)
            all(indices) do index
                f = MOI.get(backend, MOI.ConstraintFunction(), index)
                rows = MOI.get(backend, MOI.ConstraintSet(), index).table
                row = MOI.Utilities.eval_variables(v -> word[v.value], f)
                any(==(row), eachrow(rows))
            end
        end
    end

    for variant in variants
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:element, variant).core_section !== nothing
            for heldout in (false, true)
                data = fixture(variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                factors = local_factors(data, true)
                q = quadratic(data, factors)
                if data.member
                    result = learn_qubo_composition([q], data.positions, data.oracle;
                        max_auxiliary_bits = 12, stop_at_first = true)
                    @test result.candidate === q
                else
                    @test all(p -> iszero(q(p)) == data.oracle(p), data.positions)
                    if !heldout
                        wrong = quadratic(data, local_factors(data, false))
                        result = learn_composition(
                            identity, (_, _, remaining) -> first(remaining),
                            (candidate, p) -> iszero(candidate(p)), Returns(0), data.oracle,
                            [wrong, q], data.positions; stop_at_first = true)
                        @test result.candidate === q
                    end
                end
                b = projected_bridge(data, factors)
                @test all(p -> b(p) == data.oracle(p), data.positions)
            end
        end
    end
end

@testitem "Core tuple comparison in QUBO and projected bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function fixture(family, reserved)
        rows, columns = reserved ? (3, 2) : (2, 2)
        grid = reshape(collect(1:(rows * columns)), columns, rows)'
        alphabet = reserved ? (-2, 4) : (0, 1)
        n = length(grid)
        names = ["x$i" for i in 1:n]
        matrix = family === :lex_matrix
        different = family === :all_different_lists
        tag = matrix ? "ordered" : different ? "allDifferent" : "lex"
        scope = matrix ?
                "<matrix>$(join("($(join(names[row], ',')))" for row in eachrow(grid)))</matrix>" :
                join("<list>$(join(names[row], ' '))</list>" for row in eachrow(grid))
        strict = reserved && !different
        operator = different ? "" : "<operator>$(strict ? "lt" : "le")</operator>"
        rule = only(XCSP3.parse_core_constraints("<constraints><$tag>$scope$operator</$tag></constraints>"))
        rows_indices = collect.(eachrow(grid))
        columns_indices = collect.(eachcol(grid))
        axes = matrix ? (rows_indices, columns_indices) : (rows_indices,)
        pairs = [(axis[i], axis[j]) for axis in axes for j in 2:length(axis)
                 for i in (different ? (1:(j - 1)) : ((j - 1):(j - 1)))]
        positions = vec([collect(p) for p in Iterators.product(fill(1:2, n)...)])
        word(p) = [alphabet[i] for i in p]
        oracle(p) = XCSP3.satisfies_comparison(rule, Dict(zip(names, word(p))))
        return (; alphabet, n, different, strict, pairs, positions, word, oracle)
    end

    function local_program(data, left, right, correct)
        width = length(left)
        weights = [2^(width - i) for i in 1:width]
        bound = 2^width - 1
        # Bind the signed rank difference to an admissible value.
        # The comparator receives the difference as its left operand.
        permitted = data.different ? [d for d in (-bound):bound if (d != 0) == correct] :
                    [d
                     for d in (-bound):bound if ((data.strict ? d < 0 : d <= 0) == correct)]
        domains = (ntuple(_ -> (0, 1), 2width)..., permitted)
        coefficients = (weights..., (-weights)..., -1)
        encoding = QC.materialize_atomic_qubo((; weight_slot = 1, target_slot = nothing),
            domains, (coefficients,))
        return (; left, right, weights, permitted, encoding)
    end

    function projected_qubo(data, programs)
        # Auxiliary groups are disjoint between terms. With source bits fixed,
        # the minimum of their sum is the sum of the individual exact minima.
        minima = map(programs) do program
            (; left, right, encoding) = program
            indices = [left; right]
            source = encoding.variables[1:length(indices)]
            auxiliary = last(encoding.variables)
            bits = zeros(Int, size(encoding.matrix, 1))
            table = Dict{Tuple, BigInt}()
            for positions in Iterators.product(fill(1:2, length(indices))...)
                fill!(bits, 0)
                for (group, position) in zip(source, positions)
                    bits[group[position]] = 1
                end
                minimum_energy = minimum(Iterators.product(fill(
                    0:1, length(auxiliary))...)) do state
                    bits[auxiliary] .= state
                    sum(bits .* (encoding.matrix * bits)) + encoding.offset
                end
                @test minimum_energy >= 0
                table[positions] = minimum_energy
            end
            return (; indices, table)
        end
        return p -> sum(term.table[Tuple(p[term.indices])] for term in minima)
    end

    function projected_bridge(data, programs)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, data.n)
        lo, hi = data.alphabet
        for (; left, right, weights, permitted) in programs
            terms = [MOI.ScalarAffineTerm(weight, variables[i])
                     for (indices, sign) in ((left, 1), (right, -1))
                     for (i, weight) in zip(indices, sign .* weights)]
            f = MOI.Utilities.vectorize([MOI.ScalarAffineFunction(terms, 0)])
            tuples = [(d * (hi - lo),) for d in permitted]
            set = XCSP3CPE.XCSP3Extension(1; list = XCSP3CPE.XCSP3Positions([1]), tuples)
            MOI.add_constraint(optimizer, f, set)
        end
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorAffineFunction{Int}, MOI.Table{Int}}())
        @test length(indices) == length(programs)
        @test MOI.get(backend, MOI.NumberOfVariables()) == data.n
        return p -> begin
            values = data.word(p)
            all(indices) do index
                f = MOI.get(backend, MOI.ConstraintFunction(), index)
                rows = MOI.get(backend, MOI.ConstraintSet(), index).table
                row = MOI.Utilities.eval_variables(v -> values[v.value], f)
                any(==(row), eachrow(rows))
            end
        end
    end

    for (family, variant) in ((:all_different_lists, :integer_tuples),
        (:lex_lists, :integer_tuples), (:lex_matrix, :integer_matrix))
        @testset "$family" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            for reserved in (false, true)
                data = fixture(family, reserved)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                programs = [local_program(data, left, right, true)
                            for (left, right) in data.pairs]
                energy = projected_qubo(data, programs)
                bridge = projected_bridge(data, programs)
                @test all(p -> iszero(energy(p)) == data.oracle(p), data.positions)
                @test all(p -> bridge(p) == data.oracle(p), data.positions)
                if !reserved
                    wrong = [local_program(data, left, right, false)
                             for (left, right) in data.pairs]
                    for (candidate, decoy, accepts) in (
                        (energy, projected_qubo(data, wrong), (f, p) -> iszero(f(p))),
                        (bridge, projected_bridge(data, wrong), (f, p) -> f(p)))
                        result = learn_composition(
                            identity, (_, _, remaining) -> first(remaining),
                            accepts, Returns(0), data.oracle, [decoy, candidate], data.positions;
                            stop_at_first = true)
                        @test result.candidate === candidate
                    end
                end
            end
        end
    end
end

@testitem "Core distribute in QUBO and the variable-cardinality bridge" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function fixture(heldout)
        n = heldout ? 3 : 2
        keys = heldout ? (2, 3) : (0, 1)
        alphabet = heldout ? (2, 7) : (0, 1)
        domains = (ntuple(_ -> alphabet, n)..., keys, keys, 0:n, 0:n)
        names = ["x$i" for i in eachindex(domains)]
        closed = heldout ? " closed=\"true\"" : ""
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><cardinality><list>$(join(names[1:n], ' '))</list>
            <values$closed>$(join(names[n+1:n+2], ' '))</values>
            <occurs>$(join(names[n+3:n+4], ' '))</occurs></cardinality></constraints>
            """))
        positions = vec([collect(p) for p in Iterators.product(map(eachindex, domains)...)])
        word(p) = map((d, i) -> d[i], domains, Tuple(p))
        oracle(p) = XCSP3.satisfies_counting(rule, Dict(zip(names, word(p))))
        return (; n, domains, positions, word, oracle, closed = heldout)
    end

    function quadratic(data; distinct = true)
        n = data.n
        products = [[(i, a, n + j, b) for i in 1:n
                     for (a, x) in enumerate(data.domains[i])
                     for (b, key) in enumerate(data.domains[n + j]) if x == key]
                    for j in 1:2]
        layout = QC._one_hot_layout(map(length, data.domains), length.(products))
        matrix = BigInt.(layout.matrix)
        offset = big(layout.offset)
        if distinct
            for (a, x) in enumerate(data.domains[n + 1]),
                (b, y) in enumerate(data.domains[n + 2])

                x == y && QC._place_pair!(
                    matrix, layout.variables[n + 1][a], layout.variables[n + 2][b], 1)
            end
        end
        total = zeros(BigInt, size(matrix, 1))
        for (j, cells) in enumerate(products)
            bits = layout.selectors[j]
            coefficients = zeros(BigInt, size(matrix, 1))
            for ((i, a, key, b), product) in zip(cells, bits)
                QC._place_boolean_product!(
                    matrix, layout.variables[i][a], layout.variables[key][b], product)
                coefficients[product] = 1
            end
            occurrence = n + 2 + j
            coefficients[layout.variables[occurrence]] .= -collect(data.domains[occurrence])
            total[layout.variables[occurrence]] .= collect(data.domains[occurrence])
            offset = QC._place_square!(matrix, offset, coefficients, big(0))
        end
        data.closed && (offset = QC._place_square!(matrix, offset, total, big(n)))
        return (; matrix, offset, layout.variables)
    end

    function bridge(data)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3DistributeBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, length(data.domains))
        set = XCSP3CPE.XCSP3Cardinality(data.n; values = XCSP3CPE.XCSP3Variables(2),
            occurs = XCSP3CPE.XCSP3Variables(2), closed = data.closed)
        MOI.add_constraint(optimizer, MOI.VectorOfVariables(variables), set)
        global_set = CPE.GlobalCardinality{
            CPE.VARIABLE_COUNTED_VALUES, CPE.OPEN_COUNTED_VALUES, Int}
        count_index = only(MOI.get(
            backend, MOI.ListOfConstraintIndices{MOI.VectorOfVariables, global_set}()))
        distinct_index = only(MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.AllDifferent}()))
        closure = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.ScalarAffineFunction{Int}, MOI.EqualTo{Int}}())
        @test length(closure) == Int(data.closed)
        @test MOI.get(backend, MOI.NumberOfVariables()) == length(variables)
        return p -> begin
            word = data.word(p)
            lookup(v) = word[v.value]
            f = MOI.get(backend, MOI.ConstraintFunction(), distinct_index)
            allunique(MOI.Utilities.eval_variables(lookup, f)) || return false
            f = MOI.get(backend, MOI.ConstraintFunction(), count_index)
            set = MOI.get(backend, MOI.ConstraintSet(), count_index)
            n, m = set.dimension, set.n_values
            output = MOI.Utilities.eval_variables(lookup, f)
            for i in 1:m
                count(==(output[n + m + i]), view(output, 1:n)) == output[n + i] ||
                    return false
            end
            return all(closure) do index
                f = MOI.get(backend, MOI.ConstraintFunction(), index)
                set = MOI.get(backend, MOI.ConstraintSet(), index)
                MOI.Utilities.eval_variables(lookup, f) == set.value
            end
        end
    end

    @test XCSP3.coverage_entry(:cardinality, :distribute).core_section !== nothing
    for heldout in (false, true)
        data = fixture(heldout)
        @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
        q = quadratic(data)
        candidates = heldout ? [q] : [quadratic(data; distinct = false), q]
        result = learn_qubo_composition(candidates, data.positions, data.oracle;
            max_auxiliary_bits = 8, stop_at_first = true)
        @test result.candidate === q
        b = bridge(data)
        @test all(p -> b(p) == data.oracle(p), data.positions)
    end
end

@testitem "Core fixed-value cardinality in QUBO and projected counting bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function fixture(variant, heldout)
        n = heldout ? 4 : 3
        alphabet = heldout ? (-1, 0, 2) : (0, 1, 2)
        keys = heldout ? (0, 2) : (0, 1)
        closed = variant === :closed
        variable = variant === :variable_occurrences
        occurs = variant === :interval_occurrences ? (heldout ? (1:2, 2:3) : (0:1, 1:2)) :
                 closed ? (1, n - 1) : (1, 1)
        domains = variable ? (ntuple(_ -> alphabet, n)..., 0:n, 0:n) :
                  ntuple(_ -> alphabet, n)
        names = ["x$i" for i in eachindex(domains)]
        spelling(spec) = spec isa Int ? string(spec) : "$(first(spec))..$(last(spec))"
        occurrence_text = variable ? names[(n + 1):end] : map(spelling, occurs)
        attr = closed ? " closed=\"true\"" : ""
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><cardinality><list>$(join(names[1:n], ' '))</list>
            <values$attr>$(join(keys, ' '))</values><occurs>$(join(occurrence_text, ' '))</occurs>
            </cardinality></constraints>
            """))
        positions = vec([collect(p) for p in Iterators.product(map(eachindex, domains)...)])
        word(p) = map((d, i) -> d[i], domains, Tuple(p))
        oracle(p) = XCSP3.satisfies_counting(rule, Dict(zip(names, word(p))))
        return (;
            n, alphabet, keys, closed, variable, occurs, domains, positions, word, oracle)
    end

    function quadratic(data, correct)
        closed = correct && data.closed
        occurs = correct ? data.occurs : (0, 0)
        source_count = length(data.domains)
        interval_groups = [spec for spec in occurs if spec isa AbstractRange]
        domains = (data.domains..., interval_groups...)
        allowed = [x in data.keys && y in data.keys
                   for x in data.alphabet, y in data.alphabet]
        tables = closed ? [(; scope = (i, i), allowed) for i in 1:(data.n)] : []
        layout = QC.binary_tables_qubo(map(length, domains), tables)
        matrix = BigInt.(layout.matrix)
        offset = big(layout.offset)
        auxiliary = source_count
        for (j, key) in enumerate(data.keys)
            coefficients = zeros(BigInt, size(matrix, 1))
            for i in 1:(data.n), (position, value) in enumerate(data.alphabet)
                coefficients[layout.variables[i][position]] = Int(value == key)
            end
            target = 0
            if data.variable && correct
                i = data.n + j
                coefficients[layout.variables[i]] .= -collect(domains[i])
            elseif occurs[j] isa AbstractRange
                auxiliary += 1
                coefficients[layout.variables[auxiliary]] .= -collect(domains[auxiliary])
            else
                target = occurs[j]
            end
            offset = QC._place_square!(matrix, offset, coefficients, big(target))
        end
        return (; matrix, offset, variables = layout.variables[1:source_count])
    end

    function bridge(data, correct)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3CardinalityBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, length(data.domains))
        closed = correct && data.closed
        occurs = correct ? data.occurs : (0, 0)
        dynamic = data.variable && correct
        operand = dynamic ? XCSP3CPE.XCSP3Variables(length(data.keys)) :
                  XCSP3CPE.XCSP3Constants(collect(occurs))
        set = XCSP3CPE.XCSP3Cardinality(
            data.n; values = XCSP3CPE.XCSP3Constants(collect(data.keys)),
            occurs = operand, closed)
        MOI.add_constraint(optimizer,
            MOI.VectorOfVariables(dynamic ? variables : variables[1:(data.n)]), set)
        affine = MOI.ScalarAffineFunction{Int}
        count_indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{
                MOI.VectorAffineFunction{Int}, CPE.Count{MOI.EqualTo{Int}}}())
        domain_indices = MOI.get(
            backend, MOI.ListOfConstraintIndices{affine, CPE.Domain{Int}}())
        bound_indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VariableIndex, MOI.Interval{Int}}())
        @test length(count_indices) == length(data.keys)
        @test length(domain_indices) == (closed ? data.n : 0)
        @test length(bound_indices) == count(spec -> spec isa AbstractRange, occurs)
        @test MOI.get(backend, MOI.NumberOfVariables()) ==
              length(variables) + length(bound_indices)
        return p -> any(Iterators.product(fill(
            0:(data.n), length(bound_indices))...)) do auxiliary
            values = Dict(zip(variables, data.word(p)))
            for (bound, value) in zip(bound_indices, auxiliary)
                variable = MOI.get(backend, MOI.ConstraintFunction(), bound)
                set = MOI.get(backend, MOI.ConstraintSet(), bound)
                set.lower <= value <= set.upper || return false
                values[variable] = value
            end
            lookup(v) = values[v]
            for row in domain_indices
                f = MOI.get(backend, MOI.ConstraintFunction(), row)
                set = MOI.get(backend, MOI.ConstraintSet(), row)
                MOI.Utilities.eval_variables(lookup, f) in set.values || return false
            end
            all(count_indices) do row
                f = MOI.get(backend, MOI.ConstraintFunction(), row)
                set = MOI.get(backend, MOI.ConstraintSet(), row)
                output = MOI.Utilities.eval_variables(lookup, f)
                first(output) == count(==(set.set.value), Iterators.drop(output, 1))
            end
        end
    end

    for variant in (:open, :closed, :variable_occurrences, :interval_occurrences)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:cardinality, variant).core_section !== nothing
            for heldout in (false, true)
                data = fixture(variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                q = quadratic(data, true)
                b = bridge(data, true)
                candidates = heldout ? [q] : [quadratic(data, false), q]
                result = learn_qubo_composition(candidates, data.positions, data.oracle;
                    max_auxiliary_bits = 4, stop_at_first = true)
                @test result.candidate === q
                @test all(p -> b(p) == data.oracle(p), data.positions)
                if !heldout
                    wrong = bridge(data, false)
                    result = learn_composition(
                        identity, (_, _, remaining) -> first(remaining),
                        (candidate, p) -> candidate(p), Returns(0), data.oracle,
                        [wrong, b], data.positions; stop_at_first = true)
                    @test result.candidate === b
                end
            end
        end
    end
end

@testitem "Core nValues in QUBO and projected table bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function fixture(variant, heldout)
        n = heldout ? 3 : 2
        viewed = variant === :integer_views
        view_value = viewed ? abs : identity
        excluded = variant === :integer_except ? (heldout ? (3,) : (0,)) : ()
        alphabet = viewed ? (heldout ? (-3, 2, 3) : (-2, 1, 2)) :
                   variant === :integer_except ? (heldout ? (1, 2, 3) : (0, 1, 2)) :
                   heldout ? (-2, 3) : (0, 1)
        names = ["x$i" for i in 1:n]
        list = viewed ? ["abs($name)" for name in names] : names
        except = isempty(excluded) ? "" : "<except>$(only(excluded))</except>"
        target = heldout ? 1 : 2
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><nValues><list>$(join(list, ' '))</list>$except
            <condition>(eq,$target)</condition></nValues></constraints>
            """))
        values = sort!(unique([view_value(x) for x in alphabet if view_value(x) ∉ excluded]))
        positions = vec([collect(p)
                         for p in Iterators.product(fill(eachindex(alphabet), n)...)])
        word(p) = map(i -> alphabet[i], p)
        oracle(p) = XCSP3.satisfies_counting(rule, Dict(zip(names, word(p))))
        return (; n, alphabet, view_value, target, values, positions, word, oracle)
    end

    # Zero means absent. A positive index selects one occurrence of the value.
    function factors(data)
        return [(; scope = (i, data.n + j),
                    allowed = [witness == 0 ? data.view_value(x) != value :
                               witness == i ? data.view_value(x) == value : true
                               for x in data.alphabet, witness in 0:(data.n)])
                for i in 1:(data.n) for (j, value) in enumerate(data.values)]
    end

    function quadratic(data, tables, target)
        sizes = [fill(length(data.alphabet), data.n); fill(data.n + 1, length(data.values))]
        encoded = QC.binary_tables_qubo(sizes, tables)
        coefficients = [zeros(Int, data.n * length(data.alphabet));
                        [Int(witness != 0) for _ in data.values for witness in 0:(data.n)]]
        matrix = BigInt.(encoded.matrix)
        offset = QC._place_square!(
            matrix, big(encoded.offset), BigInt.(coefficients), big(target))
        return (; matrix, offset, variables = encoded.variables[1:(data.n)])
    end

    function bridge(data, tables, target)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        k = length(data.values)
        variables = MOI.add_variables(optimizer, data.n + 2k)
        source = MOI.VectorOfVariables(variables)
        for (; scope, allowed) in tables
            tuples = [(data.alphabet[a], w - 1)
                      for a in axes(allowed, 1), w in axes(allowed, 2)
                      if allowed[a, w]]
            set = XCSP3CPE.XCSP3Extension(
                length(variables); list = XCSP3CPE.XCSP3Positions(collect(scope)), tuples)
            MOI.add_constraint(optimizer, source, set)
        end
        indicators = variables[(data.n + k + 1):end]
        for j in 1:k
            list = XCSP3CPE.XCSP3Positions([data.n + j, data.n + k + j])
            tuples = [(w, Int(w != 0)) for w in 0:(data.n)]
            MOI.add_constraint(
                optimizer, source, XCSP3CPE.XCSP3Extension(length(variables); list, tuples))
        end
        terms = [MOI.ScalarAffineTerm(1, variable) for variable in indicators]
        index = MOI.add_constraint(
            optimizer, MOI.ScalarAffineFunction(terms, 0), MOI.EqualTo(target))
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) == length(tables) + k
        return p -> any(Iterators.product(
            fill(0:(data.n), k)..., fill(0:1, k)...)) do auxiliaries
            values = (data.word(p)..., auxiliaries...)
            lookup(v) = values[v.value]
            f = MOI.get(backend, MOI.ConstraintFunction(), index)
            set = MOI.get(backend, MOI.ConstraintSet(), index)
            MOI.Utilities.eval_variables(lookup, f) == set.value || return false
            all(indices) do child
                f = MOI.get(backend, MOI.ConstraintFunction(), child)
                rows = MOI.get(backend, MOI.ConstraintSet(), child).table
                row = MOI.Utilities.eval_variables(lookup, f)
                any(==(row), eachrow(rows))
            end
        end
    end

    for variant in (:integer_list, :integer_except, :integer_views)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:nvalues, variant).core_section !== nothing
            for heldout in (false, true)
                data = fixture(variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                tables = factors(data)
                q = quadratic(data, tables, data.target)
                b = bridge(data, tables, data.target)
                decoy = 3 - data.target
                candidates = heldout ? [q] : [quadratic(data, tables, decoy), q]
                result = learn_qubo_composition(candidates, data.positions, data.oracle;
                    max_auxiliary_bits = 8, stop_at_first = true)
                @test result.candidate === q
                @test all(p -> b(p) == data.oracle(p), data.positions)
                if !heldout
                    wrong = bridge(data, tables, decoy)
                    result = learn_composition(
                        identity, (_, _, remaining) -> first(remaining),
                        (candidate, p) -> candidate(p), Returns(0), data.oracle,
                        [wrong, b], data.positions; stop_at_first = true)
                    @test result.candidate === b
                end
            end
        end
    end
end

@testitem "Core sums and counts of local terms in QUBO and bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function sum_fixture(variant, heldout)
        n = heldout ? 3 : 2
        unary = variant === :scope_views
        abs_coeff = variant === :coefficient_views
        x_domain = unary ? (-1, 2) : heldout ? (2, 3) : (1, 2)
        c_domain = abs_coeff ? (heldout ? (-4, -6) : (-3, -5)) :
                   heldout ? (4, 6) : (3, 5)
        domains = unary ? ntuple(_ -> x_domain, n) :
                  (ntuple(_ -> x_domain, n)..., ntuple(_ -> c_domain, n)...)
        threshold = heldout ? 1 : 0
        target = unary ? n - 1 : heldout ? 28 : 8
        names = ["x$i" for i in eachindex(domains)]
        list = unary ? ["gt($name,$threshold)" for name in names] : names[1:n]
        coefficients = abs_coeff ? ["abs($name)" for name in names[(n + 1):end]] :
                       names[(n + 1):end]
        coeffs = unary ? "" : "<coeffs>$(join(coefficients, ' '))</coeffs>"
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><sum><list>$(join(list, ' '))</list>$coeffs
            <condition>(eq,$target)</condition></sum></constraints>
            """))
        scopes = [unary ? (i,) : (i, n + i) for i in 1:n]
        function term(values)
            unary && return Int(only(values) > threshold)
            x, coefficient = values
            return x * (abs_coeff ? abs(coefficient) : coefficient)
        end
        return term_fixture(domains, names, scopes, term, target, rule, XCSP3.satisfies_sum)
    end

    function count_fixture(variant, heldout)
        n = heldout ? 3 : 2
        variable = variant === :variable_values
        viewed = variant === :integer_views
        x_domain = heldout ? (-2, 3) : viewed ? (-1, 2) : (0, 1)
        constants = viewed ? (heldout ? (0, 2) : (1, 3)) :
                    heldout ? (3, 4) : (0, 2)
        operands = heldout ? ((-2, 4), (3,)) : ((0, 1), (2,))
        domains = variable ? (ntuple(_ -> x_domain, n)..., operands...) :
                  ntuple(_ -> x_domain, n)
        names = ["x$i" for i in eachindex(domains)]
        list = viewed ? ["abs($name)" for name in names[1:n]] : names[1:n]
        values = variable ? names[(n + 1):end] : constants
        target = n - 1
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><count><list>$(join(list, ' '))</list>
            <values>$(join(values, ' '))</values><condition>(eq,$target)</condition>
            </count></constraints>
            """))
        scopes = [variable ? (i, n + 1, n + 2) : (i,) for i in 1:n]
        function term(values)
            x = viewed ? abs(first(values)) : first(values)
            return Int(x in (variable ? Base.tail(values) : constants))
        end
        return term_fixture(
            domains, names, scopes, term, target, rule, XCSP3.satisfies_counting)
    end

    function term_fixture(domains, names, scopes, term, target, rule, satisfies)
        positions = vec([collect(p) for p in Iterators.product(map(eachindex, domains)...)])
        word(p) = map((domain, i) -> domain[i], domains, Tuple(p))
        oracle(p) = satisfies(rule, Dict(zip(names, word(p))))
        tables = [collect((values..., term(values))
                  for values in Iterators.product(
                      map(i -> domains[i], scope)...)) for scope in scopes]
        values = [sort!(unique(last.(vec(table)))) for table in tables]
        return (; domains, positions, word, oracle, target, scopes, tables, values)
    end

    function quadratic(data, target)
        source_count = length(data.domains)
        factors = NamedTuple[]
        for (i, (scope, tuples)) in enumerate(zip(data.scopes, data.tables))
            for (column, index) in enumerate(scope)
                allowed = [row[column] == x
                           for x in data.domains[index], row in vec(tuples)]
                push!(factors, (; scope = (index, source_count + i), allowed))
            end
        end
        sizes = (map(length, data.domains)..., length.(data.tables)...)
        terms = QC.binary_tables_qubo(sizes, factors)
        coefficients = [zeros(Int, sum(length, data.domains));
                        [last(row) for table in data.tables for row in table]]
        matrix = BigInt.(terms.matrix)
        offset = QC._place_square!(
            matrix, big(terms.offset), BigInt.(coefficients), big(target))
        return (; matrix, offset, variables = terms.variables[1:source_count])
    end

    function bridge(data, target)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        n = length(data.domains)
        variables = MOI.add_variables(optimizer, n + length(data.values))
        source = MOI.VectorOfVariables(variables)
        for (i, (scope, tuples)) in enumerate(zip(data.scopes, data.tables))
            list = XCSP3CPE.XCSP3Positions([scope..., n + i])
            set = XCSP3CPE.XCSP3Extension(length(variables); list, tuples = vec(tuples))
            MOI.add_constraint(optimizer, source, set)
        end
        terms = [MOI.ScalarAffineTerm(1, variable) for variable in variables[(n + 1):end]]
        sum_index = MOI.add_constraint(
            optimizer, MOI.ScalarAffineFunction(terms, 0), MOI.EqualTo(target))
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) == length(data.scopes)
        @test MOI.get(backend, MOI.NumberOfVariables()) == length(variables)
        return p -> any(Iterators.product(data.values...)) do terms
            values = (data.word(p)..., terms...)
            lookup(v) = values[v.value]
            f = MOI.get(backend, MOI.ConstraintFunction(), sum_index)
            set = MOI.get(backend, MOI.ConstraintSet(), sum_index)
            MOI.Utilities.eval_variables(lookup, f) == set.value || return false
            return all(indices) do index
                f = MOI.get(backend, MOI.ConstraintFunction(), index)
                table = MOI.get(backend, MOI.ConstraintSet(), index).table
                row = MOI.Utilities.eval_variables(lookup, f)
                any(==(row), eachrow(table))
            end
        end
    end

    families = (
        (:sum, sum_fixture, (:variable_coefficients, :scope_views, :coefficient_views)),
        (:count, count_fixture, (:constant_values, :variable_values, :integer_views)))
    for (family, fixture, variants) in families, variant in variants
        @testset "$family $variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            for heldout in (false, true)
                data = fixture(variant, heldout)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                q = quadratic(data, data.target)
                b = bridge(data, data.target)
                candidates = heldout ? [q] : [quadratic(data, data.target + 1), q]
                result = learn_qubo_composition(candidates, data.positions, data.oracle;
                    max_auxiliary_bits = 12, stop_at_first = true)
                @test result.candidate === q
                @test all(p -> b(p) == data.oracle(p), data.positions)
                if !heldout
                    wrong = bridge(data, data.target + 1)
                    result = learn_composition(
                        identity, (_, _, remaining) -> first(remaining),
                        (candidate, p) -> candidate(p), Returns(0), data.oracle,
                        [wrong, b], data.positions; stop_at_first = true)
                    @test result.candidate === b
                end
            end
        end
    end
end

@testitem "Core constant-coefficient sums in QUBO and affine bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    cases = (
        (:unit_coefficients, (1, 1, 1), (1, 1, 1, 1), 1:1, -1:-1),
        (:integer_coefficients, (2, -1, 3), (-2, 1, 3, 4), 2:2, 1:1),
        (:repeated_coefficients, (-2, -2, -2), (-3, -3, -3, -3), 2:2, 3:3),
        (:interval_condition, (1, -2, 3), (-1, 3, 1, 2), -1:2, 0:2)
    )

    function quadratic(domains, weights, targets)
        # Bind the target through a one-hot group and project that group out.
        program = (; weight_slot = 1, target_slot = nothing)
        encoded = QC.materialize_atomic_qubo(
            program, (domains..., targets), ((weights..., -1),))
        return (;
            encoded.matrix, encoded.offset, variables = encoded.variables[1:(end - 1)])
    end

    function affine_bridge(weights, targets)
        backend = MOI.Utilities.Model{Int}()
        variables = MOI.add_variables(backend, length(weights))
        terms = [MOI.ScalarAffineTerm(weight, variable)
                 for (weight, variable) in zip(weights, variables)]
        source = MOI.Utilities.vectorize([
            MOI.ScalarAffineFunction(terms, 0), MOI.ScalarAffineFunction(
                MOI.ScalarAffineTerm{Int}[], 0)])
        bridges = Base.get_extension(ConstraintLearning, :ConstraintLearningMOIExt)
        left, right = bridges.AffineOperand{Int}(1), bridges.AffineOperand{Int}(2)
        relations = length(targets) == 1 ? (MOI.EqualTo(only(targets)),) :
                    (MOI.GreaterThan(first(targets)), MOI.LessThan(last(targets)))
        candidate = bridges.AffineComposition(2,
            [bridges.AffineAtom(left, right, relation) for relation in relations])
        rows = bridges.composition_constraints(candidate, source)
        indices = [MOI.add_constraint(backend, f, set) for (f, set) in rows]
        @test length(indices) == length(relations)
        @test MOI.get(backend, MOI.NumberOfVariables()) == length(weights)
        return values -> all(indices) do index
            f = MOI.get(backend, MOI.ConstraintFunction(), index)
            set = MOI.get(backend, MOI.ConstraintSet(), index)
            value = MOI.Utilities.eval_variables(v -> values[v.value], f)
            return set isa MOI.EqualTo ? value == set.value :
                   set isa MOI.GreaterThan ? value >= set.lower : value <= set.upper
        end
    end

    for (variant, train_w, heldout_w, train_targets, heldout_targets) in cases
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:sum, variant).core_section !== nothing
            for (weights, targets, alphabet, training) in (
                (train_w, train_targets, -1:1, true), (
                    heldout_w, heldout_targets, -2:2, false))
                names = ["x$i" for i in eachindex(weights)]
                coeffs = variant === :unit_coefficients ? "" :
                         variant === :repeated_coefficients ?
                         "<coeffs>$(first(weights))x$(length(weights))</coeffs>" :
                         "<coeffs>$(join(weights, ' '))</coeffs>"
                condition = length(targets) == 1 ? "(eq,$(only(targets)))" :
                            "(in,$(first(targets))..$(last(targets)))"
                rule = only(XCSP3.parse_core_constraints("""
                    <constraints><sum><list>$(join(names, ' '))</list>$coeffs
                    <condition>$condition</condition></sum></constraints>
                    """))
                domains = map(_ -> alphabet, weights)
                rows = vec([collect(p)
                            for p in Iterators.product(map(eachindex, domains)...)])
                word(p) = [alphabet[i] for i in p]
                oracle(p) = XCSP3.satisfies_sum(rule, Dict(zip(names, word(p))))
                @test any(oracle, rows) && !all(oracle, rows)
                q = quadratic(domains, weights, targets)
                bridge = affine_bridge(weights, targets)
                decoy = (last(targets) + 1):(last(targets) + 1)
                candidates = training ? [quadratic(domains, weights, decoy), q] : [q]
                chosen = learn_qubo_composition(candidates, rows, oracle;
                    max_auxiliary_bits = 4, stop_at_first = true)
                @test chosen.candidate === q
                @test all(bridge(word(p)) == oracle(p) for p in rows)
                if training
                    selected = learn_composition(
                        identity, (_, _, remaining) -> first(remaining),
                        (b, p) -> b(word(p)), Returns(0), oracle,
                        [affine_bridge(weights, decoy), bridge], rows; stop_at_first = true)
                    @test selected.candidate === bridge
                end
            end
        end
    end
end

@testitem "Core ordered lengths in QUBO and affine bridge rows" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function fixture(variable, reserved)
        starts = reserved ? ((-1, 0), (0, 1), (1, 3), (2, 6)) : ((0, 2), (1, 3), (2, 4))
        n = length(starts)
        lengths = reserved ? (1, 0, 2) : (1, 1)
        domains = variable ? (starts..., fill((0, 1), n - 1)...) : starts
        names = ["x$i" for i in eachindex(domains)]
        lengths_xml = variable ? names[(n + 1):end] : lengths
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><ordered><list>$(join(names[1:n], ' '))</list>
            <lengths>$(join(lengths_xml, ' '))</lengths><operator>$(reserved ? "lt" : "le")</operator>
            </ordered></constraints>
            """))
        positions = vec([collect(p) for p in Iterators.product(map(eachindex, domains)...)])
        word(p) = [domain[i] for (domain, i) in zip(domains, p)]
        oracle(p) = XCSP3.satisfies_comparison(rule, Dict(zip(names, word(p))))
        return (; domains, n, lengths, variable, positions,
            word, oracle, bound = reserved ? -1 : 0)
    end

    function clauses(data, sign)
        return [(; scope = data.variable ? (i, i + 1, data.n + i) : (i, i + 1),
                    shift = data.variable ? 0 : sign * data.lengths[i], sign)
                for i in 1:(data.n - 1)]
    end

    function quadratic(data, sign)
        factors = map(clauses(data, sign)) do (; scope, shift, sign)
            candidate_domains = map(i -> data.domains[i], scope)
            conflicts = Tuple[]
            for p in Iterators.product(map(eachindex, candidate_domains)...)
                values = map((d, i) -> d[i], candidate_domains, p)
                difference = values[1] - values[2] + shift
                length(values) == 3 && (difference += sign * values[3])
                difference > data.bound && push!(conflicts, p)
            end
            return (; scope, conflicts)
        end
        return QC.forbidden_tables_qubo(
            map(length, data.domains), factors; max_auxiliary_bits = 12)
    end

    function affine_bridge(data, sign)
        backend = MOI.Utilities.Model{Int}()
        variables = MOI.add_variables(backend, length(data.domains))
        bridges = Base.get_extension(ConstraintLearning, :ConstraintLearningMOIExt)
        relation = MOI.LessThan(data.bound)
        comparison = bridges.AffineComposition(2,
            [bridges.AffineAtom(bridges.AffineOperand{Int}(1),
                bridges.AffineOperand{Int}(2), relation)])
        for (; scope, shift, sign) in clauses(data, sign)
            left = MOI.ScalarAffineTerm{Int}[MOI.ScalarAffineTerm(1, variables[scope[1]])]
            length(scope) == 3 &&
                push!(left, MOI.ScalarAffineTerm(sign, variables[scope[3]]))
            right = [MOI.ScalarAffineTerm(1, variables[scope[2]])]
            projected = MOI.Utilities.vectorize([
                MOI.ScalarAffineFunction(left, shift), MOI.ScalarAffineFunction(right, 0)])
            for (f, set) in bridges.composition_constraints(comparison, projected)
                MOI.add_constraint(backend, f, set)
            end
        end
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.ScalarAffineFunction{Int}, MOI.LessThan{Int}}())
        @test length(indices) == data.n - 1
        @test MOI.get(backend, MOI.NumberOfVariables()) == length(data.domains)
        return p -> begin
            values = data.word(p)
            all(indices) do index
                f = MOI.get(backend, MOI.ConstraintFunction(), index)
                set = MOI.get(backend, MOI.ConstraintSet(), index)
                MOI.Utilities.eval_variables(v -> values[v.value], f) <= set.upper
            end
        end
    end

    for (variable, variant) in ((false, :integer_lengths), (true, :variable_lengths))
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:ordered, variant).core_section !== nothing
            for reserved in (false, true)
                data = fixture(variable, reserved)
                @test any(data.oracle, data.positions) && !all(data.oracle, data.positions)
                q = quadratic(data, 1)
                b = affine_bridge(data, 1)
                q_candidates = reserved ? [q] : [quadratic(data, -1), q]
                selected = learn_qubo_composition(
                    q_candidates, data.positions, data.oracle;
                    max_auxiliary_bits = 12, stop_at_first = true)
                @test selected.candidate === q
                @test selected.completed_evaluations >= 1
                @test all(b(p) == data.oracle(p) for p in data.positions)
                if !reserved
                    wrong = affine_bridge(data, -1)
                    bridge = learn_composition(
                        identity, (_, _, remaining) -> first(remaining),
                        (candidate, p) -> candidate(p), Returns(0), data.oracle,
                        [wrong, b], data.positions; stop_at_first = true)
                    @test bridge.candidate === b
                end
            end
        end
    end
end

@testitem "Core pair comparisons with views and exceptions in QUBO and bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function fixture(tag, variant, reserved)
        alphabet = reserved ? (-3:1) : (-1:2)
        n = reserved ? 4 : 3
        names = ["x$i" for i in 1:n]
        viewed = variant === :integer_views
        excluded = viewed ? () : (reserved ? (-1,) : (0,))
        inputs = viewed ? ["abs($name)" for name in names] : names
        except = isempty(excluded) ? "" : "<except>$(only(excluded))</except>"
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><$tag><list>$(join(inputs, ' '))</list>$except</$tag></constraints>"))
        rows = vec([collect(p) for p in Iterators.product(fill(eachindex(alphabet), n)...)])
        word(p) = [alphabet[i] for i in p]
        oracle(p) = XCSP3.satisfies_comparison(rule, Dict(zip(names, word(p))))
        return (; alphabet, n, rows, word, oracle, viewed, excluded)
    end

    function pair_factors(fixture, compare, use_parameters)
        (; alphabet, n, viewed, excluded) = fixture
        view = use_parameters && viewed ? abs : identity
        skip(value) = use_parameters && value in excluded
        allowed = [skip(a) || skip(b) || compare(view(a), view(b))
                   for a in alphabet, b in alphabet]
        return [(; scope = (i, j), allowed) for j in 2:n for i in 1:(j - 1)]
    end

    function projected_bridge(fixture, factors)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3TableBridge{Int}}(backend)
        variables = MOI.add_variables(optimizer, fixture.n)
        source = MOI.VectorOfVariables(variables)
        for (; scope, allowed) in factors
            tuples = [(fixture.alphabet[i], fixture.alphabet[j])
                      for i in axes(allowed, 1) for j in axes(allowed, 2) if allowed[i, j]]
            table = XCSP3CPE.XCSP3Extension(
                fixture.n; list = XCSP3CPE.XCSP3Positions(collect(scope)), tuples)
            MOI.add_constraint(optimizer, source, table)
        end
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.VectorOfVariables, MOI.Table{Int}}())
        @test length(indices) == length(factors)
        @test MOI.get(backend, MOI.NumberOfVariables()) == fixture.n
        return p -> begin
            assignment = Dict(zip(variables, fixture.word(p)))
            all(indices) do index
                f = MOI.get(backend, MOI.ConstraintFunction(), index)
                table = MOI.get(backend, MOI.ConstraintSet(), index).table
                values = MOI.Utilities.eval_variables(v -> assignment[v], f)
                any(row -> row == values, eachrow(table))
            end
        end
    end

    for (family, tag, compare) in ((:all_equal, "allEqual", (==)),
            (:all_different, "allDifferent", (!=))),
        variant in (:integer_views, :integer_except)

        @testset "$family $variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            for reserved in (false, true)
                data = fixture(tag, variant, reserved)
                @test any(data.oracle, data.rows) && !all(data.oracle, data.rows)
                sizes = fill(length(data.alphabet), data.n)
                factors = pair_factors(data, compare, true)
                qubo = QC.binary_tables_qubo(sizes, factors)
                accepts_bridge = projected_bridge(data, factors)
                @test size(qubo.matrix, 1) == sum(sizes)
                if !reserved
                    raw = pair_factors(data, compare, false)
                    q = learn_qubo_composition([QC.binary_tables_qubo(sizes, raw), qubo],
                        data.rows, data.oracle; max_auxiliary_bits = 0, stop_at_first = true)
                    @test q.candidate === qubo
                    b = learn_composition(identity, (_, _, remaining) -> first(remaining),
                        (candidate, p) -> candidate(p), Returns(0), data.oracle,
                        [projected_bridge(data, raw), accepts_bridge], data.rows; stop_at_first = true)
                    @test b.candidate === accepts_bridge
                end
                bits = zeros(Int, size(qubo.matrix, 1))
                for p in data.rows
                    fill!(bits, 0)
                    for (domain, position) in zip(qubo.variables, p)
                        bits[domain[position]] = 1
                    end
                    energy = sum(bits .* (qubo.matrix * bits)) + qubo.offset
                    expected = data.oracle(p)
                    @test energy >= 0
                    @test iszero(energy) == expected
                    @test accepts_bridge(p) == expected
                end
            end
        end
    end
end

@testitem "Core positional comparisons in QUBO and projected MOI bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    cases = (
        (:all_equal, :integer_list, "allEqual", XCSP3CPE.XCSP3AllEqual,
            XCSP3CPE.XCSP3AllEqualBridge{Int}, CPE.AllEqual, (==)),
        (:all_different, :integer_list, "allDifferent", XCSP3CPE.XCSP3AllDifferentLists,
            XCSP3CPE.XCSP3AllDifferentBridge{Int}, MOI.AllDifferent, (!=)),
        (:all_different_matrix, :integer_matrix,
            "allDifferent", XCSP3CPE.XCSP3AllDifferentLists,
            XCSP3CPE.XCSP3AllDifferentBridge{Int}, MOI.AllDifferent, (!=))
    )

    function setup(tag, matrix, reserved)
        grid = reserved ? [4 1 5; 2 6 3] : [2 3; 4 1]
        n = matrix ? length(grid) : (reserved ? 4 : 3)
        names = ["x$i" for i in 1:n]
        scope = if matrix
            rows = ["($(join(names[row], ',')))" for row in eachrow(grid)]
            "<matrix>$(join(rows))</matrix>"
        else
            "<list>$(join(names, ' '))</list>"
        end
        rule = only(XCSP3.parse_core_constraints("<constraints><$tag>$scope</$tag></constraints>"))
        alphabet = reserved ? (-1:2) : (0:2)
        positions = vec([collect(p)
                         for p in Iterators.product(fill(eachindex(alphabet), n)...)])
        word(p) = [alphabet[i] for i in p]
        oracle(p) = XCSP3.satisfies_comparison(rule, Dict(zip(names, word(p))))
        return (; grid, n, alphabet, positions, word, oracle)
    end

    function pair_qubo(fixture, matrix, compare, full_axes)
        (; grid, n, alphabet) = fixture
        groups = matrix ?
                 (full_axes ? [collect.(eachrow(grid)); collect.(eachcol(grid))] :
                  collect.(eachrow(grid))) : [collect(1:n)]
        allowed = [compare(a, b) for a in alphabet, b in alphabet]
        tables = [(; scope = (group[i], group[j]), allowed)
                  for group in groups for j in eachindex(group) for i in 1:(j - 1)]
        return QC.binary_tables_qubo(fill(length(alphabet), n), tables)
    end

    function bridge(fixture, matrix, make_set, bridge_type, leaf, compare)
        (; grid, n) = fixture
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        optimizer = MOI.Bridges.Constraint.SingleBridgeOptimizer{bridge_type}(backend)
        variables = MOI.add_variables(optimizer, n)
        set = matrix ? make_set(n; matrix = XCSP3CPE.XCSP3Positions(grid)) :
              make_set(n; list = XCSP3CPE.XCSP3Positions(collect(1:n)))
        MOI.add_constraint(optimizer, MOI.VectorOfVariables(variables), set)
        indices = MOI.get(
            backend, MOI.ListOfConstraintIndices{MOI.VectorOfVariables, leaf}())
        @test length(indices) == (matrix ? sum(size(grid)) : 1)
        @test MOI.get(backend, MOI.NumberOfVariables()) == n
        function accepts(p)
            assignment = Dict(zip(variables, fixture.word(p)))
            return all(indices) do index
                f = MOI.get(backend, MOI.ConstraintFunction(), index)
                values = MOI.Utilities.eval_variables(v -> assignment[v], f)
                all(compare(values[i], values[j]) for j in eachindex(values)
                for i in 1:(j - 1))
            end
        end
        return accepts
    end

    for (family, variant, tag, make_set, bridge_type, leaf, compare) in cases
        @testset "$family" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            matrix = variant === :integer_matrix
            training = setup(tag, matrix, false)
            correct = pair_qubo(training, matrix, compare, true)
            wrong = matrix ? pair_qubo(training, matrix, compare, false) :
                    pair_qubo(training, false, (a, b) -> !compare(a, b), true)
            @test any(training.oracle, training.positions) &&
                  !all(training.oracle, training.positions)
            chosen = learn_qubo_composition(
                [wrong, correct], training.positions, training.oracle;
                max_auxiliary_bits = 0, stop_at_first = true)
            @test chosen.candidate === correct
            for fixture in (training, setup(tag, matrix, true))
                @test any(fixture.oracle, fixture.positions) &&
                      !all(fixture.oracle, fixture.positions)
                candidate = pair_qubo(fixture, matrix, compare, true)
                accepts_bridge = bridge(
                    fixture, matrix, make_set, bridge_type, leaf, compare)
                @test size(candidate.matrix, 1) == fixture.n * length(fixture.alphabet)
                bits = zeros(Int, size(candidate.matrix, 1))
                for p in fixture.positions
                    fill!(bits, 0)
                    for (domain, position) in zip(candidate.variables, p)
                        bits[domain[position]] = 1
                    end
                    energy = sum(bits .* (candidate.matrix * bits)) + candidate.offset
                    expected = fixture.oracle(p)
                    @test energy >= 0
                    @test iszero(energy) == expected
                    @test accepts_bridge(p) == expected
                end
            end
        end
    end
end

@testitem "Core instantiation witnesses in QUBO and projected MOI bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    cases = (
        (:integer, (0, 1), (1, 0, 2), "0 1", "1 0 2", ""),
        (:compact_integer_values, (0, 0, 1), (1, 1, 1, 2), "0x2 1", "1x3 2", ""),
        (:posted_integer_solution, (0, nothing, 1), (1, nothing, 1, 2),
            "0 * 1", "1 * 1 2", " type=\"solution\"")
    )

    function witnesses(targets, alphabet)
        n = length(targets)
        fixed = findall(!isnothing, collect(targets))
        values = Int[targets[i] for i in fixed]
        tables = [(; scope = (i, i),
                      allowed = [a == target && b == target
                                 for a in alphabet, b in alphabet])
                  for (i, target) in zip(fixed, values)]
        qubo = QC.binary_tables_qubo(fill(length(alphabet), n), tables)

        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        model = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3InstantiationBridge{Int}}(backend)
        variables = MOI.add_variables(model, n)
        set = XCSP3CPE.XCSP3Instantiation(n; list = XCSP3CPE.XCSP3Positions(fixed), values)
        MOI.add_constraint(model, MOI.VectorOfVariables(variables), set)
        indices = MOI.get(backend,
            MOI.ListOfConstraintIndices{MOI.ScalarAffineFunction{Int}, MOI.EqualTo{Int}}())
        @test length(indices) == length(fixed)
        @test MOI.get(backend, MOI.NumberOfVariables()) == n
        @test size(qubo.matrix, 1) == n * length(alphabet)
        function bridge_accepts(positions)
            assignment = Dict(zip(variables, [alphabet[k] for k in positions]))
            return all(indices) do index
                f = MOI.get(backend, MOI.ConstraintFunction(), index)
                s = MOI.get(backend, MOI.ConstraintSet(), index)
                MOI.Utilities.eval_variables(v -> assignment[v], f) == s.value
            end
        end
        return (; qubo, bridge_accepts)
    end

    for (variant, train, reserved, spelling, heldout_spelling, attribute) in cases
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:instantiation, variant).core_section !== nothing
            for (targets, xml_values, alphabet, training) in (
                (train, spelling, 0:1, true), (reserved, heldout_spelling, 0:2, false))
                names = ["x$i" for i in eachindex(targets)]
                rule = only(XCSP3.parse_core_constraints("""
                    <constraints><instantiation$attribute><list>$(join(names, ' '))</list>
                    <values>$xml_values</values></instantiation></constraints>
                    """))
                function oracle(p)
                    XCSP3.satisfies_instantiation(rule,
                        Dict(zip(names, [alphabet[i] for i in p])))
                end
                positions = vec([collect(p)
                                 for p in Iterators.product(
                    fill(eachindex(alphabet), length(targets))...)])
                @test any(oracle, positions) && !all(oracle, positions)
                candidate = witnesses(targets, alphabet)
                if training
                    wrong = witnesses(
                        Base.setindex(targets, 1 - first(targets), 1), alphabet)
                    q = learn_qubo_composition(
                        [wrong.qubo, candidate.qubo], positions, oracle;
                        max_auxiliary_bits = 0, stop_at_first = true)
                    @test q.candidate === candidate.qubo
                    b = learn_composition(identity, (_, _, remaining) -> first(remaining),
                        (proposal, p) -> proposal.bridge_accepts(p), Returns(0), oracle,
                        [wrong, candidate], positions; stop_at_first = true)
                    @test b.candidate === candidate
                end
                for p in positions
                    bits = zeros(Int, size(candidate.qubo.matrix, 1))
                    for (domain, position) in zip(candidate.qubo.variables, p)
                        bits[domain[position]] = 1
                    end
                    energy = sum(bits .* (candidate.qubo.matrix * bits)) +
                             candidate.qubo.offset
                    @test energy >= 0
                    @test iszero(energy) == oracle(p)
                    @test candidate.bridge_accepts(p) == oracle(p)
                end
            end
        end
    end
end

@testitem "Core extension witnesses in QUBO and projected MOI bridges" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    function bridge(rows, n, positive)
        backend = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Int}())
        model = MOI.Bridges.Constraint.SingleBridgeOptimizer{XCSP3CPE.XCSP3ShortTableBridge{Int}}(backend)
        source = MOI.add_variables(model, n)
        tuples = Tuple{Vararg{Union{Int, XCSP3CPE.XCSP3Star}}}[
                                                               map(
                                                                   value -> isnothing(value) ?
                                                                            XCSP3CPE.XCSP3Star() :
                                                                            value,
                                                                   row) for row in rows]
        set = XCSP3CPE.XCSP3Extension(
            n; list = XCSP3CPE.XCSP3Positions(collect(1:n)), tuples, positive)
        MOI.add_constraint(model, MOI.VectorOfVariables(source), set)
        auxiliaries = setdiff(MOI.get(backend, MOI.ListOfVariableIndices()), source)
        constraints = [(MOI.get(backend, MOI.ConstraintFunction(), index),
                           MOI.get(backend, MOI.ConstraintSet(), index))
                       for (F, S) in MOI.get(backend, MOI.ListOfConstraintTypesPresent())
                       for index in MOI.get(backend, MOI.ListOfConstraintIndices{F, S}())]
        return (; source, auxiliaries, constraints)
    end
    function accepts_bridge(model, word)
        return any(Iterators.product(fill(0:1, length(model.auxiliaries))...)) do states
            values = Dict(zip([model.source; model.auxiliaries], [word; collect(states)]))
            all(model.constraints) do (f, s)
                value = MOI.Utilities.eval_variables(v -> values[v], f)
                if s isa MOI.ZeroOne
                    return value in (0, 1)
                elseif s isa MOI.EqualTo
                    return value == s.value
                elseif s isa MOI.Indicator{MOI.ACTIVATE_ON_ONE}
                    value[1] == 0 && return true
                    return s.set isa MOI.EqualTo ? value[2] == s.set.value :
                           s.set isa CPE.DifferentFrom ? value[2] != s.set.value :
                           error("unexpected indicator consequent")
                end
                error("unexpected emitted set: $(typeof(s))")
            end
        end
    end
    function encoding(rows, alphabet, positions, positive)
        n = length(first(positions))
        matches(r, x) = all(isnothing(a) || a == alphabet[b] for (a, b) in zip(r, x))
        supported = [Tuple(position)
                     for position in positions
                     if any(row -> matches(row, position), rows) == positive]
        return QC.finite_tables_qubo(
            fill(length(alphabet), n), [(; scope = Tuple(1:n), supports = supported)])
    end
    function exact_energy(model, positions)
        bits = zeros(Int, size(model.matrix, 1))
        for (domain, position) in zip(model.variables, positions)
            bits[domain[position]] = 1
        end
        auxiliaries = setdiff(eachindex(bits), reduce(vcat, collect.(model.variables)))
        return minimum(Iterators.product(fill(0:1, length(auxiliaries))...)) do states
            bits[auxiliaries] .= states
            sum(bits .* (model.matrix * bits)) + model.offset
        end
    end
    function fixture(kind, positive, reserved)
        alphabet = reserved ? (1, 2) : (0, 1)
        lo, hi = alphabet
        rows = if kind === :unary
            [(reserved ? hi : lo,)]
        elseif kind === :short
            reserved ? [(hi, nothing, lo), (nothing, hi, hi)] : [(lo, nothing)]
        else
            reserved ? [(lo, hi, lo), (hi, lo, hi)] : [(lo, hi)]
        end
        n = length(first(rows))
        names = ["x$i" for i in 1:n]
        cell(value) = isnothing(value) ? "*" : string(value)
        entries = n == 1 ? join((cell(only(row)) for row in rows), ' ') :
                  join(("($(join(map(cell, row), ',')))" for row in rows))
        tag = positive ? "supports" : "conflicts"
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><extension><list>$(join(names, ' '))</list>
            <$tag>$entries</$tag></extension></constraints>
            """))
        positions = vec([collect(row) for row in Iterators.product(fill(1:2, n)...)])
        word(position) = [alphabet[i] for i in position]
        oracle(position) = XCSP3.satisfies_extension(rule, Dict(zip(names, word(position))))
        return (; rows, n, alphabet, positions, word, oracle)
    end

    for kind in (:unary, :ordinary, :short), positive in (true, false)
        variant = Symbol(kind, positive ? :_positive : :_negative)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:extension, variant).core_section !== nothing
            train = fixture(kind, positive, false)
            @test any(train.oracle, train.positions) && !all(train.oracle, train.positions)
            qb = [encoding(train.rows, train.alphabet, train.positions, sign)
                  for sign in (!positive, positive)]
            qb_result = learn_qubo_composition(qb, train.positions, train.oracle;
                max_auxiliary_bits = 8, stop_at_first = true)
            @test qb_result.candidate === qb[2]
            bridged = [bridge(train.rows, train.n, sign) for sign in (!positive, positive)]
            bridge_result = learn_composition(
                identity, (_, _, remaining) -> first(remaining),
                (candidate, p) -> accepts_bridge(candidate, train.word(p)), Returns(0),
                train.oracle, bridged, train.positions; stop_at_first = true)
            @test bridge_result.candidate === bridged[2]
            reserved = fixture(kind, positive, true)
            heldout_q = encoding(
                reserved.rows, reserved.alphabet, reserved.positions, positive)
            heldout_b = bridge(reserved.rows, reserved.n, positive)
            @test !isempty(heldout_b.auxiliaries)
            @test any(reserved.oracle, reserved.positions) &&
                  !all(reserved.oracle, reserved.positions)
            for position in reserved.positions
                expected = reserved.oracle(position)
                energy = exact_energy(heldout_q, position)
                @test energy >= 0
                @test iszero(energy) == expected
                @test accepts_bridge(heldout_b, reserved.word(position)) == expected
            end
        end
    end
end

@testitem "Core list and matrix comparisons have typed axis witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    ref(name) = CN.ParameterReference(name)
    node(name, operation, args...) = CN.CompositionPrimitive(name, operation, args)
    function program(mode, both_axes)
        grid = ref(:grid)
        nodes = CN.CompositionPrimitive[]
        scores = Symbol[]
        if both_axes
            push!(nodes, node(:transposed, :transpose_grid, grid))
        end
        for (i, operand) in enumerate(both_axes ? (grid, :transposed) : (grid,))
            names = map(s -> Symbol(s, i),
                (:positions, :pairs, :l, :r, :lhs, :rhs,
                    :compare, :result, :score))
            positions, pairs, left, right, lhs, rhs, cmp, result, score = names
            lex = mode in (:lex_lists, :lex_matrix)
            push!(nodes,
                node(positions, :grid_column_positions, operand),
                node(pairs, lex ? :adjacent_index_pairs : :all_index_pairs, positions),
                node(left, :first_indices, pairs),
                node(right, :second_indices, pairs),
                node(lhs, :gather_grid_columns, operand, left),
                node(rhs, :gather_grid_columns, operand, right))
            if lex
                first_difference = Symbol("first_difference_", i)
                push!(nodes,
                    node(cmp, :compare_order_grid, lhs, rhs),
                    node(first_difference, :first_nonzero_columns, cmp),
                    node(result, :compare_scalar, first_difference, 0, (<=)))
            else
                push!(nodes,
                    node(cmp, :compare_pair_rows, lhs, rhs, (!=)),
                    node(result, :reduce_boolean_axis, cmp, 1,
                        mode === :all_different_lists ? Val(:any) : Val(:all)))
            end
            push!(nodes, node(score, :reduce_boolean_score, result, Val(:all)))
            push!(scores, score)
        end
        push!(nodes, node(:result, :add_scalar_scores, scores...))
        ports = Dict(grid => CN.PrimitivePort(:numeric, (:components, :collections)))
        ir = CN._checked_primitive_ir(
            Val(:collection_comparison), nodes, [:grid]; sources = ports)
        return CN.DecodedPrimitiveICN(ir, Dict{Symbol, Any}())
    end
    function fixture(mode, rows, columns, alphabet)
        names = ["x$i" for i in 1:(rows * columns)]
        groups = [names[((i - 1) * columns + 1):(i * columns)] for i in 1:rows]
        matrix = mode in (:all_different_matrix, :lex_matrix)
        lex = mode in (:lex_lists, :lex_matrix)
        tag = lex ? (matrix ? "ordered" : "lex") : "allDifferent"
        scope = matrix ?
                "<matrix>$(join(("($(join(row, ',')))" for row in groups)))</matrix>" :
                join(("<list>$(join(row, ' '))</list>" for row in groups))
        operator = lex ? "<operator>le</operator>" : ""
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><$tag>$scope$operator</$tag></constraints>"))
        oracle(x) = XCSP3.satisfies_comparison(rule, Dict(zip(names, x)))
        values = Iterators.product(fill(alphabet, length(names))...)
        shape = CN.ReshapedReference(
            Tuple(CN.InputReference.(eachindex(names))), (columns, rows))
        route(p) = CN.RoutedComposition(p; parameters = (; grid = shape))
        return (; oracle, values, route, matrix)
    end
    for (mode, variant) in ((:all_different_lists, :integer_tuples),
        (:all_different_matrix, :integer_matrix), (:lex_lists, :integer_tuples),
        (:lex_matrix, :integer_matrix))
        @testset "$mode" begin
            @test XCSP3.coverage_entry(mode, variant).core_section !== nothing
            train = fixture(mode, 3, 2, 0:2)
            options = [train.route(program(mode, both))
                       for both in (!train.matrix, train.matrix)]
            witness = learn_icn_composition(
                options, vec([collect(row) for row in train.values]),
                train.oracle; objective = Returns(0), stop_at_first = true)
            @test witness.status in (:feasible, :optimal)
            @test witness.candidate === options[2]
            wide = big(2)^80
            heldout = fixture(mode, 2, 3, wide:(wide + 2))
            composition = heldout.route(witness.candidate.component)
            @test any(heldout.oracle, heldout.values) &&
                  !all(heldout.oracle, heldout.values)
            @test all(row -> iszero(composition(collect(row))) == heldout.oracle(row),
                heldout.values)
        end
    end
end

@testitem "Core slide tables and circular forms have typed repeated witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    x = CN.InputReference()
    ref(name) = CN.ParameterReference(name)
    node(name, operation, args...) = CN.CompositionPrimitive(name, operation, args)
    function decode(nodes, names)
        ir = CN._checked_primitive_ir(Val(:slide_repeat), nodes, names)
        return CN.DecodedPrimitiveICN(ir, Dict{Symbol, Any}())
    end
    function child(table)
        if !table
            return decode(
                [
                    node(:sum, :exact_numeric_sum, x),
                    node(:result, :scalar_violation, :sum, 1, (==))
                ],
                Symbol[])
        end
        return decode(
            [
                node(:table, :align_input_columns, ref(:table), x),
                node(:row, :pair_row, x),
                node(:matches, :compare_pair_rows, :table, :row, (==)),
                node(:row_matches, :reduce_boolean_axis, :matches, 2, Val(:all)),
                node(:result, :reduce_boolean_score, :row_matches, Val(:any))
            ],
            [:table])
    end
    function program(with_wrap, table)
        component = child(table)
        bindings = table ? (; table = [0 0; 0 1; 1 0]) : (;)
        source = with_wrap ? :window : :linear_window
        return decode(
            [
                node(:scopes, :window_indices, x, ref(source)),
                node(:scores, :window_scores, x, :scopes, component, bindings),
                node(:result, :sum, :scores)
            ],
            [source])
    end
    function fixture(n, table, stride)
        names = ["x$i" for i in 1:n]
        circular = table ? "" : " circular=\"true\""
        body = table ?
               "<extension><list>%0 %1</list><supports>(0,0)(0,1)(1,0)</supports></extension>" :
               "<intension>eq(add(%0,%1),1)</intension>"
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><slide$circular><list offset="$stride">$(join(names, ' '))</list>$body</slide></constraints>
            """))
        expected(x) = XCSP3.satisfies_slide(rule, Dict(zip(names, x)))
        return expected, (; window = (stride, 2, !table), linear_window = (2, 2))
    end
    for (variant, table) in ((:integer_extension, true), (:circular, false))
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:slide, variant).core_section !== nothing
            # At arity five, circular alternation with step one has no positive labels.
            n = table ? 4 : 6
            oracle, params = fixture(n, table, 1)
            witnesses = vec([collect(row) for row in Iterators.product(fill(0:1, n)...)])
            options = [program(false, table), program(true, table)]
            learned = learn_icn_composition(options, witnesses, oracle;
                parameters = params, objective = Returns(0), stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            @test learned.candidate === options[2]
            expected, heldout = fixture(8, table, table ? 2 : 7)
            words = Iterators.product(fill(0:1, 8)...)
            @test any(expected, words) && !all(expected, words)
            @test all(
                row -> iszero(learned.candidate(collect(row); heldout...)) == expected(row),
                words)
        end
    end
end

@testitem "All five Core noOverlap forms have typed separation witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    ref(name) = CN.ParameterReference(name)
    node(name, operation, args...) = CN.CompositionPrimitive(name, operation, args)
    function program(ignore_zero, positive)
        grid = CN.PrimitivePort(:numeric, (:coordinates, :positions))
        nodes = CN.CompositionPrimitive[
            node(:positions, :grid_column_positions, ref(:starts)),
            node(:ends, :add_aligned_grids, ref(:starts), ref(:widths)),
            node(:pairs, :all_index_pairs, :positions),
            node(:left, :first_indices, :pairs),
            node(:right, :second_indices, :pairs),
            node(:start_left, :gather_grid_columns, ref(:starts), :left),
            node(:start_right, :gather_grid_columns, ref(:starts), :right),
            node(:end_left, :gather_grid_columns, :ends, :left),
            node(:end_right, :gather_grid_columns, :ends, :right),
            node(:before, :compare_pair_rows, :end_left, :start_right, (<=)),
            node(:after, :compare_pair_rows, :end_right, :start_left, (<=)),
            node(:separated_axes, :boolean_or, :before, :after),
            node(:separated, :reduce_boolean_axis, :separated_axes, 1, Val(:any))
        ]
        result = :separated
        if ignore_zero
            push!(nodes,
                node(:width_left, :gather_grid_columns, ref(:widths), :left),
                node(:width_right, :gather_grid_columns, ref(:widths), :right),
                node(:left_zero, :compare_grid_scalar, :width_left, 0, (==)),
                node(:right_zero, :compare_grid_scalar, :width_right, 0, (==)),
                node(:zero_axes, :boolean_or, :left_zero, :right_zero),
                node(:ignored, :reduce_boolean_axis, :zero_axes, 1, Val(:any)),
                node(:applicable, :boolean_or, :separated, :ignored))
            result = :applicable
        end
        push!(nodes,
            node(:nonnegative, :compare_grid_scalar, ref(:widths), 0, (>=)),
            node(:valid_widths, :reduce_boolean_axis, :nonnegative, 1, Val(:all)),
            node(:width_score, :reduce_boolean_score, :valid_widths, Val(:all)),
            node(:pair_score, :reduce_boolean_score, result, Val(:all)),
            node(:score, :add_scalar_scores, :width_score, :pair_score),
            node(:result, :scalar_violation, :score, 0, positive ? (==) : (!=)))
        ir = CN._checked_primitive_ir(Val(:geometry_pairs), nodes, [:starts, :widths];
            sources = Dict(ref(:starts) => grid, ref(:widths) => grid))
        return CN.DecodedPrimitiveICN(ir, Dict{Symbol, Any}())
    end
    function fixture(variant, tasks)
        dim = variant in (:integer_boxes, :mixed_integer_box_widths) ? 2 : 1
        variable = variant in (
            :mixed_integer_task_widths, :mixed_integer_box_widths, :zero_not_ignored)
        ignore_zero = variant !== :zero_not_ignored
        names = ["x$i" for i in 1:(tasks * dim)]
        widths = [1 + (i % 2) for i in eachindex(names)]
        xml_widths = string.(widths)
        refs = Any[widths...]
        if variable
            xml_widths[end] = "d"
            refs[end] = CN.InputReference(length(names) + 1)
        end
        function list(values)
            dim == 1 ? join(values, ' ') :
            join(("($(join(row, ',')))" for row in eachcol(reshape(values, dim, :))))
        end
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><noOverlap zeroIgnored="$ignore_zero">
            <origins>$(list(names))</origins><lengths>$(list(xml_widths))</lengths>
            </noOverlap></constraints>
            """))
        keys = variable ? [names; "d"] : names
        oracle(x) = XCSP3.satisfies_scheduling(rule, Dict(zip(keys, x)))
        starts = CN.ReshapedReference(
            Tuple(CN.InputReference.(eachindex(names))), (dim, tasks))
        ortho = CN.ReshapedReference(Tuple(refs), (dim, tasks))
        route(p) = CN.RoutedComposition(p; parameters = (; starts, widths = ortho))
        domains = (fill(dim == 1 ? (0:5) : (0:3), length(names))...,
            (variable ? (-1:2,) : ())...)
        return (; ignore_zero, oracle, route, words = Iterators.product(domains...))
    end
    for variant in (:integer_tasks, :integer_boxes, :mixed_integer_task_widths,
        :mixed_integer_box_widths, :zero_not_ignored)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:no_overlap, variant).core_section !== nothing
            train = fixture(variant, 2)
            candidates = [train.route(program(train.ignore_zero, positive))
                          for positive in (false, true)]
            witness = learn_icn_composition(
                candidates, vec([collect(row) for row in train.words]),
                train.oracle; objective = Returns(0), stop_at_first = true)
            @test witness.status in (:feasible, :optimal)
            @test witness.candidate === candidates[2]
            reserved = fixture(variant, 3)
            replay = reserved.route(witness.candidate.component)
            @test any(reserved.oracle, reserved.words) &&
                  !all(reserved.oracle, reserved.words)
            @test all(
                row -> iszero(replay(collect(row))) == reserved.oracle(row), reserved.words)
        end
    end
end

@testitem "Core cardinality and packing variants have typed grouped witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    x = CN.InputReference()
    ref(name) = CN.ParameterReference(name)
    node(name, operation, args...) = CN.CompositionPrimitive(name, operation, args)
    function program(mode, closed, distinct, positive)
        nodes = CN.CompositionPrimitive[]
        scores = Symbol[]
        if mode === :knapsack
            for (key, relation) in ((:weights, (<=)), (:profits, (>=)))
                terms, total, score = Symbol(key, :_terms), Symbol(key, :_total),
                Symbol(key, :_score)
                push!(nodes,
                    node(terms, :multiply_aligned, x, ref(key)),
                    node(total, :exact_numeric_sum, terms),
                    node(score, :scalar_violation, total,
                        ref(Symbol(key, :_limit)), relation))
                push!(scores, score)
            end
        else
            push!(nodes, node(:ones, :unit_values, x))
            key = ref(:queries)
            if mode === :uniform_condition
                push!(nodes, node(:observed, :distinct_values, x))
                key = :observed
            end
            weights = mode === :cardinality ? :ones : ref(:weights)
            push!(nodes, node(:totals, :group_totals, x, weights, key))
            comparison = :checks
            if mode === :cardinality
                push!(nodes,
                    node(:lower, :align_group_values, ref(:lower), :totals),
                    node(:upper, :align_group_values, ref(:upper), :totals),
                    node(:checks, :compare_group_bounds, :totals, :lower, :upper))
            elseif mode === :uniform_condition
                push!(nodes, node(:checks, :compare_scalar, :totals, ref(:limit), (<=)))
            else
                push!(nodes,
                    node(:counts, :group_totals, x, :ones, key),
                    node(:empty_bins, :compare_scalar, :counts, 0, (==)),
                    node(:limits, :align_group_values, ref(:limits), :totals),
                    node(
                        :checks, :compare, :totals, :limits, mode === :loads ? (==) : (<=)),
                    node(:applicable, :boolean_or, :checks, :empty_bins))
                comparison = :applicable
            end
            push!(nodes, node(:group_score, :reduce_boolean_score, comparison, Val(:all)))
            push!(scores, :group_score)
            if closed
                push!(nodes,
                    node(:outside, :select_membership, x, key, ∉),
                    node(:domain_score, :value_count, :outside))
                push!(scores, :domain_score)
            end
            if distinct
                push!(nodes,
                    node(:distinct_keys, :distinct_values, key),
                    node(:distinct_count, :value_count, :distinct_keys),
                    node(:query_count, :value_count, key),
                    node(:duplicates, :scalar_violation,
                        :distinct_count, :query_count, (==)))
                push!(scores, :duplicates)
            end
        end
        push!(nodes, node(:score, :add_scalar_scores, scores...),
            node(:result, :scalar_violation, :score, 0, positive ? (==) : (!=)))
        ports = Dict(ref(:queries) => CN.PrimitivePort(:numeric, (:query_positions,)),
            ref(:weights) => CN.PrimitivePort(:numeric, (:positions,)),
            ref(:profits) => CN.PrimitivePort(:numeric, (:positions,)))
        ir = CN._checked_primitive_ir(Val(:grouped_sums), nodes, Symbol[]; sources = ports)
        return CN.DecodedPrimitiveICN(ir, Dict{Symbol, Any}())
    end
    function fixture(mode, variant, n)
        names = ["x$i" for i in 1:n]
        list = "<list>$(join(names, ' '))</list>"
        extra_names = String[]
        extra_domains = ()
        if mode === :cardinality
            dynamic_keys = variant === :distribute
            dynamic_counts = variant in (:distribute, :variable_occurrences)
            queries = dynamic_keys ? ["q1", "q2"] : (n == 3 ? [0, 1] : [1, 2])
            lower = variant === :interval_occurrences ? [0, 1] : [1, 1]
            upper = variant in (:closed, :interval_occurrences) ? [1, n - 1] : copy(lower)
            occurs = dynamic_counts ? ["c1", "c2"] :
                     [lo == hi ? string(lo) : "$lo..$hi" for (lo, hi) in zip(lower, upper)]
            closed = variant === :closed ? " closed=\"true\"" : ""
            xml = "<cardinality>$list<values$closed>$(join(queries, ' '))</values><occurs>$(join(occurs, ' '))</occurs></cardinality>"
            dynamic_keys && append!(extra_names, queries)
            dynamic_counts && append!(extra_names, occurs)
            extra_domains = Tuple(fill(0:2, length(extra_names)))
            q = dynamic_keys ? CN.InputReference((n + 1):(n + 2)) : queries
            c = dynamic_counts ?
                CN.InputReference((n + length(extra_names) - 1):(n + length(extra_names))) :
                nothing
            binds = (; queries = q, lower = isnothing(c) ? lower : c,
                upper = isnothing(c) ? upper : c)
        elseif mode === :knapsack
            weights = collect(1:n)
            profits = [isodd(i) ? i + 2 : -1 for i in 1:n]
            weights_limit, profits_limit = n + 1, n
            xml = "<knapsack>$list<weights>$(join(weights, ' '))</weights><condition>(le,$weights_limit)</condition><profits>$(join(profits, ' '))</profits><condition>(ge,$profits_limit)</condition></knapsack>"
            binds = (; weights, profits, weights_limit, profits_limit)
        else
            weights = [isodd(i) ? 2 : 1 for i in 1:n]
            queries, limits, limit = [0, 1], [sum(weights), 1], n + 1
            tail = mode === :uniform_condition ? "<condition>(le,$limit)</condition>" :
                   "<$mode>$(join(limits, ' '))</$mode>"
            xml = "<binPacking>$list<sizes>$(join(weights, ' '))</sizes>$tail</binPacking>"
            binds = (; weights, queries, limits, limit)
        end
        rule = only(XCSP3.parse_core_constraints("<constraints>$xml</constraints>"))
        evaluate = mode === :cardinality ? XCSP3.satisfies_counting :
                   XCSP3.satisfies_packing
        oracle(x) = evaluate(rule, Dict(zip([names; extra_names], x)))
        words = Iterators.product(fill(0:2, n)..., extra_domains...)
        function route(p)
            CN.RoutedComposition(p; input = CN.InputReference(1:n), parameters = binds)
        end
        return (; oracle, words, route)
    end
    cases = (
        ((:cardinality, variant, :cardinality) for variant in (
            :open, :closed, :variable_occurrences, :interval_occurrences, :distribute))...,
        ((:bin_packing, variant, variant) for variant in (
            :uniform_condition, :limits, :loads))...,
        (:knapsack, :integer_quantities, :knapsack)
    )
    for (family, variant, mode) in cases
        @testset "$family $variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            train = fixture(mode, variant, 3)
            closed = variant in (:closed, :limits, :loads)
            options = [train.route(program(
                           mode, closed, variant === :distribute, positive))
                       for positive in (false, true)]
            learned = learn_icn_composition(
                options, vec([collect(row) for row in train.words]),
                train.oracle; objective = Returns(0), stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            @test learned.candidate === options[2]
            heldout = fixture(mode, variant, 4)
            witness = heldout.route(learned.candidate.component)
            @test any(heldout.oracle, heldout.words) && !all(heldout.oracle, heldout.words)
            @test all(
                row -> iszero(witness(collect(row))) == heldout.oracle(row), heldout.words)
        end
    end
end

@testitem "All six Core intension forms have typed expression witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    x, y, z = CN.InputReference.(1:3)
    node(i) = CN.ViewReference(i)
    function candidate(slots, changed, operation)
        views = [CN.ViewNode(length(sources), sources) for (_, sources) in slots]
        input = CN.ReshapedReference((node(length(slots)),), (1,))
        network = CN.learnable_views((; target = 1), zeros(Int, 3); views, input,
            factory = CN.learnable_atomic_composition)
        function choose!(weights, range, index)
            weights[range] .= false
            weights[range[index]] = true
        end
        for block in CN.view_weight_blocks(network)
            block.node > 0 || continue
            index = if block.role === :operation
                op = block.node == changed ? operation : first(slots[block.node])
                findfirst(==(op), views[block.node].operations)
            elseif block.role === :operand1
                1
            elseif block.role === :operand2
                2
            else
                3
            end
            choose!(network.weights, block.range, index)
        end
        child_weights = view(network.weights, network.child_range)
        for block in CN.composition_weight_blocks(network.child)
            block.role === :route || continue
            index = findfirst(==(:aggregate), network.child.choices.route)
            choose!(child_weights, block.range, index)
        end
        return CN.composition(network)
    end
    wide = big(2)^80
    cases = (
        (:integer_inline, "lt(add(x,y),z)",
            ((:add, (x, y)), (:lt, (node(1), z))), (1, :sub),
            (-2:2, -2:2, -2:2), ([wide, 1, wide + 2], [wide, 1, wide + 1])),
        (:integer_wrapped, "<function>eq(abs(x),y)</function>",
            ((:abs, (x,)), (:eq, (node(1), y))), (1, :id),
            (-2:2, -2:2, 0:0), ([-wide, wide, 0], [-wide, wide + 1, 0])),
        (:piecewise_linear_integer, "eq(if(lt(x,0),neg(x),x),y)",
            ((:lt, (x, 0)), (:neg, (x,)),
                (:if, (node(1), node(2), x)), (:eq, (node(3), y))),
            (2, :id), (-2:2, 0:2, 0:0), ([-wide, wide, 0], [-wide, wide + 1, 0])),
        (:nonzero_variable_integer_divisor, "eq(div(x,y),z)",
            ((:div, (x, y)), (:eq, (node(1), z))), (1, :mul),
            (-3:3, [-2, -1, 1, 2], -3:3), (
                [-2wide - 1, 2, -wide], [-2wide - 1, 2, -wide + 1])),
        (:integer_nonlinear_products, "eq(mul(x,y),z)",
            ((:mul, (x, y)), (:eq, (node(1), z))), (1, :add),
            (-2:2, -2:2, -4:4), ([wide + 1, 2, 2wide + 2], [wide + 1, 2, 2wide + 3])),
        (:bounded_integer_exponent, "eq(pow(x,y),z)",
            ((:pow, (x, y)), (:eq, (node(1), z))), (1, :mul),
            (-2:2, 0:3, -8:8), (
                [wide + 1, 2, (wide + 1)^2], [wide + 1, 2, (wide + 1)^2 + 1]))
    )
    for (variant, expression, slots, (changed, alternative), domains, reserved) in cases
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:intension, variant).core_section !== nothing
            rule = only(XCSP3.parse_core_constraints(
                "<constraints><intension>$expression</intension></constraints>"))
            oracle(word) = XCSP3.satisfies_intension(rule, Dict(zip(["x", "y", "z"], word)))
            options = [candidate(slots, changed, op)
                       for op in (alternative, first(slots[changed]))]
            training = vec([collect(row) for row in Iterators.product(domains...)])
            learned = learn_icn_composition(options, training, oracle;
                objective = Returns(0), stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            @test learned.candidate === options[2]
            @test any(oracle, reserved) && !all(oracle, reserved)
            @test all(word -> iszero(learned.candidate(word)) == oracle(word), reserved)
            if variant === :nonzero_variable_integer_divisor
                @test !iszero(learned.candidate([1, 0, 0]))
            end
        end
    end
end

@testitem "Core cumulative has a first verified event witness" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function oracle(rows, capacity)
        names = ["x$i" for i in axes(rows, 2)]
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><cumulative><origins>$(join(names, ' '))</origins>
            <lengths>$(join(rows[1, :], ' '))</lengths><heights>$(join(rows[2, :], ' '))</heights>
            <condition>(le,$capacity)</condition></cumulative></constraints>
            """))
        return x -> XCSP3.satisfies_scheduling(rule, Dict(zip(names, x)))
    end
    @test XCSP3.coverage_entry(:cumulative, :integer_tasks).core_section !== nothing
    p = (; data = [2 1; 3 2], relation = (<=), capacity = 3)
    template = CN.learnable_event_composition(p)
    function candidate(endpoint, magnitude)
        row = CN.ParameterReference(:data)
        desired = (; endpoint_row = (row, endpoint), magnitude_row = (row, magnitude),
            exterior = :identity, condition = :violation_indicator, reduction = :sum)
        for block in CN.composition_weight_blocks(template)
            haskey(desired, block.role) || continue
            i = findfirst(isequal(desired[block.role]), template.choices[block.role])
            template.weights[block.range] .= false
            template.weights[block.range[i]] = true
        end
        return CN.composition(template)
    end
    candidates = [candidate(2, 1), candidate(1, 2)]
    training = vec([collect(row) for row in Iterators.product(fill(0:3, 2)...)])
    learned = learn_icn_composition(candidates, training, oracle(p.data, p.capacity);
        parameters = p, objective = Returns(0), stop_at_first = true)
    @test learned.status in (:feasible, :optimal)
    @test learned.candidate === candidates[2]
    reserved = (; capacity = 4, relation = (<=), data = [2 1 3; 3 2 1])
    expected = oracle(reserved.data, reserved.capacity)
    heldout = vec([collect(row) for row in Iterators.product(fill(0:3, 3)...)])
    @test any(expected, heldout) && !all(expected, heldout)
    @test all(x -> iszero(learned.candidate(x; reserved...)) == expected(x), heldout)
end

@testitem "Core language and precedence forms have typed sequence witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    ref(name) = CN.ParameterReference(name)
    node(name, operation, args...) = CN.CompositionPrimitive(name, operation, args)
    x = CN.InputReference()
    function decoded(kind, nodes, parameters)
        ir = CN._checked_primitive_ir(kind, nodes, parameters)
        return CN.DecodedPrimitiveICN(ir, Dict{Symbol, Any}())
    end
    function first_valid(candidates, values, oracle, params)
        result = learn_icn_composition(candidates, values, oracle;
            parameters = params, objective = Returns(0), stop_at_first = true)
        @test result.status in (:feasible, :optimal)
        return result.candidate
    end
    words(n, alphabet) = vec([collect(row)
                              for row in Iterators.product(fill(alphabet, n)...)])
    function language_program(relation)
        return decoded(Val(:language_state),
            [
                node(:states, :propagate_labels, x, ref(:edges), ref(:starts)),
                node(:matches, :intersection_count, :states, ref(:final)),
                node(:result, :scalar_violation, :matches, 0, relation)
            ],
            [:edges, :starts, :final])
    end
    function language_fixture(variant, n, offset)
        names = ["x$i" for i in 1:n]
        list = "<list>$(join(names, ' '))</list>"
        if variant === :deterministic
            edges = [("a", offset, "a"), ("a", offset + 1, "b"), ("b", offset + 1, "b")]
            start, finals = "a", ("b",)
        elseif variant === :nondeterministic
            edges = [("a", offset, "b"), ("a", offset, "c"), ("b", offset + 1, "f"),
                ("c", offset, "g"), ("f", offset + 1, "f"), ("g", offset, "g")]
            start, finals = "a", ("f", "g")
        else
            edges = Tuple{String, typeof(offset), String}[]
            for branch in 0:1, step in 1:n
                source = step == 1 ? "r" : "b$(branch)s$(step-1)"
                target = step == n ? "t" : "b$(branch)s$step"
                push!(edges, (source, offset + branch, target))
            end
            start, finals = "r", ("t",)
        end
        edge_text = join(("($(join(edge, ',')))" for edge in edges))
        transitions = "<transitions>$edge_text</transitions>"
        xml = variant === :layered_integer ? "<mdd>$list$transitions</mdd>" :
              "<regular>$list$transitions<start>$start</start><final>$(join(finals, ' '))</final></regular>"
        rule = only(XCSP3.parse_core_constraints("<constraints>$xml</constraints>"))
        prepared = XCSP3.prepare_language_constraint(rule)
        function expected(word)
            XCSP3.satisfies_language_constraint(prepared, Dict(zip(names, word)))
        end
        return (; edges, starts = (start,), final = Set(finals)), expected
    end
    for (family, variant) in (
        (:regular, :deterministic), (:regular, :nondeterministic), (:mdd, :layered_integer))
        @testset "$variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            params, oracle = language_fixture(variant, 3, 0)
            candidates = [language_program(==), language_program(>)]
            witness = first_valid(candidates, words(3, 0:2), oracle, params)
            @test witness === candidates[2]
            offset = big(2)^80
            reserved, expected = language_fixture(variant, 4, offset)
            replay = words(4, offset:(offset + 2))
            @test any(expected, replay) && !all(expected, replay)
            @test all(word -> iszero(witness(word; reserved...)) == expected(word), replay)
        end
    end

    function precedence_program(covered, relation)
        nodes = CN.CompositionPrimitive[
            node(:first, :first_occurrences, x, ref(:queries)),
            node(:gaps, :consecutive_differences, :first),
            node(:in_order, :compare_scalar, :gaps, 0, relation)
        ]
        if covered
            push!(nodes,
                node(:width, :value_count, x),
                node(:present, :compare_scalar, :first, :width, (<=)),
                node(:order_score, :reduce_boolean_score, :in_order, Val(:all)),
                node(:presence_score, :reduce_boolean_score, :present, Val(:all)),
                node(:result, :add_scalar_scores, :order_score, :presence_score))
        else
            push!(nodes, node(:result, :reduce_boolean_score, :in_order, Val(:all)))
        end
        return decoded(Val(:occurrence_order), nodes, [:queries])
    end
    function precedence_fixture(variant, n, first_value)
        names = ["x$i" for i in 1:n]
        queries = if variant in (:explicit, :covered)
            [first_value + 2, first_value, first_value + 1]
        else
            collect(first_value:(first_value + 3))
        end
        list = join(names, ' ')
        scope = variant === :inline_implicit ? list : "<list>$list</list>"
        values = variant === :covered ?
                 "<values covered=\"true\">$(join(queries, ' '))</values>" :
                 variant === :explicit ? "<values>$(join(queries, ' '))</values>" : ""
        rule = only(XCSP3.parse_core_constraints("<constraints><precedence>$scope$values</precedence></constraints>"))
        domains = Dict(name => [(first_value, first_value + 3)] for name in names)
        oracle(x) = XCSP3.satisfies_precedence(rule, Dict(zip(names, x)); domains)
        return (; queries), oracle
    end
    for variant in (:explicit, :covered, :implicit, :inline_implicit)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:precedence, variant).core_section !== nothing
            params, oracle = precedence_fixture(variant, 3, 0)
            candidates = [
                precedence_program(false, <=), precedence_program(variant === :covered, >=)]
            witness = first_valid(candidates, words(3, 0:3), oracle, params)
            @test witness === candidates[2]
            reserved, expected = precedence_fixture(variant, 4, 1)
            replay = words(4, 1:4)
            @test any(expected, replay) && !all(expected, replay)
            @test all(word -> iszero(witness(word; reserved...)) == expected(word), replay)
        end
    end
end

@testitem "All seven Core circuit forms have typed successor witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function program(sized, enforce_orbit)
        x = CN.InputReference()
        origin, target = CN.ParameterReference(:origin), CN.ParameterReference(:target)
        nodes = CN.CompositionPrimitive[
            CN.CompositionPrimitive(:labels, :position_labels, (x, origin)),
            CN.CompositionPrimitive(:indices, :bounded_index_vector, (x, x, origin)),
            CN.CompositionPrimitive(:valid, :index_defined_mask, (:indices,)),
            CN.CompositionPrimitive(:bounds, :reduce_boolean_score, (:valid, Val(:all))),
            CN.CompositionPrimitive(:distinct, :distinct_values, (x,)),
            CN.CompositionPrimitive(:image_size, :value_count, (:distinct,)),
            CN.CompositionPrimitive(:size, :value_count, (x,)),
            CN.CompositionPrimitive(
                :permutation, :scalar_violation, (:image_size, :size, (==))),
            CN.CompositionPrimitive(:active, :compare, (x, :labels, (!=))),
            CN.CompositionPrimitive(:active_count, :sum, (:active,)),
            CN.CompositionPrimitive(
                :nontrivial, :scalar_violation, (:active_count, 2, (>=)))
        ]
        scores = (:bounds, :permutation, :nontrivial)
        if enforce_orbit
            push!(nodes,
                CN.CompositionPrimitive(:start, :first_true_index, (:active,)),
                CN.CompositionPrimitive(:visited, :trace_successors, (:indices, :start)),
                CN.CompositionPrimitive(:same_nodes, :boolean_equal, (:active, :visited)),
                CN.CompositionPrimitive(
                    :coverage, :reduce_boolean_score, (:same_nodes, Val(:all))))
            scores = (scores..., :coverage)
        end
        if sized
            push!(nodes,
                CN.CompositionPrimitive(:size_condition, :scalar_violation,
                    (:active_count, target, (==))))
            scores = (scores..., :size_condition)
        end
        push!(nodes, CN.CompositionPrimitive(:result, :add_scalar_scores, scores))
        ir = CN._checked_primitive_ir(Val(:successor_graph), nodes, [:origin, :target])
        return CN.DecodedPrimitiveICN(ir, Dict{Symbol, Any}())
    end
    function fixture(variant, n, origin, fixed_size; training = false)
        names = ["x$i" for i in 1:n]
        variable_size = variant in (:variable_size, :shifted_variable_size)
        constant_size = variant in (:constant_size, :shifted_constant_size)
        size = variable_size ? "<size>s</size>" :
               constant_size ? "<size>$fixed_size</size>" : ""
        list = join(names, ' ')
        scope = variant === :inline_list ? list :
                "<list startIndex=\"$origin\">$list</list>"
        rule = only(XCSP3.parse_core_constraints("<constraints><circuit>$scope$size</circuit></constraints>"))
        keys = variable_size ? [names; "s"] : names
        oracle(x) = XCSP3.satisfies_circuit(rule, Dict(zip(keys, x)))
        domain = training ? ((origin - 1):(origin + n)) : (origin:(origin + n - 1))
        sizes = variable_size ? (2:n,) : ()
        inputs = Iterators.product(fill(domain, n)..., sizes...)
        function route(candidate)
            parameters = (;
                origin, target = variable_size ? CN.InputReference(n + 1) : fixed_size)
            return CN.RoutedComposition(candidate;
                input = CN.InputReference(1:n), parameters)
        end
        return (; oracle, inputs, route, sized = variable_size || constant_size)
    end
    for variant in (:inline_list, :list, :constant_size, :variable_size,
        :shifted_list, :shifted_constant_size, :shifted_variable_size)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:circuit, variant).core_section !== nothing
            shifted = startswith(string(variant), "shifted")
            train = fixture(variant, 4, shifted ? -2 : 0, 4; training = true)
            # At arity four, two disjoint cycles expose a missing orbit check.
            wrong = train.route(program(false, false))
            right = train.route(program(train.sized, true))
            learned = learn_icn_composition(
                [wrong, right], vec([collect(row) for row in train.inputs]),
                train.oracle; objective = Returns(0), stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            @test learned.candidate === right
            reserved = fixture(variant, 5, shifted ? big(2)^80 : 0, 3)
            witness = reserved.route(learned.candidate.component)
            @test any(reserved.oracle, reserved.inputs)
            @test all(row -> iszero(witness(collect(row))) == reserved.oracle(row),
                reserved.inputs)
        end
    end
end

@testitem "All five Core channel forms have typed indirect-index witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function program(mode, relation)
        x = CN.InputReference()
        inverse = CN.ParameterReference(:inverse)
        ports = Dict(inverse => CN.PrimitivePort(:numeric, (:inverse_positions,)))
        nodes = CN.CompositionPrimitive[
            CN.CompositionPrimitive(:labels, :position_labels, (x, 0)),
        ]
        if mode === :selection
            push!(nodes,
                CN.CompositionPrimitive(:mask, :comparison_indicators,
                    (:labels, CN.ParameterReference(:selected), (==))),
                CN.CompositionPrimitive(:comparison, :compare, (x, :mask, relation)),
                CN.CompositionPrimitive(
                    :pattern_score, :reduce_boolean_score, (:comparison, Val(:all))),
                CN.CompositionPrimitive(:count, :exact_numeric_sum, (:mask,)),
                CN.CompositionPrimitive(
                    :bounds_score, :scalar_violation, (:count, 1, (==))),
                CN.CompositionPrimitive(
                    :result, :add_scalar_scores, (:pattern_score, :bounds_score)))
        else
            target = mode === :single ? x : inverse
            push!(nodes,
                CN.CompositionPrimitive(:indices, :bounded_index_vector, (target, x, 0)),
                CN.CompositionPrimitive(:readback, :at_index_vector, (target, :indices)),
                CN.CompositionPrimitive(:comparison, :defined_compare_vector,
                    (:readback, :labels, relation)),
                CN.CompositionPrimitive(
                    :result, :reduce_boolean_score, (:comparison, Val(:all))))
        end
        ir = CN._checked_primitive_ir(
            Val(:indirect_positions), nodes, [:inverse, :selected];
            sources = ports)
        return CN.DecodedPrimitiveICN(ir, Dict{Symbol, Any}())
    end
    function fixture(variant, n)
        mode = variant in (:involution, :inline_involution) ? :single :
               variant === :boolean_selection ? :selection : :inverse
        m = variant === :partial_inverse ? n + 1 : n
        x, y = ["x$i" for i in 1:n], ["y$i" for i in 1:m]
        text = join(x, ' ')
        body = if variant === :inline_involution
            text
        elseif mode === :selection
            "<list>$text</list><value>selected</value>"
        elseif mode === :single
            "<list>$text</list>"
        else
            "<list>$text</list><list>$(join(y, ' '))</list>"
        end
        constraint = only(XCSP3.parse_core_constraints("<constraints><channel>$body</channel></constraints>"))
        names = mode === :single ? x : mode === :selection ? [x; "selected"] : [x; y]
        domains = if mode === :selection
            (fill(-1:2, n)..., -1:n)
        elseif mode === :single
            Tuple(fill(-1:n, n))
        else
            (fill(-1:m, n)..., fill(-1:n, m)...)
        end
        assignments = Iterators.product(domains...)
        oracle(word) = XCSP3.satisfies_channel(constraint, Dict(zip(names, word)))
        bindings = mode === :selection ? (; selected = CN.InputReference(n + 1)) :
                   mode === :inverse ? (; inverse = CN.InputReference((n + 1):(n + m))) :
                   (;)
        function route(candidate)
            CN.RoutedComposition(candidate;
                input = CN.InputReference(1:n), parameters = bindings)
        end
        return (; mode, assignments, oracle, route)
    end
    for variant in (:involution, :inline_involution, :equal_inverse,
        :partial_inverse, :boolean_selection)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:channel, variant).core_section !== nothing
            train = fixture(variant, 2)
            candidates = [train.route(program(train.mode, relation))
                          for relation in ((!=), (==))]
            words = vec([collect(row) for row in train.assignments])
            learned = learn_icn_composition(candidates, words, train.oracle;
                objective = Returns(0), stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            @test learned.candidate === candidates[2]
            heldout = fixture(variant, 3)
            witness = heldout.route(learned.candidate.component)
            @test any(heldout.oracle, heldout.assignments)
            @test all(row -> iszero(witness(collect(row))) == heldout.oracle(row),
                heldout.assignments)
        end
    end
end

@testitem "All seven Core element forms have typed lookup witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function lookup_wiring(matrix, member, relation)
        input, target = CN.InputReference(), CN.ParameterReference(:target)
        entries = matrix ? CN.ParameterReference(:entries) : input
        indices, origins = CN.ParameterReference(:indices), CN.ParameterReference(:origins)
        nodes = if member
            [CN.CompositionPrimitive(
                :result, :scalar_membership_violation, (target, input, relation))]
        else
            [
                CN.CompositionPrimitive(
                    :coordinates, :bounded_coordinates, (entries, indices, origins)),
                CN.CompositionPrimitive(
                    :selected, :at_coordinates, (entries, :coordinates)),
                CN.CompositionPrimitive(
                    :result, :defined_comparison_score, (:selected, target, relation))
            ]
        end
        ports = Dict(entries => CN.PrimitivePort(:matrix_input, (:rows, :columns)),
            target => CN.PrimitivePort(:numeric, ()))
        ir = CN._checked_primitive_ir(
            Val(:coordinate_lookup), nodes, [:target]; sources = ports)
        return CN.DecodedPrimitiveICN(ir, Dict{Symbol, Any}())
    end
    function fixture(variant, width, base)
        matrix = variant in (:integer_matrix, :integer_matrix_values, :legacy_matrix_value)
        member = variant === :member
        literal = variant in (:indexed_values, :integer_matrix_values)
        rows = matrix ? 2 : 1
        cells = rows * width
        names = ["x$i" for i in 1:cells]
        constants = [isodd(i) ? 0 : 1 for i in 1:cells]
        elements = literal ? string.(constants) : names
        scope = if matrix
            tuples = join(("($(join(elements[((i-1)*width+1):(i*width)], ',')))"
            for i in 1:rows))
            "<matrix startRowIndex=\"$base\" startColIndex=\"$base\">$tuples</matrix>"
        elseif member
            "<list>$(join(elements, ' '))</list>"
        else
            "<list startIndex=\"$base\">$(join(elements, ' '))</list>"
        end
        index_names = member ? String[] : matrix ? ["i", "j"] : ["i"]
        index_xml = member ? "" : "<index>$(join(index_names, ' '))</index>"
        legacy = member || variant in (:legacy_value, :legacy_matrix_value)
        predicate = legacy ? "<value>v</value>" : "<condition>(eq,v)</condition>"
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><element>$scope$index_xml$predicate</element></constraints>"))
        keys = [names; index_names; "v"]
        oracle(x) = XCSP3.satisfies_connection(rule, Dict(zip(keys, x)))
        extents = matrix ? (rows, width) : (width,)
        index_domains = member ? () : map(size -> (base - 1):(base + size), extents)
        values = vec([collect(row)
                      for row in Iterators.product(
            fill(0:1, cells)..., index_domains..., 0:1)])
        function route(program)
            target = CN.InputReference(length(keys))
            bindings = (; target)
            if !member
                indices = Tuple(CN.InputReference(i)
                for i in (cells + 1):(length(keys) - 1))
                bindings = (; bindings..., indices, origins = map(_ -> base, extents))
            end
            input = literal ? constants : CN.InputReference(1:cells)
            if matrix
                order = Tuple((i - 1) * width + j for i in 1:rows, j in 1:width)
                entries = literal ? reshape(constants[collect(order)], rows, width) :
                          CN.ReshapedReference(map(CN.InputReference, order), (rows, width))
                bindings = (; bindings..., entries)
            end
            return CN.RoutedComposition(program; input, parameters = bindings)
        end
        return (; matrix, member, oracle, values, route)
    end

    for variant in (:member, :indexed_variables, :indexed_values, :legacy_value,
        :integer_matrix, :integer_matrix_values, :legacy_matrix_value)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:element, variant).core_section !== nothing
            train = fixture(variant, 2, 0)
            programs = map(relation -> lookup_wiring(train.matrix, train.member, relation),
                train.member ? (∉, in) : ((!=), (==)))
            options = [train.route(program) for program in programs]
            learned = learn_icn_composition(options, train.values, train.oracle;
                objective = Returns(0), stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            @test learned.candidate === options[2]
            heldout = fixture(variant, 3, -2)
            witness = heldout.route(learned.candidate.component)
            @test any(heldout.oracle, heldout.values) &&
                  !all(heldout.oracle, heldout.values)
            @test all(x -> iszero(witness(x)) == heldout.oracle(x), heldout.values)
        end
    end
end

@testitem "Core extension and instantiation forms have typed table witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function table_wiring(positive)
        input, table, skip = CN.InputReference(), CN.ParameterReference(:table),
        CN.ParameterReference(:skip)
        nodes = CN.CompositionPrimitive[
            CN.CompositionPrimitive(:table, :align_input_columns, (table, input)),
            CN.CompositionPrimitive(:input_row, :pair_row, (input,)),
            CN.CompositionPrimitive(
                :equals, :compare_pair_rows, (:table, :input_row, (==))),
            CN.CompositionPrimitive(:wildcards, :align_boolean_grid, (skip, :equals)),
            CN.CompositionPrimitive(:matches, :boolean_or, (:equals, :wildcards))
        ]
        if positive
            push!(nodes,
                CN.CompositionPrimitive(
                    :rows, :reduce_boolean_axis, (:matches, 2, Val(:all))),
                CN.CompositionPrimitive(:result, :reduce_boolean_score, (:rows, Val(:any))))
        else
            push!(nodes,
                CN.CompositionPrimitive(:mismatches, :logical_not, (:matches,)),
                CN.CompositionPrimitive(
                    :rows, :reduce_boolean_axis, (:mismatches, 2, Val(:any))),
                CN.CompositionPrimitive(:result, :reduce_boolean_score, (:rows, Val(:all))))
        end
        ir = CN._checked_primitive_ir(Val(:table_cells), nodes, [:skip, :table])
        return CN.DecodedPrimitiveICN(ir, Dict{Symbol, Any}())
    end
    function binding(rows)
        return (; table = map(value -> isnothing(value) ? 0 : value, rows),
            skip = isnothing.(rows))
    end
    function domain(n)
        return vec([collect(row) for row in Iterators.product(fill(0:2, n)...)])
    end
    function check(
            shape, body, heldout_shape, heldout_body, family, variant, oracle_function)
        @test XCSP3.coverage_entry(family, variant).core_section !== nothing
        function fixture(rows, xml)
            n = size(rows, 2)
            names = ["x$i" for i in 1:n]
            constraint = only(XCSP3.parse_core_constraints("<constraints>$(xml(names))</constraints>"))
            return x -> oracle_function(constraint, Dict(zip(names, x)))
        end
        oracle = fixture(shape, body)
        params = binding(shape)
        candidates = [table_wiring(p) for p in (false, true)]
        learned = learn_icn_composition(candidates, domain(size(shape, 2)), oracle;
            parameters = params, objective = Returns(0), stop_at_first = true)
        @test learned.status in (:feasible, :optimal)
        expected = fixture(heldout_shape, heldout_body)
        reserved = binding(heldout_shape)
        test_inputs = domain(size(heldout_shape, 2))
        @test any(expected, test_inputs) && !all(expected, test_inputs)
        @test all(
            x -> iszero(learned.candidate(x; reserved...)) == expected(x), test_inputs)
    end

    for (form, train, reserved) in (
        (:unary, reshape([0, 2], :, 1), reshape([1], :, 1)),
        (:ordinary, [0 1; 2 0], [1 0 2; 2 1 1]),
        (:short, [0 nothing; nothing 2], [1 nothing 0; nothing 2 1]))
        for polarity in (:positive, :negative)
            variant = Symbol(form, :_, polarity)
            tag = polarity === :positive ? "supports" : "conflicts"
            function xml(rows)
                cell(value) = isnothing(value) ? "*" : string(value)
                content = if size(rows, 2) == 1
                    join(map(cell, vec(rows)), ' ')
                else
                    join(("($(join(map(cell, row), ',')))" for row in eachrow(rows)))
                end
                return names -> "<extension><list>$(join(names, ' '))</list><$tag>$content</$tag></extension>"
            end
            @testset "$variant" begin
                check(train, xml(train), reserved, xml(reserved), :extension, variant,
                    XCSP3.satisfies_extension)
            end
        end
    end

    for (variant, train, reserved, spelling, heldout_spelling, attribute) in (
        (:integer, [0 1], [1 0 2], "0 1", "1 0 2", ""),
        (:compact_integer_values, [0 0 1], [1 1 1 2], "0x2 1", "1x3 2", ""),
        (:posted_integer_solution, [0 nothing 1], [1 nothing 1 2],
            "0 * 1", "1 * 1 2", " type=\"solution\""))
        function xml(values)
            names -> "<instantiation$attribute><list>$(join(names, ' '))</list><values>$values</values></instantiation>"
        end
        @testset "$variant" begin
            check(train, xml(spelling), reserved,
                xml(heldout_spelling), :instantiation, variant,
                XCSP3.satisfies_instantiation)
        end
    end
end

@testitem "Core counting and exception variants have typed ICN witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    filter_values = (:select_membership,)
    unique_values = (:distinct_values,)
    count_values = (:value_count,)
    compare_count = (:scalar_violation,)
    cases = (
        (:count, :constant_values, "count", "values", (0, 1), (-1, 2), 2, 1,
            (filter_values, count_values, compare_count)),
        (:count, :variable_values, "count", "values", (), (), 2, 1,
            (filter_values, count_values, compare_count)),
        (:count, :integer_views, "count", "values", (1, 2), (0, 2), 2, 1,
            ((:absolute_values,), filter_values, count_values, compare_count)),
        (:nvalues, :integer_list, "nValues", "", (), (), 2, 3,
            (unique_values, count_values, compare_count)),
        (:nvalues, :integer_except, "nValues", "except", (0,), (-1,), 2, 3,
            (filter_values, unique_values, count_values, compare_count)),
        (:nvalues, :integer_views, "nValues", "", (), (), 2, 3,
            ((:absolute_values,), unique_values, count_values, compare_count)),
        (:all_equal, :integer_except, "allEqual", "except", (0,), (-1,), 1, 1,
            (filter_values, unique_values, count_values, compare_count)),
        (:all_different, :integer_except, "allDifferent", "except", (0,), (-1,), 0, 0,
            (filter_values, unique_values, count_values, count_values, compare_count))
    )
    function setup(n, variant, tag, extra_tag, values, target)
        variable = variant === :variable_values
        names = ["x$i" for i in 1:n]
        list = variant === :integer_views ? ["abs($name)" for name in names] : names
        extra = isempty(extra_tag) ? "" :
                "<$extra_tag>$(variable ? "v w" : join(values, ' '))</$extra_tag>"
        condition = startswith(tag, "all") ? "" : "<condition>(eq,$target)</condition>"
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><$tag><list>$(join(list, ' '))</list>$extra$condition</$tag></constraints>"))
        evaluate = startswith(tag, "all") ? XCSP3.satisfies_comparison :
                   XCSP3.satisfies_counting
        parameters = isempty(extra_tag) ? (; target) : (; target, values = Set{Int}(values))
        concept(x) = evaluate(rule, Dict(zip(vcat(names, ["v", "w"]), x)))
        bindings = variable ? (; target, values = CN.InputReference((n + 1):(n + 2))) :
                   parameters
        function route(program)
            CN.RoutedComposition(
                program; input = CN.InputReference(1:n), parameters = bindings)
        end
        return parameters, concept, route, variable ? n + 2 : n
    end
    domain(n) = vec([collect(row) for row in Iterators.product(fill(-2:2, n)...)])
    for (family, variant, tag, extra, values, reserved, target, reserved_target, slots) in cases
        @testset "$family $variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            p, concept, route, n = setup(3, variant, tag, extra, values, target)
            candidates = CN.primitive_wiring_candidates(p, slots; max_candidates = 5000)
            learned = learn_icn_composition(map(route, candidates), domain(n), concept;
                objective = Returns(0), stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            _, expected, replay, n = setup(
                4, variant, tag, extra, reserved, reserved_target)
            witness = replay(learned.candidate.component)
            heldout = domain(n)
            @test any(expected, heldout) && !all(expected, heldout)
            @test all(x -> iszero(witness(x)) == expected(x), heldout)
        end
    end
end

@testitem "Core extrema and equality variants have typed ICN witnesses" begin
    using Test
    import XCSP3

    function oracle(tag, n, viewed, target)
        names = ["x$i" for i in 1:n]
        list = viewed ? ["abs($name)" for name in names] : names
        condition = isnothing(target) ? "" : "<condition>(eq,$target)</condition>"
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><$tag><list>$(join(list, ' '))</list>$condition</$tag></constraints>"))
        evaluate = isnothing(target) ? XCSP3.satisfies_comparison :
                   XCSP3.satisfies_connection
        return x -> evaluate(rule, Dict(zip(names, x)))
    end
    pair_slots = ((:all_index_pairs,), (:first_indices,), (:second_indices,),
        (:gather,), (:gather,), (:compare,), (:reduce_boolean_score,))
    extrema_slots = (
        (:exact_minimum, :exact_maximum, :exact_numeric_sum), (:scalar_violation,))
    cases = (
        (:minimum, "minimum", :integer_list, 0, extrema_slots),
        (:minimum, "minimum", :integer_views, 1, extrema_slots),
        (:maximum, "maximum", :integer_list, 0, extrema_slots),
        (:maximum, "maximum", :integer_views, 1, extrema_slots),
        (:all_equal, "allEqual", :integer_list, nothing, pair_slots),
        (:all_equal, "allEqual", :integer_views, nothing, pair_slots),
        (:all_different, "allDifferent", :integer_views, nothing, pair_slots)
    )
    training = vec([collect(row) for row in Iterators.product(fill(-2:2, 3)...)])
    heldout = Iterators.product(fill(-3:3, 4)...)
    for (family, tag, variant, target, base_slots) in cases
        @testset "$family $variant" begin
            @test XCSP3.coverage_entry(family, variant).core_section !== nothing
            viewed = variant === :integer_views
            slots = viewed ? ((:absolute_values,), base_slots...) : base_slots
            parameters = isnothing(target) ? (;) : (; target)
            learned = learn_icn_composition(
                parameters, training, oracle(tag, 3, viewed, target);
                operation_slots = slots, max_structural_candidates = 5000, stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            reserved = isnothing(target) ? (;) : (; target = target + 1)
            expected = oracle(tag, 4, viewed, get(reserved, :target, nothing))
            @test any(row -> expected(collect(row)), heldout)
            @test !all(row -> expected(collect(row)), heldout)
            @test all(heldout) do row
                x = collect(row)
                iszero(learned.candidate(x; reserved...)) == expected(x)
            end
        end
    end
end

@testitem "All three Core ordered forms have typed pair witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function setup(n, variant, fixed)
        variable = variant === :variable_lengths
        names = ["x$i" for i in 1:n]
        lengths = ["d$i" for i in 1:(n - 1)]
        xml = variant === :integer_list ? "" :
              "<lengths>$(join(variable ? lengths : fixed, ' '))</lengths>"
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><ordered><list>$(join(names, ' '))</list>$xml
            <operator>le</operator></ordered></constraints>"""))
        network = CN.learnable_pair_composition(
            variant === :integer_list ? (;) : (; w = zeros(Int, n)))
        bindings = if variable
            refs = (CN.InputReference.((n + 1):(2n - 1))..., 0)
            (; w = CN.ReshapedReference(refs, (n,)))
        elseif variant === :integer_list
            (;)
        else
            (; w = vcat(fixed, 0))
        end
        concept(x) = XCSP3.satisfies_comparison(rule, Dict(zip(vcat(names, lengths), x)))
        function compose_relation(relation)
            selections = variant === :integer_list ?
                         (; pair_indices = :adjacent_index_pairs, relation) :
                         (; pair_indices = :adjacent_index_pairs,
                offset_source = CN.ParameterReference(:w),
                affine = :add_left, relation)
            for block in CN.composition_weight_blocks(network)
                haskey(selections, block.role) || continue
                i = findfirst(isequal(selections[block.role]), network.choices[block.role])
                network.weights[block.range] .= false
                network.weights[block.range[i]] = true
            end
            return CN.RoutedComposition(CN.composition(network);
                input = CN.InputReference(1:n), parameters = bindings)
        end
        return compose_relation, concept, variable ? 2n - 1 : n
    end
    for variant in (:integer_list, :integer_lengths, :variable_lengths)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:ordered, variant).core_section !== nothing
            build, expected, size = setup(3, variant, [1, -1])
            training = vec([collect(row) for row in Iterators.product(fill(-1:1, size)...)])
            options = [build(op) for op in ((>), (<=), (==))]
            learned = learn_icn_composition(options, training, expected;
                objective = Returns(0), stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            @test learned.candidate === options[2]
            replay, heldout, size = setup(4, variant, [-1, 0, 1])
            witness = replay(<=)
            @test all(Iterators.product(fill(-1:1, size)...)) do row
                x = collect(row)
                iszero(witness(x)) == heldout(x)
            end
        end
    end
end

@testitem "Core sum variants have first verified typed ICN witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function oracle(arity, coefficients, condition)
        variables = ["x$i" for i in 1:arity]
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><sum><list>$(join(variables, ' '))</list>$coefficients
            <condition>$condition</condition></sum></constraints>
            """))
        return x -> XCSP3.satisfies_sum(rule, Dict(zip(variables, x)))
    end
    witnesses(arity) = vec([collect(row) for row in Iterators.product(fill(-2:2, arity)...)])
    training = witnesses(3)
    heldout = witnesses(4)
    cases = (
        (:unit_coefficients, (; target = 1), "", "(eq,1)",
            (; target = -1), "", "(eq,-1)", ((:exact_numeric_sum,), (:scalar_violation,))),
        (:integer_coefficients, (; w = [2, -1, 3], target = 2),
            "<coeffs>2 -1 3</coeffs>", "(ge,2)",
            (; target = 1, w = [-2, 3, 1, 4]), "<coeffs>-2 3 1 4</coeffs>", "(ge,1)",
            ((:multiply_aligned,), (:exact_numeric_sum,), (:scalar_violation,))),
        (:repeated_coefficients, (; w = fill(-2, 3), target = 2),
            "<coeffs>-2x3</coeffs>", "(eq,2)",
            (; target = 3, w = fill(-3, 4)), "<coeffs>-3x4</coeffs>", "(eq,3)",
            ((:multiply_aligned,), (:exact_numeric_sum,), (:scalar_violation,))),
        (:interval_condition, (; w = [1, -2, 3], interval = -1:2),
            "<coeffs>1 -2 3</coeffs>", "(in,-1..2)",
            (; interval = 0:2, w = [-1, 3, 1, 2]), "<coeffs>-1 3 1 2</coeffs>", "(in,0..2)",
            ((:multiply_aligned,), (:exact_numeric_sum,), (:scalar_membership_violation,)))
    )
    for (variant, params, coefficients, condition, reserved, reserved_coefficients,
    reserved_condition, slots) in cases
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:sum, variant).core_section !== nothing
            learned = learn_icn_composition(
                params, training, oracle(3, coefficients, condition);
                operation_slots = slots, max_structural_candidates = 500, stop_at_first = true)
            @test learned.status === :feasible
            @test learned.termination === :first_verified
            @test any(node -> node.operation === :exact_numeric_sum,
                CN.composition_ir(learned.candidate).nodes)
            expected = oracle(4, reserved_coefficients, reserved_condition)
            @test all(
                x -> iszero(learned.candidate(x; reserved...)) == expected(x), heldout)
        end
    end
end

@testitem "Core sum binds decision variables and integer expressions to typed ICN" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function choose!(weights, range, index)
        weights[range] .= false
        weights[range[index]] = true
    end
    function candidate(n, variant, target, relation)
        positions = CN.InputReference(1:n)
        views = CN.ViewNode[]
        operations = Symbol[]
        input, bindings = if variant === :variable_coefficients
            positions, (; w = CN.InputReference((n + 1):(2n)), target)
        elseif variant === :scope_views
            for i in 1:n
                push!(views, CN.ViewNode(2, (CN.InputReference(i), 0)))
                push!(operations, isodd(i) ? :eq : :gt)
            end
            CN.ReshapedReference(Tuple(CN.ViewReference.(1:n)), (n,)), (; target)
        else
            for i in 1:n
                ref = CN.InputReference(n + i)
                push!(views, isodd(i) ? CN.ViewNode(1, (ref,)) : CN.ViewNode(2, (ref, 1)))
                push!(operations, isodd(i) ? :abs : :sub)
            end
            w = CN.ReshapedReference(Tuple(CN.ViewReference.(1:n)), (n,))
            positions, (; w, target)
        end
        network = CN.learnable_views(bindings, zeros(Int, 2n); views, input,
            factory = CN.learnable_atomic_composition)
        for block in CN.view_weight_blocks(network)
            block.node > 0 || continue
            index = if block.role === :operation
                findfirst(==(operations[block.node]), views[block.node].operations)
            elseif block.role === :operand2
                2
            else
                1
            end
            choose!(network.weights, block.range, index)
        end
        choices = haskey(bindings, :w) ?
                  (; route = :aggregate, terms = CN.ParameterReference(:w), relation) :
                  (; route = :aggregate, relation)
        weights = view(network.weights, network.child_range)
        for block in CN.composition_weight_blocks(network.child)
            haskey(choices, block.role) || continue
            index = findfirst(
                isequal(choices[block.role]), network.child.choices[block.role])
            choose!(weights, block.range, index)
        end
        return CN.composition(network)
    end
    function oracle(n, variant, target)
        names = ["x$i" for i in 1:(2n)]
        list, coefficients = if variant === :variable_coefficients
            names[1:n], "<coeffs>$(join(names[(n + 1):end], ' '))</coeffs>"
        elseif variant === :scope_views
            [isodd(i) ? "eq(x$i,0)" : "gt(x$i,0)" for i in 1:n], ""
        else
            expressions = [isodd(i) ? "abs(x$(n+i))" : "sub(x$(n+i),1)" for i in 1:n]
            names[1:n], "<coeffs>$(join(expressions, ' '))</coeffs>"
        end
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><sum><list>$(join(list, ' '))</list>$coefficients
            <condition>(eq,$target)</condition></sum></constraints>
            """))
        return x -> XCSP3.satisfies_sum(rule, Dict(zip(names, x)))
    end
    assignments(n) = vec([collect(row) for row in Iterators.product(fill(-1:1, 2n)...)])
    for variant in (:variable_coefficients, :scope_views, :coefficient_views)
        @testset "$variant" begin
            @test XCSP3.coverage_entry(:sum, variant).core_section !== nothing
            options = [candidate(2, variant, 1, relation) for relation in ((>), (==), (!=))]
            learned = learn_icn_composition(options, assignments(2), oracle(2, variant, 1);
                objective = Returns(0), stop_at_first = true)
            @test learned.status in (:feasible, :optimal)
            @test learned.candidate === options[2]
            transferred = candidate(3, variant, 2, (==))
            expected = oracle(3, variant, 2)
            heldout = assignments(3)
            @test any(expected, heldout) && !all(expected, heldout)
            @test all(x -> iszero(transferred(x)) == expected(x), heldout)
        end
    end
end

@testitem "Typed operation slots learn connections between two computed scalars" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function oracle(weights)
        names = ["x$i" for i in eachindex(weights)]
        terms = ["mul($name,$weight)" for (name, weight) in zip(names, weights)]
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><intension>le(add($(join(terms, ','))),add($(join(names, ','))))</intension></constraints>
            """))
        return x -> XCSP3.satisfies_intension(rule, Dict(zip(names, x)))
    end
    slots = ((:multiply_aligned, :add, :subtract), (:exact_numeric_sum,),
        (:exact_numeric_sum,), (:scalar_violation,))
    p = (; a = [3, -2, 4], decoy = 2)
    training = vec([collect(row) for row in Iterators.product(fill(-2:2, 3)...)])
    learned = learn_icn_composition(p, training, oracle(p.a);
        operation_slots = slots, max_structural_candidates = 6000)
    @test learned.status === :optimal
    ir = CN.composition_ir(learned.candidate)
    @test count(node -> node.operation === :exact_numeric_sum, ir.nodes) == 2
    @test any(node -> node.operation === :multiply_aligned, ir.nodes)
    reserved = (; a = [-1, 4, 2, 0], decoy = -2)
    heldout = oracle(reserved.a)
    @test all(Iterators.product(fill(-2:2, 4)...)) do row
        x = collect(row)
        iszero(learned.candidate(x; reserved...)) == heldout(x)
    end
end

@testitem "Typed operation slots learn which pair axis and endpoints to use" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3
    @test XCSP3.coverage_entry(:all_different, :integer_list).core_section !== nothing
    function oracle(arity)
        variables = ["x$i" for i in 1:arity]
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><allDifferent>$(join(variables, ' '))</allDifferent></constraints>"))
        return x -> XCSP3.satisfies_comparison(rule, Dict(zip(variables, x)))
    end
    # All-pairs disequality distinguishes the first and last positions.
    slots = ((:adjacent_index_pairs, :all_index_pairs), (:first_indices, :second_indices),
        (:first_indices, :second_indices), (:gather,), (:gather,), (:compare,),
        (:reduce_boolean_score,))
    training = vec([collect(row) for row in Iterators.product(fill(0:2, 3)...)])
    learned = learn_icn_composition((;), training, oracle(3);
        operation_slots = slots, max_structural_candidates = 2000, stop_at_first = true)
    @test learned.status === :feasible
    @test learned.termination === :first_verified
    @test any(node -> node.operation === :all_index_pairs,
        CN.composition_ir(learned.candidate).nodes)
    heldout = oracle(4)
    @test all(Iterators.product(fill(0:3, 4)...)) do row
        x = collect(row)
        iszero(learned.candidate(x)) == heldout(x)
    end
end

@testitem "Window wiring learns a Core slide and transfers to another stride" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3
    @test XCSP3.coverage_entry(:slide, :integer_intension).core_section !== nothing
    @test XCSP3.coverage_entry(:slide, :linear_offset).core_section !== nothing

    function oracle(arity, stride, target)
        names = ["x$i" for i in 1:arity]
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><slide><list offset="$stride">$(join(names, " "))</list>
            <intension>eq(add(%0,%1),$target)</intension></slide></constraints>
            """))
        return x -> XCSP3.satisfies_slide(rule, Dict(zip(names, x)))
    end
    params = (; window = (1, 2), target = 1)
    training = vec([collect(row) for row in Iterators.product(fill(0:2, 4)...)])
    learned = learn_icn_composition(params, training, oracle(4, 1, 1);
        max_structural_candidates = 1000)
    @test learned.status === :optimal
    @test learned.scope.grammar_exhausted
    @test any(node -> node.operation === :window_totals,
        CN.composition_ir(learned.candidate).nodes)
    heldout = oracle(6, 2, 2)
    @test all(Iterators.product(fill(0:2, 6)...)) do witness
        x = collect(witness)
        iszero(learned.candidate(x; window = (2, 2), target = 2)) == heldout(x)
    end
    slots = (
        (:window_indices,), (:window_totals,), (:compare_scalar,), (:reduce_boolean_score,))
    wired = learn_icn_composition(params, training, oracle(4, 1, 1);
        operation_slots = slots, max_structural_candidates = 100, stop_at_first = true)
    @test wired.status === :feasible
    @test wired.termination === :first_verified
    @test any(
        node -> node.operation === :window_totals, CN.composition_ir(wired.candidate).nodes)
    @test all(Iterators.product(fill(0:2, 6)...)) do witness
        x = collect(witness)
        iszero(wired.candidate(x; window = (2, 2), target = 2)) == heldout(x)
    end
end

@testitem "Window wiring learns to compare two computed operands on one scope" begin
    using Test
    import CompositionalNetworks as CN

    function oracle(x, parameters)
        stride, width = parameters.window
        return all(1:stride:(length(x) - width + 1)) do start
            indices = start:(start + width - 1)
            sum(i -> x[i] * parameters.a[i], indices) <=
            sum(i -> x[i] * parameters.b[i], indices)
        end
    end
    p = (; window = (1, 2), a = [3, 1, 4, 0], b = [1, 3, 1, 2], target = 5)
    training = vec([collect(row) for row in Iterators.product(fill(-1:1, 4)...)])
    learned = learn_icn_composition(p, training, x -> oracle(x, p);
        max_structural_candidates = 10_000)
    @test learned.status === :optimal
    @test learned.scope.grammar_exhausted
    nodes = Dict(node.name => node for node in CN.composition_ir(learned.candidate).nodes)
    @test nodes[:totals].operands[2] == nodes[:rhs_totals].operands[2] == :scopes
    @test Set((nodes[:weights].operands[1].name, nodes[:rhs_weights].operands[1].name)) ==
          Set((:a, :b))
    reserved = (; window = (2, 2), a = [1, 0, 3, 5, 1, 2],
        b = [0, 1, 5, 1, 1, 0], target = 3)
    @test all(Iterators.product(fill(-1:1, 6)...)) do row
        x = collect(row)
        iszero(learned.candidate(x; reserved...)) == oracle(x, reserved)
    end
end

@testitem "One vector signature learns both a weighted sum and a local comparison" begin
    using Test
    import CompositionalNetworks as CN

    weighted(x, weights, target) = sum(x .* weights) == target
    ordered(x) = all(i -> x[i] <= x[i + 1], 1:(length(x) - 1))
    training = vec([collect(row) for row in Iterators.product(fill(-1:2, 3)...)])
    heldout = [collect(row) for row in Iterators.product(fill(-1:1, 4)...)]
    train_parameters = (; a = [2, 3, 5], b = 5)
    heldout_parameters = (; a = [1, 3, 4, 6], b = 4)
    for (parameters, reserved) in ((train_parameters, heldout_parameters),
        ((; b = 5, a = [2, 3, 5]), (; b = 4, a = [1, 3, 4, 6])))
        for (oracle, check, node) in (
            (x -> weighted(x, parameters.a, parameters.b),
                x -> weighted(x, reserved.a, reserved.b), :total),
            (ordered, ordered, :pairs))
            result = learn_icn_composition(parameters, training, oracle;
                max_structural_candidates = 5000)
            @test result.status === :optimal
            @test result.scope.grammar_exhausted
            @test any(step -> step.name === node, CN.composition_ir(result.candidate).nodes)
            @test all(x -> iszero(result.candidate(x; reserved...)) == check(x), heldout)
        end
    end
end

@testitem "A matrix signature learns nested reductions on row and pair axes" begin
    using Test
    import CompositionalNetworks as CN

    function oracle(x, rows)
        return all(
            i -> all(j -> any(row -> x[i] + rows[row, i] <= x[j],
                    axes(rows, 1)),
                (i + 1):length(x)),
            eachindex(x))
    end
    rows = [1 3 2; 3 1 1]
    reserved_rows = [2 3 3 2; 3 1 2 3]
    training = vec([collect(row) for row in Iterators.product(fill(0:4, 3)...)])
    reserved = Iterators.product(fill(0:4, 4)...)
    parameters = (; a = rows, b = (<=), c = 2)
    result = learn_icn_composition(parameters, training, x -> oracle(x, rows);
        max_structural_candidates = 2048)
    @test result.status === :optimal
    @test result.scope.grammar_exhausted
    @test any(step -> step.operation === :reduce_boolean_axis,
        CN.composition_ir(result.candidate).nodes)
    @test all(reserved) do row
        x = collect(row)
        iszero(result.candidate(x; parameters..., a = reserved_rows)) ==
        oracle(x, reserved_rows)
    end
    slots = ((:all_index_pairs,), (:first_indices,), (:second_indices,),
        (:gather_columns,), (:gather,), (:gather,), (:add_pair_values_to_rows,),
        (:pair_row,), (:compare_pair_rows,), (:reduce_boolean_axis,), (:reduce_boolean_score,))
    wired = learn_icn_composition(parameters, training, x -> oracle(x, rows);
        operation_slots = slots, max_structural_candidates = 20_000)
    @test wired.status === :optimal
    @test any(step -> step.operation === :reduce_boolean_axis,
        CN.composition_ir(wired.candidate).nodes)
    @test all(reserved) do row
        x = collect(row)
        iszero(wired.candidate(x; parameters..., a = reserved_rows)) ==
        oracle(x, reserved_rows)
    end
end

@testitem "A mixed signature learns matrix-row aggregation and vector-local wiring" begin
    using Test
    import CompositionalNetworks as CN

    weighted(x, p) = sum(x .* view(p.a, 1, :)) == p.b
    ordered(x, p) = all(i -> x[i] + p.v[i] <= x[i + 1], 1:(length(x) - 1))
    a, b, v = [2 3 5; 4 1 1], 5, [1, -1, 2]
    reserved = (; a = [1 3 4 6; 2 4 2 1], b = 4, v = [1, -1, 2, 0])
    training = vec([collect(row) for row in Iterators.product(fill(-1:2, 3)...)])
    heldout = Iterators.product(fill(-2:2, 4)...)
    for parameters in ((; a, b, v), (; v, b, a))
        for (oracle, operation) in ((weighted, :weights), (ordered, :offset_gather))
            result = learn_icn_composition(
                parameters, training, x -> oracle(x, parameters);
                max_structural_candidates = 5000)
            @test result.status === :optimal
            @test result.scope.grammar_exhausted
            nodes = Dict(node.name => node
            for node in CN.composition_ir(result.candidate).nodes)
            @test haskey(nodes, operation)
            source = nodes[operation].operands[1]
            @test source.name === (operation === :weights ? :a : :v)
            if operation === :weights
                @test source.indices == (1, Colon())
                @test occursin("a[1,", CN.code(result.candidate, :maths))
            end
            @test all(heldout) do row
                x = collect(row)
                iszero(result.candidate(x; reserved...)) == oracle(x, reserved)
            end
        end
    end
end

@testitem "Symbolic wiring rejects equally sized axes from different producers" begin
    using Test
    import CompositionalNetworks as CN

    x = CN.InputReference()
    nodes = CN.CompositionPrimitive[
        CN.CompositionPrimitive(:all_pairs, :all_index_pairs, (x,)),
        CN.CompositionPrimitive(:adjacent, :adjacent_index_pairs, (x,)),
        CN.CompositionPrimitive(:left, :first_indices, (:all_pairs,)),
        CN.CompositionPrimitive(:right, :second_indices, (:adjacent,)),
        CN.CompositionPrimitive(:lhs, :gather, (x, :left, x)),
        CN.CompositionPrimitive(:rhs, :gather, (x, :right, x)),
        CN.CompositionPrimitive(:matches, :compare, (:lhs, :rhs, (==))),
        CN.CompositionPrimitive(:result, :sum, (:matches,))
    ]
    # At length two these pair families happen to have identical runtime shapes.
    @test_throws ArgumentError CN._checked_primitive_ir(Val(:pair), nodes, Symbol[])
    nodes[4] = CN.CompositionPrimitive(:right, :second_indices, (:all_pairs,))
    ir = CN._checked_primitive_ir(Val(:pair), nodes, Symbol[])
    @test CN._evaluate_primitive_ir(ir, [1, 1, 2], (;)) == 1
end

@testitem "Independent matrix bindings compare on a Cartesian row axis" begin
    using Test
    import CompositionalNetworks as CN

    sample = (; a = [1 2; 3 4], b = reshape([4, 3], 1, :))
    template = CN.learnable_atomic_composition(sample)
    desired = (row_operands = :cross_rows, right_matrix = CN.ParameterReference(:b),
        scoped_relation = (<=),
        inner_reduction = :any, outer_reduction = :all)
    for block in CN.composition_weight_blocks(template)
        haskey(desired, block.role) || continue
        index = only(findall(isequal(desired[block.role]), template.choices[block.role]))
        template.weights[block.range] .= false
        template.weights[block.range[index]] = true
    end
    composition = CN.composition(template)
    @test iszero(composition([0, 0]; sample...))
    @test !iszero(composition([0, 0]; sample..., b = reshape([4, 0], 1, :)))
    @test iszero(composition([0, 0, 0]; a = [1 2 3; 3 4 5], b = reshape([4, 3, 5], 1, :)))
    nodes = Dict(node.name => node for node in CN.composition_ir(composition).nodes)
    @test nodes[:row_left].operands[1].name === :a
    @test nodes[:row_right].operands[1].name === :b
end

@testitem "Cross-row wiring learns two independent matrix operands" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function oracle(a, b)
        variables = ["x$i" for i in axes(a, 2)]
        clauses = String[]
        for i in eachindex(variables), j in (i + 1):length(variables)
            terms = ["le(add($(variables[i]),$(a[r, i])),add($(variables[j]),$(b[s, j])))"
                     for r in axes(a, 1) for s in axes(b, 1)]
            push!(clauses, length(terms) == 1 ? only(terms) : "or($(join(terms, ',')))")
        end
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><intension>and($(join(clauses, ',')))</intension></constraints>"))
        return x -> XCSP3.satisfies_intension(rule, Dict(zip(variables, x)))
    end
    a, b = [2 -2 3; -3 1 1], reshape([-3, 0, -1], 1, :)
    reserved_a, reserved_b = [1 3 3 2; 2 2 0 1], reshape([2, 1, 3, 2], 1, :)
    training = vec([collect(row) for row in Iterators.product(fill(-2:2, 3)...)])
    reserved = Iterators.product(fill(-2:2, 4)...)
    heldout_oracle = oracle(reserved_a, reserved_b)
    for (parameters, replay) in (((; a, b), (; a = reserved_a, b = reserved_b)),
        ((; b, a), (; b = reserved_b, a = reserved_a)))
        result = learn_icn_composition(parameters, training, oracle(a, b);
            max_structural_candidates = 1024)
        @test result.status === :optimal
        @test result.scope.grammar_exhausted
        nodes = Dict(node.name => node
        for node in CN.composition_ir(result.candidate).nodes)
        @test nodes[:comparisons].operation === :compare_cross_rows
        @test nodes[:row_left].operands[1].name === :a
        @test nodes[:matrix_right].operands[1].name === :b
        @test all(reserved) do row
            x = collect(row)
            iszero(result.candidate(x; replay...)) == heldout_oracle(x)
        end
    end
end

@testitem "Atomic QUBO search binds typed operands by their witness behavior" begin
    using Test
    import XCSP3

    domains = (0:2, 0:2)
    training = [[1, 3], [2, 1], [1, 2], [2, 2], [3, 1]]
    rule = only(XCSP3.parse_core_constraints("""
        <constraints><sum><list>x y</list><coeffs>2 1</coeffs>
        <condition>(eq,2)</condition></sum></constraints>
        """))
    oracle(index) = XCSP3.satisfies_sum(
        rule, Dict("x" => index[1] - 1, "y" => index[2] - 1))
    for (operands, weight_slot, target_slot) in (
        (([2, 1], [1, 2], 2, 3), 1, 3),
        ((3, [1, 2], 2, [2, 1]), 4, 3))
        learned = learn_qubo_composition(domains, operands, training, oracle)
        @test learned.status === :optimal
        @test learned.candidate.program == (; weight_slot, target_slot)
        candidate = learned.candidate
        for pair in ([1, 1], [2, 3], [3, 2], [3, 3])
            bits = zeros(Int, size(candidate.matrix, 1))
            for i in eachindex(pair)
                bits[candidate.variables[i][pair[i]]] = 1
            end
            energy = sum(bits .* (candidate.matrix * bits)) + candidate.offset
            @test iszero(energy) == oracle(pair)
        end
    end
end

@testitem "A symbolic bridge composition transfers under the XCSP3 order oracle" begin
    using Test
    import ConstraintProgrammingExtensions as CPE
    import QUBOConstraints as QC
    import XCSP3

    function order_oracle(arity)
        names = ["x$i" for i in 1:arity]
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><ordered><list>$(join(names, " "))</list><operator>le</operator>
            </ordered></constraints>
            """))
        return x -> XCSP3.satisfies_comparison(rule, Dict(zip(names, x)))
    end
    @test XCSP3.coverage_entry(:ordered, :integer_list).core_section !== nothing
    import MathOptInterface as MOI
    const XCSP3CPE = Base.get_extension(XCSP3, :XCSP3CPEExt)
    signature = MOI.VectorAffineFunction{Int}
    training = [[a, b, c] for a in -1:1 for b in -1:1 for c in -1:1]
    training_oracle = order_oracle(3)
    result = learn_bridge_composition(signature, training, training_oracle;
        max_clauses = 1, stop_at_first = true)
    @test result.status === :feasible
    @test result.termination === :first_verified
    domains = (-1:1, -1:1, -1:1)
    qubo = learn_qubo_composition(domains, (), [word .+ 2 for word in training],
        word -> training_oracle(word .- 2); family = :pair, stop_at_first = true)
    @test qubo.status === :feasible
    @test qubo.termination === :first_verified
    oracle = order_oracle(4)
    model = MOI.Utilities.Model{Int}()
    variables = MOI.add_variables(model, 4)
    rows = Base.get_extension(
        ConstraintLearning, :ConstraintLearningMOIExt).composition_constraints(
        result.candidate, MOI.VectorOfVariables(variables))
    for (f, s) in rows
        MOI.add_constraint(model, f, s)
    end
    encoding = QC.materialize_atomic_qubo(qubo.candidate.program, ntuple(_ -> -1:1, 4), ())
    @test sum(length, encoding.variables) == size(encoding.matrix, 1)
    for row in Iterators.product(fill(-1:1, 4)...)
        witness = collect(row)
        expected = oracle(witness)
        lookup(variable) = witness[variable.value]
        accepts = all(rows) do (f, s)
            value = MOI.Utilities.eval_variables(lookup, f)
            return s isa MOI.EqualTo ? value == s.value :
                   s isa MOI.LessThan ? value <= s.upper : value >= s.lower
        end
        @test accepts == expected
        bits = zeros(Int, size(encoding.matrix, 1))
        for i in eachindex(witness)
            bits[encoding.variables[i][witness[i] + 2]] = 1
        end
        energy = sum(bits .* (encoding.matrix * bits)) + encoding.offset
        @test energy >= 0
        @test iszero(energy) == expected
    end
end

@testitem "Pair QUBO learns locality and transfers across domain and arity" begin
    using Test
    import QUBOConstraints as QC
    import XCSP3

    function pair_oracle(domains)
        names = ["x$i" for i in eachindex(domains)]
        predicates = ["le($(names[i]),add($(names[i+1]),1))" for i in 1:(length(names) - 1)]
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><intension>and($(join(predicates, ',')))</intension></constraints>"))
        return positions -> XCSP3.satisfies_intension(rule,
            Dict(name => domain[position]
            for (name, domain, position) in zip(names, domains, positions)))
    end
    domains = ((0, 1, 3, 4), (0, 1, 3, 4), (0, 1, 3, 4))
    training = [collect(row)
                for row in Iterators.product((eachindex(d) for d in domains)...)]
    heldout_domains = ((-1, 1, 4), (0, 1, 5), (0, 2, 4), (-2, 0, 3))
    oracle = pair_oracle(heldout_domains)
    for (operands, slot) in (((3, 1), 2), ((1, 3), 1))
        result = learn_qubo_composition(
            domains, operands, vec(training), pair_oracle(domains);
            family = :pair)
        @test result.status === :optimal
        program = result.candidate.program
        @test program.scope === :adjacent
        @test program.coordinate === :value
        @test program.operand_slot == slot
        candidate = QC.materialize_atomic_qubo(program, heldout_domains, operands)
        for positions in Iterators.product((eachindex(d) for d in heldout_domains)...)
            bits = zeros(Int, size(candidate.matrix, 1))
            for i in eachindex(positions)
                bits[candidate.variables[i][positions[i]]] = 1
            end
            @test iszero(sum(bits .* (candidate.matrix * bits)) + candidate.offset) ==
                  oracle(positions)
        end
    end
end

@testitem "Pair QUBO learns which aligned vector supplies XCSP3 order lengths" begin
    using Test
    import QUBOConstraints as QC
    import XCSP3

    function order_oracle(domains, lengths)
        names = ["x$i" for i in eachindex(domains)]
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><ordered><list>$(join(names, " "))</list>
            <lengths>$(join(lengths[1:(end-1)], " "))</lengths><operator>le</operator></ordered></constraints>
            """))
        return positions -> XCSP3.satisfies_comparison(rule,
            Dict(name => domain[position]
            for (name, domain, position) in zip(names, domains, positions)))
    end
    domains = ((0, 1, 2, 4, 5), (0, 2, 3, 5, 6), (0, 1, 4, 5, 7))
    training = [[a, b, c] for a in 1:5 for b in 1:5 for c in 1:5]
    target, decoy = ([1, 2, 0], [2, 1, 1])
    heldout_domains = (-1:1, 0:2, 1:3, 2:4)
    heldout_target, heldout_decoy = ([1, 0, 2, 0], [0, 2, 0, 0])
    oracle = order_oracle(heldout_domains, heldout_target)
    for (operands, heldout, slot) in (
        ((target, decoy), (heldout_target, heldout_decoy), 1),
        ((decoy, target), (heldout_decoy, heldout_target), 2))
        result = learn_qubo_composition(
            domains, operands, training, order_oracle(domains, target))
        @test result.status === :optimal
        @test result.candidate.program.operand_slot == slot
        @test result.candidate.program.operand_side === :left
        @test result.candidate.program.coordinate === :value
        encoding = QC.materialize_atomic_qubo(
            result.candidate.program, heldout_domains, heldout)
        for positions in Iterators.product(fill(1:3, 4)...)
            bits = zeros(Int, size(encoding.matrix, 1))
            for i in eachindex(positions)
                bits[encoding.variables[i][positions[i]]] = 1
            end
            @test iszero(sum(bits .* (encoding.matrix * bits)) + encoding.offset) ==
                  oracle(positions)
        end
    end
end

@testitem "An event signature learns row roles and transfers to a larger arity" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function scheduling_oracle(names, durations, heights)
        rule = only(XCSP3.parse_core_constraints("""
            <constraints><cumulative><origins>$(join(names, " "))</origins>
            <lengths>$(join(durations, " "))</lengths><heights>$(join(heights, " "))</heights>
            <condition>(le,3)</condition></cumulative></constraints>
            """))
        return starts -> XCSP3.satisfies_scheduling(rule, Dict(zip(names, starts)))
    end
    training = [[a, b] for a in 0:3 for b in 0:3]
    oracle = scheduling_oracle(["a", "b"], [2, 1], [3, 2])
    reserved = scheduling_oracle(["a", "b", "c"], [2, 1, 1], [3, 2, 1])
    matrices = ([2 1; 3 2], [3 2; 2 1])
    reserved_matrices = ([2 1 1; 3 2 1], [3 2 1; 2 1 1])
    for (duration_row, (pair_vars, test_rows)) in enumerate(zip(
        matrices, reserved_matrices))
        parameters = (; pair_vars, op = (<=), val = 3)
        result = learn_icn_composition(
            parameters, training, oracle; max_structural_candidates = 2048)
        @test result.status === :optimal
        @test result.scope.grammar_exhausted
        ir = CN.composition_ir(result.candidate)
        nodes = Dict(node.name => node for node in ir.nodes)
        @test nodes[:endpoint_operand].operands[2] == duration_row
        @test nodes[:magnitude].operands[2] == 3 - duration_row
        @test nodes[:events].operation === :concatenate
        @test nodes[:load_deltas].operation === :sum_groups
        for starts in ([0, 0, 2], [0, 2, 2], [2, 1, 1], [1, 1, 3])
            score = result.candidate(starts; pair_vars = test_rows, op = (<=), val = 3)
            @test iszero(score) == reserved(starts)
        end
    end

    # Split the aligned operands into separate slots, then put distractors first.
    parameters = (; a = 9, b = [3 2], c = (>=), d = [2 1], e = 3, f = (<=))
    result = learn_icn_composition(
        parameters, training, oracle; max_structural_candidates = 8192)
    @test result.status === :optimal
    @test result.scope.grammar_exhausted
    nodes = Dict(node.name => node for node in CN.composition_ir(result.candidate).nodes)
    @test nodes[:endpoint_operand].operands[1].name === :d
    @test nodes[:magnitude].operands[1].name === :b
    @test nodes[:residuals].operands[2].name === :f
    @test nodes[:residuals].operands[3].name === :e
    heldout = (; parameters..., b = [3 2 1], d = [2 1 1])
    for row in Iterators.product(fill(0:3, 3)...)
        starts = collect(row)
        @test iszero(result.candidate(starts; heldout...)) == reserved(starts)
    end
end

@testitem "An unparameterized vector learns a pair composition from Core witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import XCSP3

    function distinct_oracle(arity)
        names = ["x$i" for i in 1:arity]
        rule = only(XCSP3.parse_core_constraints(
            "<constraints><allDifferent>$(join(names, " "))</allDifferent></constraints>"))
        return x -> XCSP3.satisfies_comparison(rule, Dict(zip(names, x)))
    end
    training = [[a, b, c] for a in 0:2 for b in 0:2 for c in 0:2]
    fitted = learn_icn_composition(
        (;), training, distinct_oracle(3); max_structural_candidates = 128)
    @test fitted.status === :optimal
    nodes = Dict(node.name => node for node in CN.composition_ir(fitted.candidate).nodes)
    @test nodes[:pairs].operation === :all_index_pairs
    @test nodes[:left_gather].operation === nodes[:right_gather].operation === :gather
    @test nodes[:comparison].operation === :compare
    oracle = distinct_oracle(4)
    for row in Iterators.product(fill(0:3, 4)...)
        witness = collect(row)
        @test iszero(fitted.candidate(witness)) == oracle(witness)
    end
end
