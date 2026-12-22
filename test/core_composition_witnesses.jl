@testitem "XCSP3-core has replayable composition witnesses" begin
    using Test
    import CompositionalNetworks as CN
    import ConstraintCommons as CC
    import XCSP3
    import QUBOConstraints
    import QUBOConstraints: binary_tables_qubo
    using LinearAlgebra: dot

    witnessed = Set{Tuple{Symbol, Symbol}}()
    function coverage_case!(family, variant)
        entry = XCSP3.coverage_entry(family, variant)
        push!(witnessed, (family, variant))
        return entry
    end

    function select_operations!(network, operations)
        weights = falses(length(parent(network.weights)))
        offset = 0
        for (layer, op) in zip(network.layers, operations)
            position = findfirst(==(op), collect(keys(layer.fn)))
            weights[offset + position] = true
            offset += length(layer.fn)
        end
        compact_weights = view(weights, only(parentindices(network.weights)))
        @test CN.apply!(network, compact_weights)
        return network
    end
    function selected_network(parameters, layers, operations)
        network = CN.ICN(;
            parameters = collect(keys(parameters)), parameter_values = parameters,
            layers, connection = UInt32.(eachindex(layers)))
        return select_operations!(network, operations)
    end
    row_network(parameters, first_operation, last_operation) = selected_network(
        parameters, [
            CN.PairedMap, CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
        (first_operation, :id, :sum, :sum, last_operation))

    function output_selection!(network, selected)
        outputs = only(b.range
        for b in CN.composition_weight_blocks(network)
        if b.component == 0 && b.role === :outputs)
        weights = copy(network.weights)
        weights[outputs] .= selected
        @test CN.apply!(network, weights)
        return network
    end

    decode(body) = only(XCSP3.parse_core_constraints("<constraints>$body</constraints>"))
    assignments(n, domain) = vec([collect(x)
                                  for x in Iterators.product(ntuple(_ -> domain, n)...)])
    function first_witness(candidates, values, accepts, concept)
        result = learn_composition(
            identity, (guide, grammar, remaining) -> first(remaining),
            accepts, _ -> 0, concept, candidates, values; stop_at_first = true)
        @test result.status === :feasible
        @test result.termination === :first_verified
        @test result.evaluations == 2
        @test !isempty(result.counterexamples)
        return result.candidate
    end

    function view_grammar(slots, arity, changed, operators;
            arities = map(slot -> length(last(slot)), slots), wirings = ((),),
            input = CN.ReshapedReference((CN.ViewReference(length(slots)),), (1,)),
            bindings = (; op = (==), val = 1), runtime = (;),
            child_operations = (:id, :sum, :sum, :condition_residual))
        views = [CN.ViewNode(n, sources) for (n, (_, sources)) in zip(arities, slots)]
        network = CN.learnable_views(bindings, zeros(Int, arity); views, input, runtime)
        select_operations!(network.child, child_operations)
        choice_weights = copy(network.weights)
        choice_weights[network.child_range] .= network.child.weights
        blocks = CN.view_weight_blocks(network)
        function choose!(weights, i, role, choice)
            range = only(b.range for b in blocks if b.node == i && b.role === role)
            weights[range] .= false
            weights[range[choice]] = true
        end
        for (i, (op, _)) in enumerate(slots)
            choose!(choice_weights, i, :operation, findfirst(==(op), views[i].operations))
            for j in 1:(views[i].arity)
                choose!(choice_weights, i, Symbol("operand", j), j)
            end
        end
        function instantiate(op, wiring)
            weights = copy(choice_weights)
            choose!(
                weights, changed, :operation, findfirst(==(op), views[changed].operations))
            for (node, operands) in wiring
                for (j, choice) in enumerate(operands)
                    choose!(weights, node, Symbol("operand", j), choice)
                end
            end
            @test CN.apply!(network, weights)
            return CN.composition(network)
        end
        return [instantiate(op, wiring) for wiring in wirings for op in operators]
    end

    @testset "Intension replays exact arithmetic and conditional expression views" begin
        x, y, z = (CN.InputReference(i) for i in 1:3)
        node(i) = CN.ViewReference(i)
        # A slot lists the operand sources in the candidate's desired order.
        cases = (
            (:integer_inline, "lt(add(x,y),z)", false,
                ((:add, (x, y)), (:lt, (node(1), z))), (1, :sub, :mul),
                (-2:2, -2:2, -2:2), ([big(2)^80, 1, big(2)^80 + 1],)),
            (:integer_wrapped, "eq(abs(x),y)", true,
                ((:abs, (x,)), (:eq, (node(1), y))), (1, :id, :neg),
                (-2:2, -2:2, 0:0), ([-big(2)^80, big(2)^80, 0],)),
            (:piecewise_linear_integer, "eq(if(lt(x,0),neg(x),x),y)", false,
                ((:lt, (x, 0)), (:neg, (x,)),
                    (:if, (node(1), node(2), x)), (:eq, (node(3), y))),
                (2, :id, :abs), (-2:2, 0:2, 0:0), ([-big(2)^80, big(2)^80, 0],)),
            (:nonzero_variable_integer_divisor, "eq(div(x,y),z)", false,
                ((:div, (x, y)), (:eq, (node(1), z))), (1, :rem, :mul),
                (-3:3, [-2, -1, 1, 2], -3:3), ([-big(2)^81 - 1, 2, -big(2)^80],)),
            (:integer_nonlinear_products, "eq(mul(x,y),z)", false,
                ((:mul, (x, y)), (:eq, (node(1), z))), (1, :add, :sub),
                (-2:2, -2:2, -4:4), ([big(2)^80 + 1, 2, big(2)^81 + 2],)),
            (:bounded_integer_exponent, "eq(pow(x,y),z)", false,
                ((:pow, (x, y)), (:eq, (node(1), z))), (1, :mul, :add),
                (-2:2, 0:3, -8:8), ([big(2)^80 + 1, 2, (big(2)^80 + 1)^2],))
        )
        for (variant, expression, wrapped, slots, (changed, first_op, last_op), domains, reserved) in cases
            @test coverage_case!(:intension, variant).core_section !== nothing
            body = wrapped ? "<function>$expression</function>" : expression
            rule = decode("<intension>$body</intension>")
            grammar = view_grammar(
                slots, 3, changed, (first_op, slots[changed][1], last_op))
            correct = grammar[2]
            values = vec([collect(row) for row in Iterators.product(domains...)])
            function oracle(values)
                XCSP3.satisfies_intension(rule, Dict(zip(["x", "y", "z"], values)))
            end
            witness = first_witness(
                grammar, values, (candidate, values) -> iszero(candidate(values)), oracle)
            @test witness === correct
            @test count(oracle, values) in 1:(length(values) - 1)
            for values in reserved
                @test iszero(witness(values)) == oracle(values)
                modified = copy(values)
                target = variant in (:integer_wrapped, :piecewise_linear_integer) ? 2 : 3
                modified[target] += 1
                @test iszero(witness(modified)) == oracle(modified)
            end
            if variant === :nonzero_variable_integer_divisor
                @test witness([42, 0, 0]) > 0
                @test_throws DivideError oracle([42, 0, 0])
            end
        end
    end

    @testset "Extension reconstructs concrete tables with exact cell bindings" begin
        layers = [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison]
        cell_check = CN.composition(selected_network((; op = (==), val = 0), layers,
            (:id, :sum, :first_or_zero, :condition_residual)))
        function tests(cell)
            isnothing(cell) && return ()
            if cell isa Tuple
                lower, upper = cell
                return (isnothing(lower) ? nothing : ((>=), lower),
                    isnothing(upper) ? nothing : ((<=), upper))
            elseif cell isa AbstractVector
                return ((in, cell),)
            end
            return (((==), cell),)
        end
        function row_component(row)
            checks = CN.RoutedComposition[]
            for (position, cell) in enumerate(row), condition in tests(cell)
                isnothing(condition) && continue
                op, val = condition
                push!(checks,
                    CN.RoutedComposition(cell_check;
                        input = CN.InputReference(position:position), parameters = (;
                            op, val)))
            end
            return CN.RoutedComposition(CN.AdditiveComposition(checks...); parameters = (;))
        end
        function grammar(table)
            (; list, entries, positive) = table.arguments
            rows = Tuple(row_component(length(list) == 1 ? (entry,) : entry)
            for entry in entries)
            supports = CN.GroupedComposition(
                rows...; reduction = :count, reduction_op = (>=), reduction_val = 1)
            conflicts = CN.GroupedComposition(
                rows...; reduction = :count, reduction_op = (==), reduction_val = 0)
            universal = CN.GroupedComposition(rows...; reduction = :forall_sum)
            candidates = positive ? [conflicts, supports, universal] :
                         [supports, conflicts, universal]
            return candidates, map(_ -> nothing, rows)
        end

        wide = big(2)^80
        alphabet = [-2, 0, 1, 2, wide - 1, wide, wide + 1, wide + 2, wide + 3]
        forms = (
            (:unary_positive, :unary_negative, "x", "-2..0 $wide..$(wide + 2)"),
            (:ordinary_positive, :ordinary_negative, "x y", "(-2,1)($wide,$(wide + 1))"),
            (:short_positive, :short_negative, "x y", "($wide,*)(*,$(wide + 2))"),
            (:compressed_positive, :compressed_negative,
                "x y", "({-2,$wide},1)(1,{0,2})(*,{})"),
            (:unbounded_unary_positive, :unbounded_unary_negative,
                "x", "-infinity..-2 $wide..+infinity")
        )
        for (positive_variant, negative_variant, scope, rows) in forms
            for (tag, variant) in (
                ("supports", positive_variant), ("conflicts", negative_variant))
                @testset "$variant" begin
                    table = decode("<extension><list>$scope</list><$tag>$rows</$tag></extension>")
                    entry = coverage_case!(:extension, variant)
                    @test entry.core_section !== nothing || entry.full_section !== nothing
                    candidates, row_parameters = grammar(table)
                    names = table.arguments.list
                    domain = assignments(length(names), alphabet)
                    oracle(word) = XCSP3.satisfies_extension(table, Dict(zip(names, word)))
                    accepts(candidate, word) = iszero(Base.invokelatest(
                        candidate, word; pair_vars = row_parameters))
                    @test count(oracle, domain) in 1:(length(domain) - 1)
                    @test first_witness(candidates, domain, accepts, oracle) ===
                          candidates[2]
                end
            end
        end

        for rows in ("", "(*,*)"), tag in ("supports", "conflicts")
            table = decode("<extension><list>x x</list><$tag>$rows</$tag></extension>")
            candidates, row_parameters = grammar(table)
            for value in (0, wide)
                expected = XCSP3.satisfies_extension(table, Dict("x" => value))
                @test iszero(Base.invokelatest(
                    candidates[2], [value, value]; pair_vars = row_parameters)) == expected
            end
        end
    end

    @testset "DistDifferent learned from tables transfers to Golomb rulers" begin
        sources = ntuple(CN.InputReference, 4)
        node(i) = CN.ViewReference(i)
        slots = ((:sub, sources), (:abs, (node(1),)), (:sub, sources),
            (:abs, (node(3),)), (:ne, (node(2), node(4))))
        pairs = [(i, j) for i in 1:4 for j in (i + 1):4]
        wirings = [((1, pairs[i]), (3, pairs[j]))
                   for i in eachindex(pairs) for j in (i + 1):length(pairs)]
        operators = (:lt, :gt, :ne, :eq)
        grammar = view_grammar(slots, 4, 5, operators; arities = (2, 1, 2, 1, 2), wirings)
        correct_wiring = findfirst(==(((1, (1, 2)), (3, (3, 4)))), wirings)
        expected = grammar[(correct_wiring - 1) * length(operators) + findfirst(
            ==(:ne), operators)]
        @test length(grammar) == 60
        predicate = decode("<intension>ne(dist(a,b),dist(c,d))</intension>")
        assignment(x) = Dict(zip(["a", "b", "c", "d"], x))
        rows = assignments(4, 0:2)
        different(x) = abs(x[1] - x[2]) != abs(x[3] - x[4])
        accepts(candidate, x) = iszero(candidate(x))
        for (tag, positive) in (("supports", true), ("conflicts", false))
            table_rows = sort!([x for x in rows if different(x) == positive]; by = Tuple)
            tuples = join("(" * join(x, ",") * ")" for x in table_rows)
            table = decode("<extension><list>a b c d</list><$tag>$tuples</$tag></extension>")
            oracle(x) = XCSP3.satisfies_extension(table, assignment(x))
            function fit(examples)
                [count(example -> accepts(candidate, example.input) != example.feasible,
                     examples)
                 for candidate in grammar]
            end
            propose(scores, _, remaining) = argmin(i -> scores[i], remaining)
            result = learn_composition(
                fit, propose, accepts, _ -> 0, oracle, grammar, rows;
                seed_indices = [1])
            @test result.status === :optimal
            @test result.termination === :exhausted
            @test result.evaluations == length(grammar)
            @test length(result.counterexamples) >= 2
            @test result.candidate === expected
            for x in assignments(4, [-4, -3, 3, 4])
                @test accepts(result.candidate, x) ==
                      XCSP3.satisfies_intension(predicate, assignment(x))
            end

            for (n, upper, example) in ((4, 7, [0, 1, 4, 6]), (5, 11, [0, 1, 4, 9, 11]))
                pairs = [(i, j) for i in 1:n for j in (i + 1):n]
                comparisons = (CN.RoutedComposition(result.candidate;
                                   input = CN.InputReference([pairs[i]..., pairs[j]...]), parameters = (;))
                for i in eachindex(pairs) for j in (i + 1):length(pairs))
                ruler = CN.AdditiveComposition(comparisons...)
                ruler_oracle(x) = allunique([x[j] - x[i] for (i, j) in pairs])
                @test iszero(ruler(example))
                for tail in Iterators.product(ntuple(_ -> 1:upper, n - 1)...)
                    issorted(tail) && allunique(tail) || continue
                    x = [0, tail...]
                    @test iszero(ruler(x)) == ruler_oracle(x)
                end
            end
        end
    end

    @testset "One language composition handles regular automata and layered MDDs" begin
        wide = big(2)^80
        names = ["x", "y", "z"]
        scope = "<list>$(join(names, " "))</list>"
        dfa = decode("<regular>$scope<transitions>(a,0,a)(a,1,b)(b,1,b)</transitions>" *
                     "<start>a</start><final>b</final></regular>")
        nfa = decode("<regular>$scope<transitions>(a,0,b)(a,0,c)(b,1,f)(c,0,g)(f,1,f)(g,0,g)</transitions>" *
                     "<start>a</start><final>f g</final></regular>")
        mdd = decode("<mdd>$scope<transitions>(r,$wide,b)(b,1,two)(two,1,t)" *
                     "(r,$(wide + 1),c)(c,0,three)(three,0,t)</transitions></mdd>")
        deterministic = CC.Automaton(
            Dict((s, label) => t for (s, label, t) in dfa.arguments.transitions),
            dfa.arguments.start, dfa.arguments.final)
        nondeterministic = CC.NondeterministicAutomaton(nfa.arguments.transitions,
            nfa.arguments.start, nfa.arguments.final)
        diagram = CC.MDD(mdd.arguments.transitions)

        layers = [
            CN.Language, CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison]
        language_network(operation) = selected_network(
            (; language = deterministic), layers,
            (operation, :id, :sum, :sum, :id))
        distance_network = language_network(:distance)
        distance = CN.composition(distance_network)
        candidates = [CN.composition(language_network(:reject)), distance,
            CN.composition(language_network(:accept))]
        incremental = CN.incremental_composition(distance_network)
        @test incremental isa CN.LanguageDistanceComposition

        binary_words = assignments(3, 0:1)
        wide_words = vec([collect(word)
                          for word in Iterators.product((wide, wide + 1), 0:1, 0:1)])
        for (relation, variant, language, words, expected_words, held_out) in (
            (dfa, :deterministic, deterministic, binary_words,
                [(0, 0, 1), (0, 1, 1), (1, 1, 1)], [[2, 0, 0], [1, 0, 1]]),
            (nfa, :nondeterministic, nondeterministic, binary_words,
                [(0, 0, 0), (0, 1, 1)], [[2, 1, 0], [1, 1, 1]]),
            (mdd, :layered_integer, diagram, wide_words,
                [(wide, 1, 1), (wide + 1, 0, 0)], [[wide - 1, 1, 1], [wide + 2, 0, 0]]))
            @test coverage_case!(relation.semantic, variant).core_section !== nothing
            prepared = XCSP3.prepare_language_constraint(relation)
            function concept(word)
                XCSP3.satisfies_language_constraint(prepared, Dict(zip(names, word)))
            end
            accepts(candidate, word) = iszero(Base.invokelatest(candidate, word; language))
            @test Set(Tuple.(filter(concept, words))) == Set(expected_words)
            @test first_witness(candidates, words, accepts, concept) === distance

            state = CN.incremental_state(incremental, first(words); language)
            for word in Iterators.flatten((words, held_out))
                expected_cost = minimum(count(pair -> pair[1] != pair[2],
                                            zip(word, accepted))
                for accepted in expected_words)
                @test Base.invokelatest(distance, word; language) == expected_cost
                @test iszero(expected_cost) == concept(word)
                for (i, label) in pairs(word)
                    CN.incremental_update!(state, i, label)
                end
                @test CN.incremental_value(state) == expected_cost
            end
        end
    end

    @testset "AllDifferent compares whole lists or checks every row and column" begin
        mismatch = row_network((; pair_vars = [0, 0], op = (>=), val = 1),
            :aligned_not_equal, :condition_residual)
        bindings = ((; dim = CN.ParameterReference(:dim), op = (>=), val = 1),)
        list_network(repetition; reduction = :forall_sum) = CN.composition(CN.ComposedICN([
            CN.ICNComponent(
            mismatch; bindings, repetitions = (repetition,), reductions = (reduction,))]))
        all_pairs = list_network(:row_pairs)
        list_candidates = [list_network(:adjacent_rows), all_pairs,
            list_network(:row_pairs; reduction = :exists_min)]
        lists = decode("<allDifferent><list>a b</list><list>c d</list><list>e f</list></allDifferent>")
        values = assignments(6, 0:1)
        flat_lists(x) = x[[1, 3, 5, 2, 4, 6]]
        list_oracle(x) = XCSP3.satisfies_comparison(
            lists, Dict(zip(["a", "b", "c", "d", "e", "f"], x)))
        @test first_witness(list_candidates, values,
            (candidate, x) -> iszero(candidate(flat_lists(x); dim = (3, 2))), list_oracle) ===
              all_pairs
        @test coverage_case!(:all_different_lists, :integer_tuples).core_section !== nothing

        duplicates = selected_network(
            (;), [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
            (:count_equal_right, :sum, :sum, :id))
        axis(repetition) = CN.ICNComponent(duplicates; repetitions = (repetition,),
            bindings = ((; dim = CN.ParameterReference(:dim)),))
        rows, columns = axis(:rows), axis(:columns)
        both = CN.composition(CN.ComposedICN([rows, columns]))
        matrix_candidates = [CN.composition(CN.ComposedICN([rows])), both,
            CN.composition(CN.ComposedICN([columns]))]
        matrix = decode("<allDifferent><matrix>(a,b)(c,d)(e,f)</matrix></allDifferent>")
        matrix_oracle(x) = XCSP3.satisfies_comparison(
            matrix, Dict(zip(["a", "b", "c", "d", "e", "f"], x)))
        @test first_witness(matrix_candidates, assignments(6, 0:2),
            (candidate, x) -> iszero(candidate(flat_lists(x); dim = (3, 2))), matrix_oracle) ===
              both
        @test coverage_case!(:all_different_matrix, :integer_matrix).core_section !==
              nothing
        @test occursin("count_equal_right", CN.code(both, :maths))
    end

    @testset "Lex selects the first unequal entry and retains exact integer ordering" begin
        leaf = selected_network((; pair_vars = [0, 0], op = (<=), val = 0),
            [CN.PairedMap, CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
            (:aligned_comparison, :nonzero, :sum, :first_or_zero, :condition_residual))
        bindings = ((;
            dim = CN.ParameterReference(:dim), op = CN.ParameterReference(:op), val = 0),)
        axis(repetition; reduction = :forall_sum) = CN.ICNComponent(leaf;
            bindings, repetitions = (repetition,), reductions = (reduction,))
        rows, columns = axis(:adjacent_rows), axis(:adjacent_columns)
        row_order = CN.composition(CN.ComposedICN([rows]))
        both_axes = CN.composition(CN.ComposedICN([rows, columns]))
        column_order = CN.composition(CN.ComposedICN([columns]))
        weak_rows = CN.composition(CN.ComposedICN([axis(
            :adjacent_rows; reduction = :exists_min)]))
        # A non-square case distinguishes row and column scopes. Wide values
        # exercise lex ordering without subtracting or narrowing the entries.
        n = big(2)^80
        values = assignments(6, [n, n + 1])
        flatten(x) = x[[1, 3, 5, 2, 4, 6]]
        names = ["a", "b", "c", "d", "e", "f"]
        for (tag, op) in (("le", (<=)), ("lt", (<)), ("ge", (>=)), ("gt", (>)))
            lists = decode("<lex><list>a b</list><list>c d</list><list>e f</list><operator>$tag</operator></lex>")
            matrix = decode("<ordered><matrix>(a,b)(c,d)(e,f)</matrix><operator>$tag</operator></ordered>")
            accepts(candidate, x) = iszero(candidate(flatten(x); dim = (3, 2), op))
            oracle(rule, x) = XCSP3.satisfies_comparison(rule, Dict(zip(names, x)))
            @test first_witness([weak_rows, row_order, both_axes], values, accepts,
                x -> oracle(lists, x)) === row_order
            @test first_witness([row_order, both_axes, column_order], values, accepts,
                x -> oracle(matrix, x)) === both_axes
            @test coverage_case!(:lex_lists, :integer_tuples).core_section !== nothing
            @test coverage_case!(:lex_matrix, :integer_matrix).core_section !== nothing
        end
        @test occursin("aligned_comparison", CN.code(both_axes, :maths))
    end

    @testset "Ordered applies each length before comparing the adjacent positions" begin
        layers = [
            CN.PairedMap, CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison]
        stencil(front, aggregate) = CN.composition(selected_network(
            (; pair_vars = [0, 0, 0],
                op = (<=), val = 0), layers,
            (front, :condition_residuals, :sum, aggregate, :id)))
        directed = stencil(:adjacent_left_affine_margins, :sum)
        candidates = [stencil(:id, :sum), directed,
            stencil(:adjacent_left_affine_margins, :count_zero)]
        names = ["x", "y", "z", "d", "e"]
        words = assignments(5, -2:2)
        function qualifies(source, domain, lengths, op)
            concept(word) = XCSP3.satisfies_comparison(source, Dict(zip(names, word)))
            function accepts(candidate, word)
                iszero(Base.invokelatest(candidate, view(word, 1:3);
                    pair_vars = lengths(word), op, val = 0))
            end
            @test first_witness(candidates, domain, accepts, concept) === directed
            for word in ([typemax(Int), -1, 0, 1, -1], [typemin(Int), 1, 0, -1, 1],
                [big(2)^80 + 1, big(2)^80, big(2)^80 - 1, -1, -1])
                @test accepts(directed, word) == concept(word)
            end
        end
        for (relation, op, shorthand, variant_case) in (
            ("le", (<=), "increasing", :case_increasing),
            ("lt", (<), "strictlyIncreasing", :case_strictly_increasing),
            ("ge", (>=), "decreasing", :case_decreasing),
            ("gt", (>), "strictlyDecreasing", :case_strictly_decreasing))
            @testset "$relation" begin
                for (variant, xml, lengths) in (
                    (:integer_list, "", _ -> [0, 0, 0]),
                    (:integer_lengths, "<lengths>1 -1</lengths>", _ -> [1, -1, 0]),
                    (:variable_lengths, "<lengths>d e</lengths>",
                        word -> [word[4], word[5], 0]))
                    @test coverage_case!(:ordered, variant).core_section !== nothing
                    source = decode("<ordered><list>x y z</list>$xml<operator>$relation</operator></ordered>")
                    qualifies(source, words, lengths, op)
                end
                @test coverage_case!(:ordered, variant_case).full_section !== nothing
                compact = decode("<ordered case=\"$shorthand\">x y z</ordered>")
                qualifies(compact, words, _ -> [0, 0, 0], op)
            end
        end
    end

    @testset "Scalar equality and difference handle exclusions and integer views" begin
        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        comparison(filter, aggregate) = CN.composition(selected_network(
            (; vals = [0], op = (==), val = 0), layers,
            (filter, :count_equal_right, :sum, aggregate, :condition_residual)))
        count_distinct = comparison(:id, :count_zero)
        count_duplicates = comparison(:id, :sum)
        distinct_without_exceptions = comparison(:filter_ne_vals, :count_zero)
        duplicates_without_exceptions = comparison(:filter_ne_vals, :sum)
        wide = big(2)^80
        wide_words = assignments(3, (wide, wide + 1, wide + 2))
        signed_words = assignments(3, -2:2)
        x, y, z = CN.InputReference.(1:3)
        views = ((:abs, (x,)),)
        inputs = CN.ReshapedReference((CN.ViewReference(1), y, z), (3,))
        names = ["x", "y", "z"]
        for (family, tag, unfiltered, filtered, wrong, aggregate, op, val) in (
            (:all_equal, "allEqual", count_distinct, distinct_without_exceptions,
                count_duplicates, :count_zero, (<=), 1),
            (:all_different, "allDifferent", count_duplicates,
                duplicates_without_exceptions,
                count_distinct, :sum, (==), 0))
            for (variant, except, candidates) in (
                (:integer_list, "", [wrong, unfiltered, filtered]),
                (:integer_except, "<except>$wide</except>", [unfiltered, filtered, wrong]))
                @testset "$family / $variant" begin
                    source = decode("<$tag><list>x y z</list>$except</$tag>")
                    @test coverage_case!(family, variant).core_section !== nothing
                    concept(word) = XCSP3.satisfies_comparison(
                        source, Dict(zip(names, word)))
                    accepts(candidate, word) = iszero(Base.invokelatest(
                        candidate, word; vals = (wide,), op, val))
                    @test any(concept, wide_words)
                    @test first_witness(candidates, wide_words, accepts, concept) ===
                          candidates[2]
                end
            end
            @testset "$family / integer_views" begin
                source = decode("<$tag><list>abs(x) y z</list></$tag>")
                @test coverage_case!(family, :integer_views).core_section !== nothing
                candidates = view_grammar(views, 3, 1, (:id, :abs, :neg); input = inputs,
                    bindings = (; op, val), child_operations = (
                        :count_equal_right, :sum, aggregate, :condition_residual))
                concept(word) = XCSP3.satisfies_comparison(source, Dict(zip(names, word)))
                accepts(candidate, word) = iszero(candidate(word))
                @test first_witness(candidates, signed_words, accepts, concept) ===
                      candidates[2]
                for word in wide_words
                    shifted = [-word[1], word[2], word[3]]
                    @test accepts(candidates[2], shifted) == concept(shifted)
                end
            end
        end
    end

    @testset "Core allDifferent ranks equivalent ICN and QUBO formulations" begin
        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        scopes = [(1, 2), (2, 3), (1, 3)]
        names = ["x", "y", "z"]
        rows = assignments(3, 0:2)
        indexed_rows = [row .+ 1 for row in rows]
        for except_zero in (false, true)
            except = except_zero ? "<except>0</except>" : ""
            source = decode("<allDifferent><list>x y z</list>$except</allDifferent>")
            concept(row) = XCSP3.satisfies_comparison(source, Dict(zip(names, row)))
            indexed_concept(row) = concept(row .- 1)

            parameters = (; vals = (0,), op = (==), val = 0)
            filter = except_zero ? :filter_ne_vals : :id
            leaf = CN.composition(selected_network(parameters, layers,
                (filter, :count_equal_right, :sum, :sum, :condition_residual)))
            function routed(scope)
                CN.RoutedComposition(
                    leaf; input = CN.InputReference(collect(scope)), parameters)
            end
            pairs = map(routed, scopes)
            icn_compact = CN.AdditiveComposition(routed(1:3))
            icn_pairwise = CN.AdditiveComposition(pairs...)
            icn_incomplete = CN.AdditiveComposition(pairs[1:2]...)
            cost(candidate) = length(candidate.components)

            limited = learn_icn_composition(
                [icn_pairwise, icn_incomplete, icn_compact], rows, concept;
                objective = cost, max_evaluations = 1)
            @test limited.status === :feasible && limited.termination === :evaluation_limit
            @test limited.candidate === icn_pairwise && limited.score == 3
            icn = learn_icn_composition([icn_pairwise, icn_incomplete, icn_compact],
                rows, concept; objective = cost)
            @test icn.status === :optimal && icn.termination === :exhausted
            @test icn.completed_evaluations == 3 && !isempty(icn.counterexamples)
            @test icn.candidate === icn_compact && icn.score == 1

            # A position is one-based, so position 1 represents source value 0.
            conflicts = [(i, i) for i in (except_zero ? (2:3) : (1:3))]
            supports = [(i, j) for i in 1:3 for j in 1:3 if (i, j) ∉ conflicts]
            allowed = [(i, j) in supports for i in 1:3, j in 1:3]
            tables = [(; scope, allowed) for scope in scopes]
            sizes = fill(3, length(names))
            qubo_compact = binary_tables_qubo(sizes, tables)
            qubo_incomplete = binary_tables_qubo(sizes, tables[1:2])
            # Use generic support selectors for one pair and direct conflict
            # penalties for the other two, keeping auxiliary enumeration small.
            max_auxiliary_bits = 7
            qubo_mixed = QUBOConstraints.forbidden_tables_qubo(sizes,
                [(; scope, conflicts) for scope in scopes[2:3]];
                supports = [(; scope = first(scopes), supports)], max_auxiliary_bits)
            mixed_check = learn_qubo_composition(
                [qubo_mixed], indexed_rows, indexed_concept; max_auxiliary_bits)
            @test mixed_check.status === :optimal
            @test mixed_check.score == length(supports) == (except_zero ? 7 : 6)
            qubo = learn_qubo_composition([qubo_compact, qubo_incomplete, qubo_mixed],
                indexed_rows, indexed_concept; max_auxiliary_bits)
            @test qubo.status === :optimal && qubo.termination === :exhausted
            @test qubo.completed_evaluations == 3 && !isempty(qubo.counterexamples)
            @test qubo.candidate === qubo_compact && qubo.score == 0
        end
    end

    @testset "Instantiation preserves value order and ignores posted wildcards" begin
        wide = big(2)^80
        leaf = row_network((; pair_vars = [0, 0, 0]), :aligned_not_equal, :id)
        comparison = CN.composition(leaf)
        function aligned(order, repetition)
            binding = (; pair_vars = CN.ParameterReference(:pair_vars, order))
            part = CN.ICNComponent(leaf; bindings = (binding,), repetitions = (repetition,))
            return CN.composition(CN.ComposedICN([part]))
        end
        checked = aligned(1:3, :present_pairs)
        reordered = aligned(3:-1:1, :present_pairs)
        unmasked = aligned(1:3, :once)
        words = assignments(3, (wide, wide + 1, wide + 2))
        cases = (
            (:integer,
                decode("<instantiation><list>x y z</list>" *
                       "<values>$wide $(wide + 1) $(wide + 2)</values></instantiation>")),
            (:compact_integer_values,
                only(XCSP3.parse_instance("""
<instance format="XCSP3" type="CSP">
  <variables><array id="a" size="[3]">$wide..$(wide + 2)</array></variables>
  <constraints><instantiation><list>a[]</list>
    <values>$(wide)x2 $(wide + 1)</values></instantiation></constraints>
</instance>
""").constraints)),
            (:posted_integer_solution,
                decode("<instantiation type=\"solution\"><list>x y z</list>" *
                       "<values>$wide * $(wide + 1)</values></instantiation>"))
        )
        for (variant, source) in cases
            @testset "$variant" begin
                @test coverage_case!(:instantiation, variant).core_section !== nothing
                (; list, values) = source.arguments
                concept(word) = XCSP3.satisfies_instantiation(source, Dict(zip(list, word)))
                accepts(candidate, word) = iszero(candidate(word; pair_vars = values))
                @test count(concept, words) ==
                      (variant === :posted_integer_solution ? 3 : 1)
                candidates = variant === :posted_integer_solution ?
                             [unmasked, checked, reordered] : [reordered, checked, unmasked]
                @test first_witness(candidates, words, accepts, concept) === checked

                fixed = findall(!isnothing, values)
                comparisons = map(fixed) do i
                    CN.RoutedComposition(comparison; input = CN.InputReference(i:i),
                        parameters = (; pair_vars = [values[i]]))
                end
                compact = CN.AdditiveComposition(CN.RoutedComposition(
                    checked; parameters = (; pair_vars = values)))
                separate = CN.AdditiveComposition(comparisons...)
                incomplete = CN.AdditiveComposition(comparisons[1:(end - 1)]...)
                icns = [separate, incomplete, compact]
                objective(candidate) = length(candidate.components)
                budgeted = learn_icn_composition(
                    icns, words, concept; objective, max_evaluations = 1)
                @test budgeted.status === :feasible &&
                      budgeted.termination === :evaluation_limit
                @test budgeted.candidate === separate && budgeted.score == length(fixed) > 1
                icn = learn_icn_composition(icns, words, concept; objective)
                @test icn.status === :optimal && icn.termination === :exhausted
                @test icn.completed_evaluations == length(icns) &&
                      !isempty(icn.counterexamples)
                @test icn.candidate === compact && icn.score == 1

                # Translate posted values into their positions in the declared
                # domain. Wildcards contribute neither exclusions nor selectors.
                positions = [Int(values[i] - wide) + 1 for i in fixed]
                conflicts = [(; scope = (i,),
                                 conflicts = [(k,) for k in 1:3 if k != position])
                             for (i, position) in zip(fixed, positions)]
                supports = [(; scope = (i,), supports = [(position,)])
                            for (i, position) in zip(fixed, positions)]
                sizes = fill(3, length(list))
                max_auxiliary_bits = 3
                unary = QUBOConstraints.forbidden_tables_qubo(
                    sizes, conflicts; max_auxiliary_bits)
                omitted = QUBOConstraints.forbidden_tables_qubo(
                    sizes, conflicts[1:(end - 1)]; max_auxiliary_bits)
                generic = QUBOConstraints.finite_tables_qubo(sizes, supports)
                indexed_words = assignments(length(list), 1:3)
                indexed_concept(word) = concept(wide .+ (word .- 1))
                generic_check = learn_qubo_composition(
                    [generic], indexed_words, indexed_concept; max_auxiliary_bits)
                @test generic_check.status === :optimal &&
                      generic_check.score == length(fixed)
                qubos = [unary, omitted, generic]
                qubo = learn_qubo_composition(
                    qubos, indexed_words, indexed_concept; max_auxiliary_bits)
                @test qubo.status === :optimal && qubo.termination === :exhausted
                @test qubo.completed_evaluations == length(qubos) &&
                      !isempty(qubo.counterexamples)
                @test qubo.candidate === unary && qubo.score == 0
            end
        end
        unconstrained = decode("<instantiation type=\"solution\"><list>x y z</list>" *
                               "<values>* * *</values></instantiation>")
        for word in words
            @test XCSP3.satisfies_instantiation(unconstrained, Dict{String, Int}())
            @test iszero(checked(word; pair_vars = unconstrained.arguments.values))
        end
    end

    @testset "Minimum and maximum reduce exact values and scalar views" begin
        layers = [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison]
        reduction(operation) = CN.composition(selected_network((; op = (==), val = 0),
            layers, (:id, :sum, operation, :condition_residual)))
        smallest, largest, total = reduction(:minimum), reduction(:maximum), reduction(:sum)
        x, y, z, target = CN.InputReference.(1:4)
        scalar_views = ((:abs, (x,)),)
        inputs = CN.ReshapedReference((CN.ViewReference(1), y, z), (3,))
        names = ["x", "y", "z", "t"]
        wide = big(2)^80
        words = assignments(4, (-2, -1, 0, 1, 2))
        large_words = assignments(4, (wide - 1, wide, wide + 1))
        for (family, opposite, expected) in (
            (:minimum, largest, smallest), (:maximum, smallest, largest))
            @testset "$family" begin
                scalar = decode("<$family><list>x y z</list><condition>(eq,t)</condition></$family>")
                @test coverage_case!(family, :integer_list).core_section !== nothing
                scalar_oracle(word) = XCSP3.satisfies_connection(
                    scalar, Dict(zip(names, word)))
                candidates = [opposite, expected, total]
                accepts(candidate, word) = iszero(Base.invokelatest(
                    candidate, view(word, 1:3);
                    op = (==), val = word[4]))
                @test first_witness(candidates, large_words, accepts, scalar_oracle) ===
                      expected

                with_view = decode("<$family><list>abs(x) y z</list><condition>(eq,t)</condition></$family>")
                @test coverage_case!(family, :integer_views).core_section !== nothing
                view_oracle(word) = XCSP3.satisfies_connection(
                    with_view, Dict(zip(names, word)))
                view_candidates = view_grammar(scalar_views, 4, 1, (:id, :abs, :neg);
                    input = inputs, bindings = (; op = (==), val = target),
                    child_operations = (:id, :sum, family, :condition_residual))
                @test first_witness(
                    view_candidates, words, (candidate, word) -> iszero(candidate(word)),
                    view_oracle) === view_candidates[2]
                for word in large_words
                    shifted = [-word[1], word[2], word[3], word[4]]
                    @test iszero(view_candidates[2](shifted)) == view_oracle(shifted)
                end
            end
        end
    end

    @testset "Ranked extrema distinguish any, first and last with exact index bases" begin
        function rank_candidate(operands, index, lower, rank, origin)
            slots = Tuple{Symbol, Tuple}[]
            function emit(operation, left, right)
                push!(slots, (operation, (left, right)))
                return CN.ViewReference(length(slots))
            end
            weak_order, strict_order = lower ? (:le, :lt) : (:ge, :gt)
            matches = map(eachindex(operands)) do i
                tests = [emit(:eq, index, origin + i - 1)]
                for j in eachindex(operands)
                    i == j && continue
                    strict = (rank === :first && j < i) || (rank === :last && j > i)
                    push!(tests,
                        emit(strict ? strict_order : weak_order, operands[i], operands[j]))
                end
                return reduce((left, right) -> emit(:and, left, right), tests)
            end
            reduce((left, right) -> emit(:or, left, right), matches)
            return only(view_grammar(slots, 4, length(slots), (:or,)))
        end

        x, y, z, index = CN.InputReference.(1:4)
        wide = big(2)^80
        names = ["x", "y", "z", "i"]
        alphabet = (wide - 1):(wide + 1)
        for (lower, family, tag) in ((true, :minimum_arg, "minimumArg"),
                (false, :maximum_arg, "maximumArg")),
            (origin, operands, scope) in (
                (-2, (x, y, z), "x y z"), (wide, (x, y, x), "x y x"))

            domain = vec([BigInt[a, b, c, i]
                          for a in alphabet, b in alphabet, c in alphabet,
            i in (origin - 1):(origin + 3)])
            ranks = (:any, :first, :last)
            candidates = map(
                rank -> rank_candidate(operands, index, lower, rank, origin), ranks)
            for (position, rank) in enumerate(ranks)
                @testset "$family / $rank / $origin" begin
                    source = decode("<$tag rank=\"$rank\"><list startIndex=\"$origin\">$scope</list>" *
                                    "<condition>(eq,i)</condition></$tag>")
                    @test coverage_case!(family, rank).full_section !== nothing
                    concept(word) = XCSP3.satisfies_connection(
                        source, Dict(zip(names, word)))
                    accepts(candidate, word) = iszero(candidate(word))
                    proposal = [candidates[mod1(position + 1, 3)], candidates[position],
                        candidates[mod1(position + 2, 3)]]
                    @test first_witness(proposal, domain, accepts, concept) ===
                          candidates[position]
                end
            end
        end
    end

    @testset "List element checks membership and routes an exact index" begin
        wide = big(2)^80
        alphabet = (wide - 1):(wide + 1)
        words = assignments(4, alphabet)
        names = ["x", "y", "z", "v"]
        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        member_network(filter) = CN.composition(selected_network(
            (; filter_val = 0, op = (>=), val = 1),
            layers, (filter, :id, :sum, :count_elements, :condition_residual)))
        contains, unfiltered = member_network(:filter_equal_filter_val), member_network(:id)
        source = decode("<element><list>x y x</list><value>v</value></element>")
        @test coverage_case!(:element, :member).core_section !== nothing
        concept(word) = XCSP3.satisfies_connection(source, Dict(zip(names, word)))
        accepts_member(candidate, word) = iszero(Base.invokelatest(
            candidate, word[[1, 2, 1]];
            filter_val = word[4], op = (>=), val = 1))
        @test first_witness(
            [unfiltered, contains, unfiltered], words, accepts_member, concept) === contains

        leaf = selected_network((; id = 1, op = (==), val = 0), layers,
            (:filter_elem, :id, :sum, :sum, :condition_residual))
        function indexed(repetition, reduction; id = CN.ParameterReference(:id))
            bindings = ((; id, index_base = CN.ParameterReference(:index_base),
                op = CN.ParameterReference(:op), val = CN.ParameterReference(:val)),)
            part = CN.ICNComponent(
                leaf; bindings, repetitions = (repetition,), reductions = (reduction,))
            return CN.composition(CN.ComposedICN([part]))
        end
        selected = indexed(:at_index, :exists_min)
        candidates = [
            indexed(:at_index, :forall_sum), selected, indexed(:once, :forall_sum; id = 1)]
        for (variant, list, tail, op, entries) in (
            (:indexed_variables, "x y z", "<condition>(le,v)</condition>",
                (<=), word -> view(word, 1:3)),
            (:indexed_values, "$wide $(wide + 1) $(wide - 1)",
                "<condition>(ne,v)</condition>", (!=),
                _ -> [wide, wide + 1, wide - 1]),
            (:legacy_value, "x y x", "<value>v</value>", (==), word -> word[[1, 2, 1]]))
            @testset "$variant" begin
                @test coverage_case!(:element, variant).core_section !== nothing
                for origin in (0, -2, typemax(Int), wide)
                    source = decode("<element><list startIndex=\"$origin\">$list</list><index>i</index>$tail</element>")
                    first_index = big(origin)
                    indices = (first_index - 1):(first_index + 3)
                    domain = [(; word, index) for word in words for index in indices]
                    function oracle(input)
                        XCSP3.satisfies_connection(source,
                            Dict(zip([names; "i"], [input.word; input.index])))
                    end
                    function accepts(candidate, input)
                        iszero(candidate(entries(input.word);
                            id = input.index, index_base = origin, op, val = input.word[4]))
                    end
                    @test any(oracle, domain)
                    @test first_witness(candidates, domain, accepts, oracle) === selected
                    for index in (typemin(Int), typemax(Int))
                        input = (; word = first(words), index)
                        @test accepts(selected, input) == oracle(input)
                    end
                end
            end
        end
    end

    @testset "Matrix element routes a single coordinate and rejects missing scopes" begin
        leaf = selected_network((; id = 1, op = (==), val = 0),
            [CN.SimpleFilter, CN.Transformation,
                CN.Arithmetic, CN.Aggregation, CN.Comparison],
            (:filter_elem, :id, :sum, :sum, :condition_residual))
        function coordinate(
                repetition, reduction; id = CN.ParameterReference(:id), index_base = 0)
            bindings = ((; dim = (2, 2), id, index_base,
                op = CN.ParameterReference(:op), val = CN.ParameterReference(:val)),)
            part = CN.ICNComponent(
                leaf; bindings, repetitions = (repetition,), reductions = (reduction,))
            return CN.composition(CN.ComposedICN([part]))
        end
        guarded = coordinate(:at_coordinate, :exists_min)
        candidates = [coordinate(:at_coordinate, :forall_sum),
            guarded, coordinate(:once, :forall_sum; id = 1)]
        for (variant, entries, body, op) in (
            (:integer_matrix, "(a,b)(c,d)", "<condition>(le,v)</condition>", (<=)),
            (:integer_matrix_values, "(0,1)(1,0)", "<condition>(eq,v)</condition>", (==)),
            (:legacy_matrix_value, "(a,b)(c,d)", "<value>v</value>", (==)))
            rule = decode("<element><matrix>$entries</matrix><index>i j</index>$body</element>")
            values = [(; cells, i, j, v) for cells in assignments(4, 0:1)
                      for i in -1:2 for j in -1:2 for v in 0:1]
            function accepts(candidate, input)
                matrix = entries == "(a,b)(c,d)" ? input.cells[[1, 3, 2, 4]] : [0, 1, 1, 0]
                return iszero(candidate(matrix; id = (input.i, input.j), op, val = input.v))
            end
            function oracle(input)
                XCSP3.satisfies_connection(rule,
                    Dict(
                        "a" => input.cells[1], "b" => input.cells[2], "c" => input.cells[3],
                        "d" => input.cells[4], "i" => input.i, "j" => input.j, "v" => input.v))
            end
            @test first_witness(candidates, values, accepts, oracle) === guarded
            @test count(oracle, values) in 1:(length(values) - 1)
            @test coverage_case!(:element, variant).core_section !== nothing
        end
        origin = typemax(Int)
        source = decode("<element><matrix startRowIndex=\"$origin\" startColIndex=\"-2\">(1,2)(3,4)</matrix>" *
                        "<index>i j</index><value>v</value></element>")
        offset = coordinate(:at_coordinate, :exists_min; index_base = (origin, -2))
        for i in (typemin(Int), origin - 1, origin, big(origin) + 1, big(origin) + 2),
            j in -3:0, v in 1:4

            expected = XCSP3.satisfies_connection(
                source, Dict("i" => i, "j" => j, "v" => v))
            @test iszero(offset([1, 3, 2, 4]; id = (i, j), op = (==), val = v)) == expected
        end
    end

    @testset "Circuit combines permutation, orbit and active size" begin
        layers = [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison]
        function primitive(transform, aggregate, comparison)
            network = selected_network((; op = (>=), val = 2), layers,
                (transform, :sum, aggregate, comparison))
            return CN.composition(network)
        end
        predecessors = primitive(:predecessor_counts, :count_zero, :id)
        orbit = primitive(:orbit_exclusion_indicators, :sum, :id)
        active_size = primitive(:nonfixed_indicators, :sum, :condition_residual)
        complete = CN.AdditiveComposition(predecessors, orbit, active_size)
        ignore_orbit = CN.AdditiveComposition(predecessors, active_size)
        ignore_size = CN.AdditiveComposition(predecessors, orbit)
        native = CN.incremental_composition(complete)
        @test native isa CN.FunctionalGraphComposition
        names = ["a", "b", "c", "d", "n"]
        list = "<list>a b c d</list>"
        wide = big(2)^80
        shifted = "<list startIndex=\"$wide\">a b c d</list>"
        cases = (
            (:inline_list, "a b c d", 0, nothing),
            (:list, list, 0, nothing),
            (:constant_size, list * "<size>3</size>", 0, 3),
            (:variable_size, list * "<size>n</size>", 0, :variable),
            (:shifted_list, shifted, wide, nothing),
            (:shifted_constant_size, shifted * "<size>3</size>", wide, 3),
            (:shifted_variable_size, shifted * "<size>n</size>", wide, :variable)
        )
        function normalized(word, origin)
            return map(view(word, 1:4)) do label
                position = big(label) - origin + 1
                return 1 <= position <= 4 ? Int(position) : 0
            end
        end
        for (variant, xml, origin, size) in cases
            @testset "$variant" begin
                @test coverage_case!(:circuit, variant).core_section !== nothing
                source = decode("<circuit>$xml</circuit>")
                oracle(word) = XCSP3.satisfies_circuit(source, Dict(zip(names, word)))
                op = isnothing(size) ? (>=) : (==)
                target(word) = isnothing(size) ? 2 : size === :variable ? word[5] : size
                successors = assignments(4, (origin - 1):(origin + 4))
                domain = [[labels; n] for labels in successors
                          for n in (size === :variable ? (0:5) : (0:0))]
                accepts(candidate, word) = iszero(Base.invokelatest(candidate,
                    normalized(word, origin); op, val = target(word)))
                weak = isnothing(size) ? ignore_orbit : ignore_size
                @test any(oracle, domain)
                @test first_witness(
                    [weak, complete, predecessors], domain, accepts, oracle) === complete
                for values in ((1, 0, 3, 2), (0, 1, 2, 3), (1, 2, 0, 3), (-1, 2, 0, 3))
                    word = [origin .+ collect(values); 3]
                    @test accepts(native, word) == oracle(word)
                end
            end
        end

        source = decode("<circuit><list>a b c d</list><size>3</size></circuit>")
        values = [2, 3, 1, 4]
        state = CN.incremental_state(native, values; op = (==), val = 3)
        for position in eachindex(values), replacement in 0:4
            changed = copy(values)
            changed[position] = replacement
            word = [changed .- 1; 0]
            expected = XCSP3.satisfies_circuit(source, Dict(zip(names, word)))
            change = (; position, old_value = values[position], new_value = replacement)
            @test iszero(CN.incremental_candidate_value!(state, (change,))) == expected
            @test CN.incremental_value(state) == 0.0 && state.values == values
        end
        function temporary_allocations(state, changes)
            CN.incremental_candidate_value!(state, changes)
            return @allocated CN.incremental_candidate_value!(state, changes)
        end
        @test temporary_allocations(
            state, ((; position = 1, old_value = 2, new_value = 1),)) == 0
    end

    @testset "Channel composes exact indexed equalities and Boolean selection" begin
        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        indexed_leaf = selected_network((; id = 1, op = (==), val = 0), layers,
            (:filter_elem, :id, :sum, :sum, :condition_residual))
        function inverse_rows(source_width, target)
            rows = map(1:source_width) do position
                binding = (; id = CN.InputReference(position),
                    index_base = CN.ParameterReference(:target_origin), op = (==),
                    val = CN.ParameterReference(:source_indices, position))
                CN.ICNComponent(indexed_leaf; inputs = (CN.InputReference(target),),
                    bindings = (binding,), repetitions = (:at_index,), reductions = (:exists_min,))
            end
            complete = CN.composition(CN.ComposedICN(rows))
            incomplete = CN.composition(CN.ComposedICN(rows[1:(end - 1)]))
            return [incomplete, complete, incomplete]
        end
        involution = inverse_rows(3, 1:3)
        equal_inverse = inverse_rows(2, 3:4)
        partial_inverse = inverse_rows(2, 3:5)
        wide = big(2)^80
        cases = (
            (:involution, "<list>a b c</list>", ["a", "b", "c"], 3, 3, 0, 0, involution),
            (:inline_involution, "a b c", ["a", "b", "c"], 3, 3, 0, 0, involution),
            (:shifted_involution,
                "<list startIndex=\"$wide\">a b c</list>", ["a", "b", "c"],
                3, 3, wide, wide, involution),
            (:equal_inverse, "<list>a b</list><list>x y</list>", ["a", "b", "x", "y"],
                2, 2, 0, 0, equal_inverse),
            (:partial_inverse, "<list>a b</list><list>x y z</list>",
                ["a", "b", "x", "y", "z"],
                2, 3, 0, 0, partial_inverse),
            (:shifted_inverse,
                "<list startIndex=\"-3\">a b</list><list startIndex=\"$wide\">x y z</list>",
                ["a", "b", "x", "y", "z"], 2, 3, -3, wide, partial_inverse)
        )
        for (variant, xml, names, source_width, target_width, source_origin, target_origin, candidates) in cases
            @testset "$variant" begin
                entry = coverage_case!(:channel, variant)
                @test entry.core_section !== nothing || entry.full_section !== nothing
                source = decode("<channel>$xml</channel>")
                forward = (target_origin - 1):(target_origin + target_width)
                reverse = (source_origin - 1):(source_origin + source_width)
                domains = (ntuple(_ -> forward, source_width)...,
                    ntuple(_ -> reverse, length(names) - source_width)...)
                words = vec([collect(word) for word in Iterators.product(domains...)])
                source_indices = source_origin:(source_origin + source_width - 1)
                concept(word) = XCSP3.satisfies_channel(source, Dict(zip(names, word)))
                accepts(candidate, word) = iszero(candidate(
                    word; target_origin, source_indices))
                @test any(concept, words)
                @test first_witness(candidates, words, accepts, concept) === candidates[2]
                if variant in (:partial_inverse, :shifted_inverse)
                    unreferenced = [target_origin + 2, target_origin + 1,
                        big(2)^90, source_origin + 1, source_origin]
                    @test concept(unreferenced)
                    @test accepts(candidates[2], unreferenced)
                end
            end
        end

        binding = (;
            id = CN.InputReference(4), index_base = CN.ParameterReference(:origin),
            op = (==), val = 1)
        selected = CN.ICNComponent(indexed_leaf; inputs = (CN.InputReference(1:3),),
            bindings = (binding,), repetitions = (:at_index,), reductions = (:exists_min,))
        input = (CN.InputReference(1:3),)
        total = selected_network((; op = (==), val = 1),
            [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
            (:id, :sum, :sum, :condition_residual))
        binary = selected_network((; vals = [0, 1]), layers,
            (:filter_ne_vals, :id, :sum, :count_elements, :id))
        total_guard = CN.ICNComponent(
            total; inputs = input, bindings = ((; op = (==), val = 1),))
        binary_guard = CN.ICNComponent(
            binary; inputs = input, bindings = ((; vals = [0, 1]),))
        weak = CN.composition(CN.ComposedICN([selected, total_guard]))
        complete = CN.composition(CN.ComposedICN([selected, total_guard, binary_guard]))
        for (variant, origin) in (
            (:boolean_selection, 0), (:shifted_boolean_selection, wide))
            entry = coverage_case!(:channel, variant)
            @test entry.core_section !== nothing || entry.full_section !== nothing
            source = decode("<channel><list startIndex=\"$origin\">a b c</list><value>i</value></channel>")
            words = vec([collect(word)
                         for word in Iterators.product(
                -1:2, -1:2, -1:2, (origin - 1):(origin + 3))])
            function concept(word)
                XCSP3.satisfies_channel(source, Dict(zip(["a", "b", "c", "i"], word)))
            end
            accepts(candidate, word) = iszero(candidate(word; origin))
            @test any(concept, words)
            @test first_witness([weak, complete, weak], words, accepts, concept) ===
                  complete
        end
    end

    @testset "Sum composes exact weighted terms, interval tests and integer views" begin
        x, y, z, w = CN.InputReference.(1:4)
        wide = big(2)^80
        words = assignments(4, BigInt[-2, -1, 0, 1, 2])
        names = ["x", "y", "z", "w"]
        compile(operation) = CN.composition(row_network(
            (; pair_vars = [1, 1], op = (==), val = 0),
            operation, :condition_residual))
        weighted, wrong = compile(:prod), compile(:aligned_not_equal)
        direct = [wrong, weighted, wrong]
        pair(first, second) = CN.ReshapedReference((first, second), (2,))
        scope_views = view_grammar(((:eq, (x, 0)), (:gt, (y, 0))), 4, 2, (:lt, :gt, :ge);
            input = pair(CN.ViewReference(1), CN.ViewReference(2)),
            bindings = (; op = (==), val = z))
        coefficient_views = view_grammar(
            ((:abs, (z,)), (:sub, (w, 1))), 4, 2, (:add, :sub, :mul);
            input = CN.InputReference(1:2),
            bindings = (; pair_vars = pair(CN.ViewReference(1), CN.ViewReference(2)),
                op = (value, interval) -> !(value in interval), val = -1:1),
            child_operations = (:prod, :id, :sum, :sum, :condition_residual))
        cases = (
            (:unit_coefficients, "<list>x y</list><condition>(le,z)</condition>",
                word -> (; pair_vars = [1, 1], op = (<=), val = word[3]), direct, words),
            (:integer_coefficients,
                "<list>x y</list><coeffs>2 -1</coeffs><condition>(ge,0)</condition>",
                _ -> (; pair_vars = [2, -1], op = (>=), val = 0), direct, words),
            (:repeated_coefficients,
                "<list>x y</list><coeffs>-2x2</coeffs><condition>(eq,z)</condition>",
                word -> (; pair_vars = [-2, -2], op = (==), val = word[3]), direct, words),
            (:interval_condition,
                "<list>x y</list><coeffs>1 -1</coeffs><condition>(in,$wide..$wide)</condition>",
                _ -> (; pair_vars = [1, -1], op = in, val = wide:wide), direct,
                vec([BigInt[a, b, 0, 0] for a in (wide - 1):(wide + 1), b in -1:1])),
            (:variable_coefficients,
                "<list>x y</list><coeffs>z w</coeffs><condition>(eq,0)</condition>",
                word -> (; pair_vars = view(word, 3:4), op = (==), val = 0), direct, words),
            (:scope_views, "<list>eq(x,0) gt(y,0)</list><condition>(eq,z)</condition>",
                nothing, scope_views, words),
            (:coefficient_views,
                "<list>x y</list><coeffs>abs(z) sub(w,1)</coeffs><condition>(notin,-1..1)</condition>",
                nothing, coefficient_views, words)
        )
        for (variant, xml, parameters, candidates, domain) in cases
            @testset "$variant" begin
                source = decode("<sum>$xml</sum>")
                @test coverage_case!(:sum, variant).core_section !== nothing
                concept(word) = XCSP3.satisfies_sum(source, Dict(zip(names, word)))
                accepts(candidate, word) = iszero(isnothing(parameters) ? candidate(word) :
                                                  Base.invokelatest(
                    candidate, view(word, 1:2); parameters(word)...))
                @test any(concept, domain)
                @test first_witness(candidates, domain, accepts, concept) === candidates[2]
            end
        end
    end

    @testset "Count and nValues distinguish occurrences, distinct values and exclusions" begin
        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        counting(filter, transform, aggregate) = CN.composition(selected_network(
            (; vals = [0], op = (==), val = 1), layers,
            (filter, transform, :sum, aggregate, :condition_residual)))
        members = counting(:filter_equal_vals, :id, :count_elements)
        nonmembers = counting(:filter_ne_vals, :id, :count_elements)
        occurrences = counting(:id, :id, :count_elements)
        distinct = counting(:id, :count_equal_right, :count_zero)
        distinct_except = counting(:filter_ne_vals, :count_equal_right, :count_zero)
        distinct_members = counting(:filter_equal_vals, :count_equal_right, :count_zero)

        wide = big(2)^80
        plain(x) = view(x, 1:3)
        shifted(x) = [x[1] + 1, x[2], x[3]]
        cases = (
            (:count, :constant_values, "x y z",
                "<values>$wide $(wide + 1)</values>", "(eq,2)",
                plain, _ -> [wide, wide + 1], (==), _ -> 2, [
                    nonmembers, members, occurrences]),
            (:count, :variable_values, "x y z", "<values>v w</values>", "(eq,k)",
                plain, x -> view(x, 4:5), (==), x -> x[6], [
                    nonmembers, members, occurrences]),
            # With three entries, 1..2 would accept the complement count as well.
            (:count, :integer_views, "add(x,1) y z", "<values>v w</values>", "(in,2..3)",
                shifted, x -> view(x, 4:5), in, _ -> 2:3, [
                    nonmembers, members, occurrences]),
            (:nvalues, :integer_list, "x y z", "", "(eq,k)",
                plain, _ -> (), (==), x -> x[6], [occurrences, distinct, distinct_except]),
            (:nvalues, :integer_except, "x y z", "<except>$wide</except>", "(eq,1)",
                plain, _ -> (wide,), (==), _ -> 1,
                [nonmembers, distinct_except, distinct_members]),
            (:nvalues, :integer_views, "add(x,1) y z", "", "(notin,set(1,3))",
                shifted, _ -> (), (n, excluded) -> !(n in excluded), _ -> (1, 3),
                [occurrences, distinct, distinct_except])
        )
        domains = (fill(wide:(wide + 2), 5)..., 0:3)
        words = vec([collect(word) for word in Iterators.product(domains...)])
        names = ["x", "y", "z", "v", "w", "k"]
        for (family, variant, scope, extra, condition, values, targets, op, rhs, candidates) in cases
            tag = family === :count ? "count" : "nValues"
            source = decode("<$tag><list>$scope</list>$extra<condition>$condition</condition></$tag>")
            @test coverage_case!(family, variant).core_section !== nothing
            concept(x) = XCSP3.satisfies_counting(source, Dict(zip(names, x)))
            function accepts(candidate, x)
                iszero(Base.invokelatest(candidate, values(x);
                    vals = targets(x), op, val = rhs(x)))
            end
            @testset "$family / $variant" begin
                @test any(concept, words)
                @test first_witness(candidates, words, accepts, concept) === candidates[2]
            end
        end

        @testset "Core count ranks equality and two-sided formulations" begin
            included = [wide + 1]
            source = decode("<count><list>x y z</list><values>$(only(included))</values>" *
                            "<condition>(eq,2)</condition></count>")
            indexed_rows = assignments(3, 1:3)
            source_row(row) = wide .+ (row .- 1)
            witnesses = map(source_row, indexed_rows)
            concept(row) = XCSP3.satisfies_counting(source, Dict(zip(["x", "y", "z"], row)))
            indexed_concept(row) = concept(source_row(row))
            @test count(concept, witnesses) == 6
            @test !concept(fill(only(included), 3))

            routed(op) = CN.RoutedComposition(
                members; parameters = (; vals = included, op, val = 2))
            equality = CN.AdditiveComposition(routed(==))
            lower, upper = routed(>=), routed(<=)
            bounded = CN.AdditiveComposition(lower, upper)
            incomplete = CN.AdditiveComposition(lower)
            icns = [bounded, incomplete, equality]
            objective(candidate) = length(candidate.components)
            limited = learn_icn_composition(
                icns, witnesses, concept; objective, max_evaluations = 1)
            @test limited.status === :feasible && limited.termination === :evaluation_limit
            @test limited.candidate === bounded && limited.score == 2
            icn = learn_icn_composition(icns, witnesses, concept; objective)
            @test icn.status === :optimal && icn.termination === :exhausted
            @test icn.completed_evaluations == length(icns) && !isempty(icn.counterexamples)
            @test icn.candidate === equality && icn.score == 1

            # Position 2 denotes the counted value in every one-hot variable.
            sizes = fill(3, 3)
            function count_qubo(target)
                layout = QUBOConstraints._one_hot_layout(sizes, ())
                bits = [group[2] for group in layout.variables]
                offset = layout.offset +
                         QUBOConstraints._add_linear_square!(
                    layout.matrix, bits, ones(Int, length(bits)), target)
                return (; layout.matrix, layout.variables, offset)
            end
            direct, wrong = count_qubo(2), count_qubo(1)
            supports = [Tuple(row) for row in indexed_rows if count(==(2), row) == 2]
            generic = QUBOConstraints.finite_tables_qubo(
                sizes, [(; scope = (1, 2, 3), supports)])
            max_auxiliary_bits = 6
            checked = learn_qubo_composition(
                [generic], indexed_rows, indexed_concept; max_auxiliary_bits)
            @test checked.status === :optimal && checked.score == 6
            encodings = [direct, wrong, generic]
            qubo = learn_qubo_composition(
                encodings, indexed_rows, indexed_concept; max_auxiliary_bits)
            @test qubo.status === :optimal && qubo.termination === :exhausted
            @test qubo.completed_evaluations == length(encodings) &&
                  !isempty(qubo.counterexamples)
            @test qubo.candidate === direct && qubo.score == 0
        end
    end

    @testset "Core nValues with exceptions ranks distinct-value encodings" begin
        wide = big(2)^80
        source = decode("<nValues><list>x y z</list><except>$wide</except>" *
                        "<condition>(eq,1)</condition></nValues>")
        indexed_rows = assignments(3, 1:3)
        source_row(row) = wide .+ (row .- 1)
        witnesses = map(source_row, indexed_rows)
        concept(row) = XCSP3.satisfies_counting(source, Dict(zip(["x", "y", "z"], row)))
        indexed_concept(row) = concept(source_row(row))
        @test count(concept, witnesses) == 14
        @test concept([wide, wide + 1, wide + 1])
        @test !concept(fill(wide, 3)) && !concept([wide, wide + 1, wide + 2])

        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        leaf = CN.composition(selected_network(
            (; vals = [wide], op = (==), val = 1), layers,
            (:filter_ne_vals, :count_equal_right, :sum, :count_zero, :condition_residual)))
        routed(op) = CN.RoutedComposition(leaf; parameters = (; vals = [wide], op, val = 1))
        lower, upper = routed(>=), routed(<=)
        bounds = CN.AdditiveComposition(lower, upper)
        incomplete = CN.AdditiveComposition(upper)
        equality = CN.AdditiveComposition(routed(==))
        icns = [bounds, incomplete, equality]
        objective(candidate) = length(candidate.components)
        limited = learn_icn_composition(
            icns, witnesses, concept; objective, max_evaluations = 1)
        @test limited.status === :feasible && limited.termination === :evaluation_limit
        @test limited.candidate === bounds && limited.score == 2
        icn = learn_icn_composition(icns, witnesses, concept; objective)
        @test icn.status === :optimal && icn.termination === :exhausted
        @test icn.completed_evaluations == length(icns) && !isempty(icn.counterexamples)
        @test icn.candidate === equality && icn.score == 1

        # Position 1 is excluded from the count. Require some counted value,
        # and rule out any pair that uses both distinct counted values.
        pair_conflicts = [(; scope, conflicts = [(2, 3), (3, 2)])
                          for scope in ((1, 2), (1, 3), (2, 3))]
        all_excluded = (; scope = (1, 2, 3), conflicts = [(1, 1, 1)])
        sizes = fill(3, 3)
        max_auxiliary_bits = 8
        compact = QUBOConstraints.forbidden_tables_qubo(
            sizes, [pair_conflicts; all_excluded]; max_auxiliary_bits)
        omitted = QUBOConstraints.forbidden_tables_qubo(
            sizes, pair_conflicts; max_auxiliary_bits)
        supports = [(i, j) for i in 1:3 for j in 1:3 if (i, j) ∉ ((2, 3), (3, 2))]
        generic = QUBOConstraints.forbidden_tables_qubo(
            sizes, [pair_conflicts[2:3]; all_excluded];
            supports = [(; scope = (1, 2), supports)], max_auxiliary_bits)
        checked = learn_qubo_composition(
            [generic], indexed_rows, indexed_concept; max_auxiliary_bits)
        @test checked.status === :optimal && checked.score == 8
        encodings = [compact, omitted, generic]
        qubo = learn_qubo_composition(
            encodings, indexed_rows, indexed_concept; max_auxiliary_bits)
        @test qubo.status === :optimal && qubo.termination === :exhausted
        @test qubo.completed_evaluations == length(encodings) &&
              !isempty(qubo.counterexamples)
        @test qubo.candidate === compact && qubo.score == 1
    end

    @testset "Cardinality binds each occurrence and enforces the declared domain" begin
        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        occurrence = selected_network((; filter_val = 0, op = (==), val = 1), layers,
            (:filter_equal_filter_val, :id, :sum, :count_elements, :condition_residual))
        outside = selected_network((; vals = [0]), layers,
            (:filter_ne_vals, :id, :sum, :count_elements, :id))
        duplicates = selected_network((;),
            [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
            (:count_equal_right, :sum, :sum, :id))
        vals_binding = ((; vals = CN.ParameterReference(:vals)),)
        rows(reduction) = CN.ICNComponent(occurrence; bindings = vals_binding,
            repetitions = (:vals_rows,), reductions = (reduction,))
        closed_guard = CN.ICNComponent(
            outside; bindings = vals_binding, repetitions = (:vals_domain,))
        unique_guard = CN.ICNComponent(
            duplicates; inputs = (CN.ParameterReference(:vals, :, 1),))
        all_rows, any_row = rows(:forall_sum), rows(:exists_min)
        plain = CN.composition(CN.ComposedICN([all_rows]))
        closed = CN.composition(CN.ComposedICN([all_rows, closed_guard]))
        distribute = CN.composition(CN.ComposedICN([all_rows, unique_guard]))
        weak = CN.composition(CN.ComposedICN([any_row]))
        wide = big(2)^80
        domains = (wide:(wide + 2), wide:(wide + 2), wide:(wide + 2),
            wide:(wide + 1), wide:(wide + 1), 0:2, 0:2)
        words = vec([collect(word) for word in Iterators.product(domains...)])
        names = ["x", "y", "z", "v", "w", "a", "b"]
        fixed_values = "<values>$wide $(wide + 1)</values>"
        cases = (
            (:open, fixed_values, "1 1", _ -> [wide 1; wide+1 1], [weak, plain, closed]),
            (:closed, "<values closed=\"true\">$wide $(wide + 1)</values>", "1 1..2",
                _ -> Any[wide 1; wide+1 (in, 1:2)], [plain, closed, weak]),
            (:variable_occurrences, fixed_values, "a b", x -> [wide x[6]; wide+1 x[7]],
                [weak, plain, closed]),
            (:interval_occurrences, fixed_values, "0..1 1..2",
                _ -> [wide 0 1; wide+1 1 2], [weak, plain, closed]),
            (:distribute, "<values>v w</values>", "a b", x -> [x[4] x[6]; x[5] x[7]],
                [plain, distribute, weak])
        )
        for (variant, values, occurs, table, candidates) in cases
            source = decode("<cardinality><list>x y z</list>$values<occurs>$occurs</occurs></cardinality>")
            @test coverage_case!(:cardinality, variant).core_section !== nothing
            concept(x) = XCSP3.satisfies_counting(source, Dict(zip(names, x)))
            function accepts(candidate, x)
                iszero(Base.invokelatest(candidate, view(x, 1:3); vals = table(x)))
            end
            @testset "$variant" begin
                @test any(concept, words)
                @test first_witness(candidates, words, accepts, concept) === candidates[2]
            end
        end
    end

    @testset "Core cardinality ranks per-value count formulations" begin
        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        parameters = (; filter_val = 0, op = (==), val = 1)
        leaf = selected_network(parameters, layers,
            (:filter_equal_filter_val, :id, :sum, :count_elements, :condition_residual))
        bindings = ((; vals = CN.ParameterReference(:vals)),)
        grouped = CN.composition(CN.ComposedICN([
            CN.ICNComponent(
            leaf; bindings, repetitions = (:vals_rows,), reductions = (:forall_sum,))]))
        scalar = CN.composition(leaf)
        wide = big(2)^80
        names = ["x", "y", "z"]
        indexed_rows = assignments(3, 1:3)
        source_row(row) = wide .+ (row .- 1)
        witnesses = map(source_row, indexed_rows)
        for (first_count, feasible_count) in ((1, 6), (2, 3))
            tracked_counts = (first_count, 1)
            source = decode("<cardinality><list>x y z</list><values>$wide $(wide+1)</values>" *
                            "<occurs>$first_count 1</occurs></cardinality>")
            concept(row) = XCSP3.satisfies_counting(source, Dict(zip(names, row)))
            indexed_concept(row) = concept(source_row(row))
            @test count(concept, witnesses) == feasible_count
            @test !concept([fill(wide, first_count); fill(wide + 2, 3 - first_count)])

            table = [wide first_count; wide+1 1]
            grouped_check = CN.AdditiveComposition(CN.RoutedComposition(
                grouped; parameters = (; vals = table)))
            separate_checks = map(eachindex(tracked_counts)) do index
                target = tracked_counts[index]
                CN.RoutedComposition(scalar;
                    parameters = (; filter_val = wide + index - 1, op = (==), val = target))
            end
            separate = CN.AdditiveComposition(separate_checks...)
            incomplete = CN.AdditiveComposition(first(separate_checks))
            icns = [separate, incomplete, grouped_check]
            objective(candidate) = length(candidate.components)
            limited = learn_icn_composition(
                icns, witnesses, concept; objective, max_evaluations = 1)
            @test limited.status === :feasible && limited.termination === :evaluation_limit
            @test limited.candidate === separate && limited.score == 2
            icn = learn_icn_composition(icns, witnesses, concept; objective)
            @test icn.status === :optimal && icn.termination === :exhausted
            @test icn.completed_evaluations == length(icns) && !isempty(icn.counterexamples)
            @test icn.candidate === grouped_check && icn.score == 1

            sizes = fill(3, length(names))
            function cardinality_qubo(tracked)
                layout = QUBOConstraints._one_hot_layout(sizes, ())
                offset = layout.offset
                for (index, target) in pairs(tracked)
                    bits = [group[index] for group in layout.variables]
                    offset += QUBOConstraints._add_linear_square!(layout.matrix, bits,
                        ones(Int, length(bits)), target)
                end
                return (; layout.matrix, layout.variables, offset)
            end
            direct = cardinality_qubo(tracked_counts)
            missing_count = cardinality_qubo((first_count,))
            supports = [Tuple(row)
                        for row in indexed_rows
                        if
                        all(count(==(value), row) == target
            for (value, target) in pairs(tracked_counts))]
            generic = QUBOConstraints.finite_tables_qubo(
                sizes, [(; scope = (1, 2, 3), supports)])
            max_auxiliary_bits = 6
            checked = learn_qubo_composition(
                [generic], indexed_rows, indexed_concept; max_auxiliary_bits)
            @test checked.status === :optimal && checked.score == feasible_count
            encodings = [direct, missing_count, generic]
            qubo = learn_qubo_composition(
                encodings, indexed_rows, indexed_concept; max_auxiliary_bits)
            @test qubo.status === :optimal && qubo.termination === :exhausted
            @test qubo.completed_evaluations == length(encodings) &&
                  !isempty(qubo.counterexamples)
            @test qubo.candidate === direct && qubo.score == 0
        end
    end

    @testset "NoOverlap separates on any axis and guards extents" begin
        layers = [CN.PairedMap, CN.PairMask, CN.GroupReduction, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        geometry(group) = selected_network(
            (; pair_vars = [1, 1], dim = 1, bool = true), layers,
            (:pairwise_oriented_affine_margins, :zero_extent_groups,
                group, :positive_part, :sum, :sum, :id))
        pairwise = geometry(:minimum)
        geometry_binding = ((; pair_vars = CN.ParameterReference(:pair_vars),
            dim = CN.ParameterReference(:dim), bool = CN.ParameterReference(:bool)),)
        extent = selected_network((; op = (<), val = 0),
            [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
            (:id, :sum, :count_op_val, :id))
        nonnegative = CN.ICNComponent(
            extent; inputs = (CN.ParameterReference(:pair_vars),),
            bindings = ((; op = (<), val = 0),))
        full = CN.ICNComponent(pairwise; bindings = geometry_binding)
        overly_strict = CN.ICNComponent(geometry(:id); bindings = geometry_binding)
        complete = CN.composition(CN.ComposedICN([full, nonnegative]))
        candidates = [CN.composition(CN.ComposedICN([overly_strict, nonnegative])),
            complete, CN.composition(CN.ComposedICN([full]))]
        native = CN.incremental_composition(pairwise)
        materialized = CN.composition(pairwise)
        four_names = ["a", "b", "c", "e"]
        cases = (
            (:integer_tasks, "a b c", "2 1 1",
                ["a", "b", "c"], 1, true, _ -> [2, 1, 1], 0:0),
            (:integer_boxes, "(a,b)(c,e)", "(2,1)(1,2)",
                four_names, 2, true, _ -> [2, 1, 1, 2], 0:0),
            (:mixed_integer_task_widths, "a b", "2 d",
                ["a", "b"], 1, true, d -> [2, d], -1:2),
            (:mixed_integer_box_widths, "(a,b)(c,e)", "(2,1)(d,2)",
                four_names, 2, true, d -> [2, 1, d, 2], -1:2),
            (:zero_not_ignored, "a b", "2 d", ["a", "b"], 1, false, d -> [2, d], -1:2)
        )
        for (variant, origins, widths, names, dim, ignore_zero, extents, sizes) in cases
            @testset "$variant" begin
                @test coverage_case!(:no_overlap, variant).core_section !== nothing
                source = decode("<noOverlap zeroIgnored=\"$ignore_zero\"><origins>$origins</origins>" *
                                "<lengths>$widths</lengths></noOverlap>")
                words = [(; starts, size) for starts in assignments(length(names), -1:2)
                         for size in sizes]
                function concept(word)
                    assignment = Dict(zip(names, word.starts))
                    assignment["d"] = word.size
                    return XCSP3.satisfies_scheduling(source, assignment)
                end
                parameters(size) = (; pair_vars = extents(size), dim, bool = ignore_zero)
                accepts(candidate, word) = iszero(candidate(
                    word.starts; parameters(word.size)...))
                @test count(concept, words) in 1:(length(words) - 1)
                @test first_witness(candidates, words, accepts, concept) === complete
                for word in words
                    all(>=(0), extents(word.size)) || continue
                    shifted = (; starts = big(2)^80 .+ word.starts, word.size)
                    @test iszero(native(shifted.starts; parameters(word.size)...)) ==
                          concept(shifted)
                end
                initial = first(words).starts
                state = CN.incremental_state(native, initial; parameters(last(sizes))...)
                old_cost = CN.incremental_value(state)
                for position in eachindex(initial), replacement in -1:2
                    starts = copy(initial)
                    starts[position] = replacement
                    change = (;
                        position, old_value = initial[position], new_value = replacement)
                    cost = CN.incremental_candidate_value!(state, (change,))
                    @test iszero(cost) == concept((; starts, size = last(sizes)))
                    @test CN.incremental_value(state) == old_cost
                end
            end
        end

        limit = typemax(Int)
        source = decode("<noOverlap><origins>a b</origins><lengths>$limit $limit</lengths></noOverlap>")
        parameters = (; pair_vars = [limit, limit], dim = 1, bool = true)
        for starts in ([0, 1], [typemin(Int), limit], [limit, typemin(Int)])
            expected = XCSP3.satisfies_scheduling(source, Dict(zip(["a", "b"], starts)))
            @test iszero(complete(starts; parameters...)) == expected
            @test iszero(Base.invokelatest(materialized, starts; parameters...)) == expected
            state = CN.incremental_state(native, starts; parameters...)
            @test iszero(CN.incremental_value(state)) == expected
        end

        @testset "Core noOverlap ranks task-wise and pairwise encodings" begin
            names = ["a", "b", "c"]
            durations = [2, 2, 1]
            scopes = [(1, 2), (1, 3), (2, 3)]
            source = decode("<noOverlap><origins>a b c</origins><lengths>2 2 1</lengths></noOverlap>")
            starts = assignments(length(names), 0:3)
            concept(row) = XCSP3.satisfies_scheduling(source, Dict(zip(names, row)))
            @test count(concept, starts) == 4
            @test concept([0, 3, 2]) && !concept([0, 2, 2])

            function routed(scope)
                indices = collect(scope)
                return CN.RoutedComposition(
                    materialized; input = CN.InputReference(indices),
                    parameters = (; pair_vars = durations[indices], dim = 1, bool = true))
            end
            checks = map(routed, scopes)
            separate = CN.AdditiveComposition(checks...)
            incomplete = CN.AdditiveComposition(checks[1:2]...)
            compact = CN.AdditiveComposition(routed(1:3))
            icns = [separate, incomplete, compact]
            objective(candidate) = length(candidate.components)
            limited = learn_icn_composition(
                icns, starts, concept; objective, max_evaluations = 1)
            @test limited.status === :feasible && limited.termination === :evaluation_limit
            @test limited.candidate === separate && limited.score == 3
            icn = learn_icn_composition(icns, starts, concept; objective)
            @test icn.status === :optimal && icn.termination === :exhausted
            @test icn.completed_evaluations == length(icns) && !isempty(icn.counterexamples)
            @test icn.candidate === compact && icn.score == 1

            function allowed_pair(scope)
                i, j = scope
                return [a + durations[i] <= b || b + durations[j] <= a
                        for a in 0:3, b in 0:3]
            end
            tables = [(; scope, allowed = allowed_pair(scope)) for scope in scopes]
            sizes = fill(4, length(names))
            direct = binary_tables_qubo(sizes, tables)
            omitted = binary_tables_qubo(sizes, tables[1:2])
            # Use generic support selectors for the two long tasks and direct
            # binary conflicts for the other pairs.
            supports = [(i, j) for i in 1:4 for j in 1:4 if tables[1].allowed[i, j]]
            conflicts = [(; scope,
                             conflicts = [(i, j) for i in 1:4
                                          for j in 1:4 if !allowed[i, j]])
                         for (; scope, allowed) in tables[2:3]]
            max_auxiliary_bits = 6
            generic = QUBOConstraints.forbidden_tables_qubo(sizes, conflicts;
                supports = [(; scope = first(scopes), supports)], max_auxiliary_bits)
            indexed_starts = [row .+ 1 for row in starts]
            indexed_concept(row) = concept(row .- 1)
            checked = learn_qubo_composition(
                [generic], indexed_starts, indexed_concept; max_auxiliary_bits)
            @test checked.status === :optimal && checked.score == 6
            encodings = [direct, omitted, generic]
            qubo = learn_qubo_composition(
                encodings, indexed_starts, indexed_concept; max_auxiliary_bits)
            @test qubo.status === :optimal && qubo.termination === :exhausted
            @test qubo.completed_evaluations == length(encodings) &&
                  !isempty(qubo.counterexamples)
            @test qubo.candidate === direct && qubo.score == 0
        end
    end

    @testset "Cumulative checks every load segment and explicit endpoints" begin
        layers = [CN.EventMap, CN.SegmentMap, CN.Arithmetic, CN.Aggregation, CN.Comparison]
        profile(segment, aggregate, comparison = :id) = selected_network(
            (; pair_vars = [1 1; 1 1], op = (<=), val = 1), layers,
            (:weighted_interval_segments, segment, :sum, aggregate, comparison))
        each_segment = profile(:condition_residuals, :sum)
        total_load = profile(:loads, :sum, :condition_residual)
        peak_load = profile(:loads, :maximum, :var_minus_val)
        profile_binding = ((; pair_vars = CN.ParameterReference(:pair_vars),
            op = CN.ParameterReference(:op), val = CN.ParameterReference(:val)),)
        profile_component(network) = CN.ICNComponent(
            network; inputs = (CN.InputReference(1:2),),
            bindings = profile_binding)
        durations = selected_network((; op = (<), val = 0),
            [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
            (:id, :sum, :count_op_val, :id))
        nonnegative = CN.ICNComponent(durations; inputs = (CN.InputReference(3:4),),
            bindings = ((; op = (<), val = 0),))
        endpoint = row_network((; pair_vars = [0, 0]), :aligned_not_equal, :id)
        endpoint_guard = CN.ICNComponent(endpoint; inputs = (CN.InputReference(5:6),),
            bindings = ((; pair_vars = CN.ParameterReference(:computed_ends)),))
        segment_check, incorrect = profile_component(each_segment),
        profile_component(total_load)
        complete = CN.composition(CN.ComposedICN([segment_check, nonnegative]))
        wrong = CN.composition(CN.ComposedICN([incorrect, nonnegative]))
        with_ends = CN.composition(CN.ComposedICN([
            segment_check, nonnegative, endpoint_guard]))

        function inputs(word; op, val)
            starts = big.(word[1:2])
            lengths, weights = word[3:4], word[5:6]
            computed_ends = starts .+ lengths
            # XCSP3 observes time from zero. Keep the existing EventMap's full-line
            # semantics by projecting the source intervals onto that half-line.
            clipped_starts = max.(0, starts)
            clipped_lengths = max.(0, computed_ends .- clipped_starts)
            pair_vars = [permutedims(clipped_lengths); permutedims(weights)]
            scope = [clipped_starts; lengths; word[7:8]]
            return scope, (; pair_vars, op, val, computed_ends)
        end
        function agrees(candidate, word, op, val)
            scope, parameters = inputs(word; op, val)
            return iszero(candidate(scope; parameters...))
        end
        names = ["a", "b", "d", "e", "h", "j", "ea", "eb"]
        common = "<origins>a b</origins><lengths>d e</lengths>"
        heights_xml = "<heights>h j</heights>"
        words = [Int[a, b, d, e, h, j, a + d, b + e]
                 for a in -2:2 for b in -2:2 for d in -1:2 for e in 0:2 for h in (1, 3)
                 for j in (-1, 2)]
        for (relation, op, val) in (("le", (<=), 3), ("eq", (==), 0))
            @testset "integer tasks / $relation" begin
                @test coverage_case!(:cumulative, :integer_tasks).core_section !== nothing
                rule = decode("<cumulative>$common$heights_xml<condition>($relation,$val)</condition></cumulative>")
                task_oracle = word -> XCSP3.satisfies_scheduling(
                    rule, Dict(zip(names, word)))
                @test count(task_oracle, words) in 1:(length(words) - 1)
                @test first_witness([wrong, complete, with_ends], words,
                    (candidate, word) -> agrees(candidate, word, op, val), task_oracle) ===
                      complete
                wide = big(2)^80
                for word in (BigInt[wide, wide + 1, 1, 1, 3, 3, wide + 1, wide + 2],
                    BigInt[wide, wide + 1, 2, 1, 3, 3, wide + 2, wide + 2],
                    BigInt[-3, 0, 2, 0, 10, 10, -1, 0])
                    @test agrees(complete, word, op, val) == task_oracle(word)
                end
            end
        end
        @test coverage_case!(:cumulative, :explicit_ends).full_section !== nothing
        endpoint_rule = decode("<cumulative>$common<ends>ea eb</ends>$heights_xml<condition>(le,3)</condition></cumulative>")
        endpoint_oracle = word -> XCSP3.satisfies_scheduling(
            endpoint_rule, Dict(zip(names, word)))
        endpoints = [copy(word) for word in words]
        for word in words
            push!(endpoints, [word[1:6]; word[7] + 1; word[8]])
            push!(endpoints, [word[1:7]; word[8] - 1])
        end
        @test first_witness([complete, with_ends, wrong], endpoints,
            (candidate, word) -> agrees(candidate, word, (<=), 3), endpoint_oracle) ===
              with_ends

        native = CN.incremental_composition(peak_load)
        pair_vars = [2 1; 3 3]
        state = CN.incremental_state(native, [0, 2]; pair_vars, op = (<=), val = 3)
        @test iszero(CN.incremental_value(state))
        for (pos, old) in enumerate((0, 2)), replacement in 0:3
            starts = [0, 2]
            starts[pos] = replacement
            word = [starts; 2; 1; 3; 3; starts[1] + 2; starts[2] + 1]
            change = (; position = pos, old_value = old, new_value = replacement)
            @test iszero(CN.incremental_candidate_value!(state, (change,))) ==
                  endpoint_oracle(word)
            @test iszero(CN.incremental_value(state))
        end

        @testset "Core cumulative ranks complete profiles and time-slot encodings" begin
            slot_names = ["a", "b", "c"]
            rule = decode("<cumulative><origins>a b c</origins><lengths>1 1 1</lengths>" *
                          "<heights>1 1 1</heights><condition>(le,2)</condition></cumulative>")
            starts = assignments(length(slot_names), 0:1)
            concept(row) = XCSP3.satisfies_scheduling(rule, Dict(zip(slot_names, row)))
            @test count(concept, starts) == 6
            @test concept([0, 0, 1]) && !concept([1, 1, 1])

            whole_profile = CN.composition(each_segment)
            compact = CN.AdditiveComposition(CN.RoutedComposition(whole_profile;
                parameters = (; pair_vars = ones(Int, 2, 3), op = (<=), val = 2)))
            counter = CN.composition(selected_network((; vals = [0], op = (<=), val = 2),
                [CN.SimpleFilter, CN.Transformation,
                    CN.Arithmetic, CN.Aggregation, CN.Comparison],
                (:filter_equal_vals, :id, :sum, :count_elements, :condition_residual)))
            slot(time) = CN.RoutedComposition(
                counter; parameters = (; vals = [time], op = (<=), val = 2))
            separate = CN.AdditiveComposition(slot(0), slot(1))
            incomplete = CN.AdditiveComposition(slot(0))
            icns = [separate, incomplete, compact]
            objective(candidate) = length(candidate.components)
            limited = learn_icn_composition(
                icns, starts, concept; objective, max_evaluations = 1)
            @test limited.status === :feasible && limited.termination === :evaluation_limit
            @test limited.candidate === separate && limited.score == 2
            icn = learn_icn_composition(icns, starts, concept; objective)
            @test icn.status === :optimal && icn.termination === :exhausted
            @test icn.completed_evaluations == length(icns) && !isempty(icn.counterexamples)
            @test icn.candidate === compact && icn.score == 1

            # Every pair can overlap. Only three tasks in the same slot
            # exceed the capacity, so binary conflicts are insufficient.
            scope = (1, 2, 3)
            conflicts = [(1, 1, 1), (2, 2, 2)]
            sizes = fill(2, length(slot_names))
            max_auxiliary_bits = 6
            direct = QUBOConstraints.forbidden_tables_qubo(
                sizes, [(; scope, conflicts)]; max_auxiliary_bits)
            omitted = QUBOConstraints.forbidden_tables_qubo(
                sizes, [(; scope, conflicts = conflicts[1:1])];
                max_auxiliary_bits)
            indexed_starts = [row .+ 1 for row in starts]
            indexed_concept(row) = concept(row .- 1)
            supports = [Tuple(row) for row in indexed_starts if Tuple(row) ∉ conflicts]
            generic = QUBOConstraints.finite_tables_qubo(sizes, [(; scope, supports)])
            checked = learn_qubo_composition(
                [generic], indexed_starts, indexed_concept; max_auxiliary_bits)
            @test checked.status === :optimal && checked.score == 6
            encodings = [direct, omitted, generic]
            qubo = learn_qubo_composition(
                encodings, indexed_starts, indexed_concept; max_auxiliary_bits)
            @test qubo.status === :optimal && qubo.termination === :exhausted
            @test qubo.completed_evaluations == length(encodings) &&
                  !isempty(qubo.counterexamples)
            @test qubo.candidate === direct && qubo.score == 2
        end

        @testset "Indexed machines check occupied periods" begin
            active_profile = selected_network(
                (; pair_vars = [1 1; 1 1], op = (==), val = 2),
                [CN.ActiveEventMap, CN.SegmentMap,
                    CN.Arithmetic, CN.Aggregation, CN.Comparison],
                (:active_interval_segments, :condition_residuals, :sum, :sum, :id))
            compiled_active = CN.composition(active_profile)
            @test iszero(Base.invokelatest(compiled_active, [0, 0];
                pair_vars = [0 0; 2 -2], op = (==), val = 2))
            @test !iszero(Base.invokelatest(compiled_active, [0, 0];
                pair_vars = [1 1; 2 -2], op = (==), val = 2))

            function machine_components(network)
                return map(1:2) do machine
                    binding = (; pair_vars = CN.ParameterReference(:profiles, machine),
                        op = CN.ParameterReference(:operators, machine),
                        val = CN.ParameterReference(:targets, machine))
                    return CN.ICNComponent(network; inputs = (CN.InputReference(1:2),),
                        bindings = (binding,))
                end
            end
            membership = selected_network((; vals = [0, 1]),
                [CN.SimpleFilter, CN.Transformation,
                    CN.Arithmetic, CN.Aggregation, CN.Comparison],
                (:filter_ne_vals, :id, :sum, :count_elements, :id))
            declared_machines = CN.ICNComponent(
                membership; inputs = (CN.InputReference(7:8),),
                bindings = ((; vals = CN.ParameterReference(:machine_ids)),))
            active = machine_components(active_profile)
            all_time = machine_components(each_segment)
            common_guards = [nonnegative, endpoint_guard, declared_machines]
            grouped = CN.composition(CN.ComposedICN([active; common_guards]))
            with_idle_periods = CN.composition(CN.ComposedICN([all_time; common_guards]))
            without_machine_guard = CN.composition(CN.ComposedICN([active; nonnegative;
                                                                   endpoint_guard]))
            @test coverage_case!(:cumulative, :indexed_machines).full_section !== nothing

            for origin in (-2, big(2)^80)
                machine_ids = origin:(origin + 1)
                indexed_rule = decode("<cumulative>$common<ends>ea eb</ends>$heights_xml" *
                                      "<machines>ma mb</machines><conditions startIndex=\"$origin\">(eq,2)(in,0..3)</conditions></cumulative>")
                indexed_oracle = word -> XCSP3.satisfies_scheduling(indexed_rule,
                    Dict(zip([names; "ma"; "mb"], word)))
                function accepts(candidate, word)
                    scope, params = inputs(word; op = (==), val = 2)
                    assigned = word[9:10]
                    profiles = map(Tuple(machine_ids)) do machine
                        intervals = copy(params.pair_vars)
                        for task in eachindex(assigned)
                            assigned[task] == machine || (intervals[1, task] = 0)
                        end
                        return intervals
                    end
                    return iszero(candidate([scope; assigned]; profiles, machine_ids,
                        operators = ((==), in), targets = (2, 0:3), params.computed_ends))
                end
                start_data = ([0, 0, 1, 1, 2, -2, 1, 1], [0, 1, 1, 1, 2, 2, 1, 2],
                    [-2, 0, 1, 2, 3, 0, -1, 2], [0, 2, 2, 1, 2, 0, 2, 3],
                    [0, 0, -1, 1, 2, 0, -1, 1], [0, 2, 2, 1, 2, 0, 1, 3],
                    [0, 0, 0, 1, 2, 0, 0, 1])
                ids = (origin - 1):(origin + 2)
                domain = [[word; first_id; second_id] for word in start_data
                          for first_id in ids for second_id in ids]
                @test count(indexed_oracle, domain) in 1:(length(domain) - 1)
                @test first_witness([with_idle_periods, grouped, without_machine_guard],
                    domain, accepts, indexed_oracle) === grouped
                cancelled_load = [first(start_data); origin; origin]
                empty_resource = [first(start_data); origin + 1; origin + 1]
                @test !accepts(grouped, cancelled_load)
                @test accepts(grouped, empty_resource)
            end
        end
    end

    @testset "Knapsack with runtime coefficients and conditions" begin
        row = CN.composition(row_network((; pair_vars = [1, 1, 1], op = (<=), val = 1),
            :prod, :condition_residual))
        weight_check = CN.RoutedComposition(row;
            parameters = (; pair_vars = CN.ParameterReference(:weights),
                op = CN.ParameterReference(:weight_op), val = CN.ParameterReference(:capacity)))
        profit_check = CN.RoutedComposition(row;
            parameters = (; pair_vars = CN.ParameterReference(:profits),
                op = CN.ParameterReference(:profit_op), val = CN.ParameterReference(:minimum_profit)))
        combined = CN.AdditiveComposition(weight_check, profit_check)
        candidates = [weight_check, combined, profit_check]
        knapsack = decode("""
          <knapsack><list>a b c</list><weights>2 3 4</weights><condition>(le,k)</condition>
            <profits>4 -2 1</profits><condition>(ge,p)</condition></knapsack>
          """)
        seed_parameters = (; weights = [2, 3, 4], profits = [4, -2, 1],
            weight_op = (<=), profit_op = (>=), capacity = 3, minimum_profit = 3)
        oracle(x; capacity, minimum_profit) = XCSP3.satisfies_packing(knapsack,
            Dict("a" => x[1], "b" => x[2], "c" => x[3],
                "k" => capacity, "p" => minimum_profit))
        values = assignments(3, 0:2)
        witness = first_witness(candidates, values,
            (candidate, x) -> iszero(Base.invokelatest(candidate, x; seed_parameters...)),
            x -> oracle(x; capacity = 3, minimum_profit = 3))
        @test witness === combined
        @test coverage_case!(:knapsack, :integer_quantities).core_section !== nothing
        @test occursin("weights", CN.code(witness, :maths))
        for capacity in (0, 4, 7), minimum_profit in (-1, 2, 6), x in values
            parameters = merge(seed_parameters, (; capacity, minimum_profit))
            @test iszero(Base.invokelatest(witness, x; parameters...)) ==
                  oracle(x; capacity, minimum_profit)
        end
    end

    @testset "Core knapsack ranks arithmetic and fixed-coordinate encodings" begin
        weights = [2, 3, 4]
        profits = [4, -2, 1]
        source = decode("<knapsack><list>a b c</list><weights>2 3 4</weights><condition>(le,6)</condition>" *
                        "<profits>4 -2 1</profits><condition>(ge,3)</condition></knapsack>")
        rows = assignments(3, 0:1)
        concept(row) = XCSP3.satisfies_packing(source, Dict(zip(["a", "b", "c"], row)))
        @test filter(concept, rows) == [[1, 0, 0], [1, 0, 1]]
        @test !concept([1, 1, 1])

        linear = CN.composition(row_network(
            (; pair_vars = weights, op = (<=), val = 6), :prod, :condition_residual))
        weight_check = CN.RoutedComposition(
            linear; parameters = (; pair_vars = weights, op = (<=), val = 6))
        profit_check = CN.RoutedComposition(
            linear; parameters = (; pair_vars = profits, op = (>=), val = 3))
        arithmetic = CN.AdditiveComposition(weight_check, profit_check)
        profit_only = CN.AdditiveComposition(profit_check)
        comparison = CN.composition(row_network(
            (; pair_vars = [1, 0]), :aligned_not_equal, :id))
        fixed = CN.AdditiveComposition(CN.RoutedComposition(
            comparison; input = CN.InputReference(1:2),
            parameters = (; pair_vars = [1, 0])))
        icns = [arithmetic, profit_only, fixed]
        objective(candidate) = length(candidate.components)
        limited = learn_icn_composition(icns, rows, concept; objective, max_evaluations = 1)
        @test limited.status === :feasible && limited.termination === :evaluation_limit
        @test limited.candidate === arithmetic && limited.score == 2
        icn = learn_icn_composition(icns, rows, concept; objective)
        @test icn.status === :optimal && icn.termination === :exhausted
        @test icn.completed_evaluations == length(icns) && !isempty(icn.counterexamples)
        @test icn.candidate === fixed && icn.score == 1

        indexed_rows = [row .+ 1 for row in rows]
        indexed_concept(row) = concept(row .- 1)
        sizes = fill(2, 3)
        max_auxiliary_bits = 2
        conflicts = [
            (; scope = (1,), conflicts = [(1,)]), (; scope = (2,), conflicts = [(2,)])]
        compact = QUBOConstraints.forbidden_tables_qubo(
            sizes, conflicts; max_auxiliary_bits)
        incomplete = QUBOConstraints.forbidden_tables_qubo(
            sizes, conflicts[1:1]; max_auxiliary_bits)
        supports = [Tuple(row .+ 1)
                    for row in rows if dot(row, weights) <= 6 && dot(row, profits) >= 3]
        generic = QUBOConstraints.finite_tables_qubo(
            sizes, [(; scope = (1, 2, 3), supports)])
        checked = learn_qubo_composition(
            [generic], indexed_rows, indexed_concept; max_auxiliary_bits)
        @test checked.status === :optimal && checked.score == 2
        encodings = [compact, incomplete, generic]
        qubo = learn_qubo_composition(
            encodings, indexed_rows, indexed_concept; max_auxiliary_bits)
        @test qubo.status === :optimal && qubo.termination === :exhausted
        @test qubo.completed_evaluations == length(encodings) &&
              !isempty(qubo.counterexamples)
        @test qubo.candidate === compact && qubo.score == 0
    end

    @testset "Uniform binPacking reduces weighted equality over occupied bins" begin
        parameters = (; pair_vars = [2, 1, 3], filter_val = 0, op = (<=), val = 3)
        leaf = row_network(parameters, :weights_at_value, :condition_residual)
        component = CN.ICNComponent(leaf; repetitions = (:once, :input_values))
        first_bin = CN.ComposedICN([component])
        network = deepcopy(first_bin)
        selected = copy(network.weights)
        repetition = only(b.range
        for b in CN.composition_weight_blocks(network)
        if b.component == 1 && b.role === :repetition)
        selected[repetition] .= (false, true)
        @test CN.apply!(network, selected)
        composition = CN.composition(network)
        existential = CN.ICNComponent(
            leaf; repetitions = (:input_values,), reductions = (:exists_min,))
        candidates = [CN.composition(first_bin), composition,
            CN.composition(CN.ComposedICN([existential]))]
        packing = decode("""
          <binPacking><list>a b c</list><sizes>2 1 3</sizes><condition>(le,k)</condition>
          </binPacking>
          """)
        oracle(x, capacity) = XCSP3.satisfies_packing(packing,
            Dict("a" => x[1], "b" => x[2], "c" => x[3], "k" => capacity))
        values = assignments(3, 0:2)
        witness = first_witness(candidates, values,
            (candidate, x) -> iszero(candidate(x; parameters...)), x -> oracle(x, 3))
        @test witness === composition
        @test coverage_case!(:bin_packing, :uniform_condition).core_section !== nothing
        @test occursin("weights_at_value", CN.code(witness, :maths))
        for capacity in (-1, 0, 4, 6), x in assignments(3, -1:2)
            settings = merge(parameters, (; val = capacity))
            @test iszero(witness(x; settings...)) == oracle(x, capacity)
        end
    end

    @testset "Core binPacking ranks occupied-bin and fixed-bin formulations" begin
        sizes = [2, 1, 1]
        weights = (; pair_vars = sizes, filter_val = 0, op = (<=), val = 2)
        leaf = row_network(weights, :weights_at_value, :condition_residual)
        all_bins = CN.composition(CN.ComposedICN([
            CN.ICNComponent(leaf; repetitions = (:input_values,))]))
        single_bin = CN.composition(CN.ComposedICN([CN.ICNComponent(
            leaf; repetitions = (:once,))]))
        names = ["a", "b", "c"]
        rows = assignments(length(names), 0:1)
        indexed_rows = [row .+ 1 for row in rows]
        for (capacity, feasible_count) in ((2, 2), (3, 6))
            source = decode("<binPacking><list>a b c</list><sizes>2 1 1</sizes>" *
                            "<condition>(le,$capacity)</condition></binPacking>")
            concept(row) = XCSP3.satisfies_packing(source, Dict(zip(names, row)))
            indexed_concept(row) = concept(row .- 1)
            @test count(concept, rows) == feasible_count
            @test concept([0, 1, 1]) && !concept([1, 1, 1])

            function routed(bin)
                CN.RoutedComposition(single_bin;
                    parameters = merge(weights, (; filter_val = bin, val = capacity)))
            end
            compact = CN.AdditiveComposition(CN.RoutedComposition(all_bins;
                parameters = merge(weights, (; val = capacity))))
            per_bin = CN.AdditiveComposition(routed(0), routed(1))
            incomplete = CN.AdditiveComposition(routed(0))
            icns = [per_bin, incomplete, compact]
            objective(candidate) = length(candidate.components)
            limited = learn_icn_composition(
                icns, rows, concept; objective, max_evaluations = 1)
            @test limited.status === :feasible && limited.termination === :evaluation_limit
            @test limited.candidate === per_bin && limited.score == 2
            icn = learn_icn_composition(icns, rows, concept; objective)
            @test icn.status === :optimal && icn.termination === :exhausted
            @test icn.completed_evaluations == length(icns) && !isempty(icn.counterexamples)
            @test icn.candidate === compact && icn.score == 1

            # At capacity 2 a heavy/light pair overloads a bin. At capacity
            # 3 only the full triple overloads it.
            overloads = capacity == 2 ? ((1, 2), (1, 3)) : ((1, 2, 3),)
            conflicts = [(; scope,
                             conflicts = [ntuple(_ -> bin, length(scope)) for bin in 1:2])
                         for scope in overloads]
            partial_conflicts = [(; scope, conflicts = [ntuple(_ -> 1, length(scope))])
                                 for scope in overloads]
            domain_sizes = fill(2, length(names))
            max_auxiliary_bits = 6
            direct = QUBOConstraints.forbidden_tables_qubo(
                domain_sizes, conflicts; max_auxiliary_bits)
            omitted = QUBOConstraints.forbidden_tables_qubo(
                domain_sizes, partial_conflicts; max_auxiliary_bits)
            load(row, bin) = sum(i -> row[i] == bin ? sizes[i] : 0, eachindex(row))
            supports = [Tuple(row)
                        for row in indexed_rows
                        if all(load(row, bin) <= capacity for bin in 1:2)]
            generic = QUBOConstraints.finite_tables_qubo(
                domain_sizes, [(; scope = (1, 2, 3), supports)])
            checked = learn_qubo_composition(
                [generic], indexed_rows, indexed_concept; max_auxiliary_bits)
            @test checked.status === :optimal && checked.score == feasible_count
            encodings = [direct, omitted, generic]
            qubo = learn_qubo_composition(
                encodings, indexed_rows, indexed_concept; max_auxiliary_bits)
            @test qubo.status === :optimal && qubo.termination === :exhausted
            @test qubo.completed_evaluations == length(encodings) &&
                  !isempty(qubo.counterexamples)
            @test qubo.candidate === direct && qubo.score == (capacity == 2 ? 0 : 2)
        end
    end

    @testset "Indexed binPacking enforces conditions only on occupied bins" begin
        leaf = row_network((; pair_vars = [2, 1, 1], filter_val = 0, op = (<=), val = 4),
            :weights_at_value, :condition_residual)
        guard = selected_network((; vals = [0, 1]),
            [CN.SimpleFilter, CN.Transformation,
                CN.Arithmetic, CN.Aggregation, CN.Comparison],
            (:filter_ne_vals, :id, :sum, :count_elements, :id))
        guard_component = CN.ICNComponent(
            guard; bindings = ((; vals = CN.ParameterReference(:vals)),),
            repetitions = (:vals_domain,))
        bindings = ((; pair_vars = CN.ParameterReference(:pair_vars),
            vals = CN.ParameterReference(:vals)),)
        occupied = CN.ICNComponent(
            leaf; bindings, repetitions = ((:vals_rows, :when_value_present),))
        listed = CN.ICNComponent(leaf; bindings, repetitions = (:vals_rows,))
        full = CN.composition(CN.ComposedICN([occupied, guard_component]))
        candidates = [CN.composition(CN.ComposedICN([listed, guard_component])),
            full, CN.composition(CN.ComposedICN([occupied]))]
        for (kind, op, initial) in (("limits", (<=), [4, -1]), ("loads", (==), [4, 7]))
            packing = decode("""
              <binPacking><list>a b c</list><sizes>2 1 1</sizes><$kind>p q</$kind></binPacking>
              """)
            function oracle(x, targets)
                XCSP3.satisfies_packing(packing,
                    Dict("a" => x[1], "b" => x[2], "c" => x[3],
                        "p" => targets[1], "q" => targets[2]))
            end
            function parameters(targets)
                (; pair_vars = [2, 1, 1],
                    vals = Any[0 (op, targets[1]); 1 (op, targets[2])])
            end
            values = assignments(3, -1:2)
            witness = first_witness(candidates, values,
                (candidate, x) -> iszero(candidate(x; parameters(initial)...)),
                x -> oracle(x, initial))
            @test witness === full
            @test coverage_case!(:bin_packing, Symbol(kind)).core_section !== nothing
            for targets in ([4, 7], [3, 1], [-1, 4], [2, 2]), x in values
                @test iszero(witness(x; parameters(targets)...)) == oracle(x, targets)
            end
            @test occursin("when_value_present", CN.code(witness, :maths))
        end
    end

    @testset "Precedence orders first occurrences and optionally requires coverage" begin
        layers = [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison]
        position = selected_network(
            (; val = 0), layers, (:first_equal_position, :sum, :sum, :id))
        ordered = selected_network((; op = (<=), val = 0), layers,
            (:disjoint_pair_differences, :sum, :sum, :condition_residual))
        present = selected_network((; op = (<=), val = 3), layers,
            (:id, :sum, :sum, :condition_residual))
        components = [
            CN.ICNComponent(
                position; bindings = ((; vals = CN.ParameterReference(:vals)),),
                repetitions = (:vals,)),
            CN.ICNComponent(ordered; inputs = (CN.ComponentReference(1; branches = true),),
                bindings = ((; op = (<=), val = 0),), repetitions = (:adjacent_pairs,)),
            CN.ICNComponent(present; inputs = (CN.ComponentReference(1; branches = true),),
                bindings = ((; op = (<=), val = CN.ParameterReference(:length)),),
                repetitions = (:singletons,))
        ]
        network = CN.ComposedICN(components)
        order_only = CN.composition(output_selection!(network, (false, true, false)))
        coverage_only = CN.composition(output_selection!(network, (false, false, true)))
        combined = CN.composition(output_selection!(network, (false, true, true)))
        @test occursin("first_equal_position", CN.code(combined, :maths))
        cases = (
            (:explicit, "<list>a b c</list><values>2 0 1</values>", [2, 0, 1], false),
            (:covered, "<list>a b c</list><values covered=\"true\">2 0 1</values>",
                [2, 0, 1], true),
            (:implicit, "<list>a b c</list>", [0, 1, 2, 3], false),
            (:inline_implicit, "a b c", [0, 1, 2, 3], false)
        )
        values = assignments(3, 0:3)
        declared_domains = Dict("a" => [(0, 3)], "b" => [(0, 3)], "c" => [(0, 3)])
        for (variant, body, vals, covered) in cases
            precedence = decode("<precedence>$body</precedence>")
            function concept(x)
                XCSP3.satisfies_precedence(precedence, Dict(zip(["a", "b", "c"], x));
                    domains = declared_domains)
            end
            candidates = covered ? [order_only, combined, coverage_only] :
                         [coverage_only, order_only, combined]
            witness = first_witness(candidates, values,
                (candidate, x) -> iszero(candidate(x; vals, length = Base.length(x))), concept)
            @test witness === (covered ? combined : order_only)
            @test count(concept, values) in 1:(length(values) - 1)
            @test coverage_case!(:precedence, variant).core_section !== nothing
        end

        @testset "Explicit precedence ranks prefix formulations" begin
            names = ["a", "b", "c"]
            source = decode("<precedence><list>a b c</list><values>0 1</values></precedence>")
            rows = assignments(3, 0:2)
            concept(row) = XCSP3.satisfies_precedence(source, Dict(zip(names, row)))
            @test count(concept, rows) == 14
            @test !concept([2, 2, 1]) && concept([2, 0, 1])

            function prefix(n)
                return CN.RoutedComposition(order_only; input = CN.InputReference(1:n),
                    parameters = (; vals = [0, 1], length = n))
            end
            prefixes = map(prefix, 1:3)
            redundant = CN.AdditiveComposition(prefixes...)
            incomplete = CN.AdditiveComposition(prefixes[1:2]...)
            compact = CN.AdditiveComposition(last(prefixes))
            icns = [redundant, incomplete, compact]
            objective(candidate) = length(candidate.components)
            limited = learn_icn_composition(
                icns, rows, concept; objective, max_evaluations = 1)
            @test limited.status === :feasible && limited.termination === :evaluation_limit
            @test limited.candidate === redundant && limited.score == 3
            icn = learn_icn_composition(icns, rows, concept; objective)
            @test icn.status === :optimal && icn.termination === :exhausted
            @test icn.completed_evaluations == length(icns) && !isempty(icn.counterexamples)
            @test icn.candidate === compact && icn.score == 1

            # Positions 1, 2 and 3 denote source values 0, 1 and the neutral 2.
            # A first 1 before any 0 is forbidden at each prefix length.
            forbidden = [(; scope = (1,), conflicts = [(2,)]),
                (; scope = (1, 2), conflicts = [(3, 2)]),
                (; scope = (1, 2, 3), conflicts = [(3, 3, 2)])]
            sizes = fill(3, length(names))
            max_auxiliary_bits = 6
            direct = QUBOConstraints.forbidden_tables_qubo(
                sizes, forbidden; max_auxiliary_bits)
            truncated = QUBOConstraints.forbidden_tables_qubo(
                sizes, forbidden[1:2]; max_auxiliary_bits)
            prefix_supports = [(;
                scope = (1, 2), supports = [(1, 1), (1, 2), (1, 3), (3, 1), (3, 3)])]
            generic = QUBOConstraints.forbidden_tables_qubo(sizes, forbidden[3:3];
                supports = prefix_supports, max_auxiliary_bits)
            indexed_rows = [row .+ 1 for row in rows]
            indexed_concept(row) = concept(row .- 1)
            checked = learn_qubo_composition(
                [generic], indexed_rows, indexed_concept; max_auxiliary_bits)
            @test checked.status === :optimal && checked.score == 6
            encodings = [direct, truncated, generic]
            qubo = learn_qubo_composition(
                encodings, indexed_rows, indexed_concept; max_auxiliary_bits)
            @test qubo.status === :optimal && qubo.termination === :exhausted
            @test qubo.completed_evaluations == length(encodings) &&
                  !isempty(qubo.counterexamples)
            @test qubo.candidate === direct && qubo.score == 1
        end
    end

    @testset "Slide by routing scopes to an ICN or table composition" begin
        row = CN.composition(row_network((; pair_vars = [1, 1], op = (==), val = 1),
            :prod, :condition_residual))
        patterns = [[0, 0], [0, 1], [1, 0]]
        table_row = row_network((; pair_vars = [0, 1]), :aligned_not_equal, :id)
        table = CN.compose_parameter_rows(table_row; reduction = :exists_min)
        cases = (
            (:integer_intension, 4, "", "", "<intension>eq(add(%0,%1),1)</intension>",
                [(1, 2), (2, 3), (3, 4)], row, (; pair_vars = [1, 1], op = (==), val = 1)),
            (:integer_extension, 4, " circular=\"true\"", "",
                "<extension><list>%0 %1</list><supports>(0,0)(0,1)(1,0)</supports></extension>",
                [(1, 2), (2, 3), (3, 4), (4, 1)], table, (; pair_vars = patterns)),
            (:linear_offset, 4, "", " offset=\"2\"",
                "<intension>eq(add(%0,%1),1)</intension>",
                [(1, 2), (3, 4)], row, (; pair_vars = [1, 1], op = (==), val = 1)),
            (:circular, 5, " circular=\"true\"", " offset=\"2\"",
                "<intension>eq(%0,%1)</intension>",
                [(1, 2), (3, 4), (5, 1)], row, (; pair_vars = [1, -1], op = (==), val = 0))
        )
        for (variant, n, slide_attrs, list_attrs, template, positions, component, parameters) in cases
            names = ["x$i" for i in 1:n]
            slide = decode("<slide$slide_attrs><list$list_attrs>$(join(names, " "))</list>$template</slide>")
            windows = map(positions) do indices
                CN.RoutedComposition(
                    component; input = CN.InputReference(collect(indices)), parameters)
            end
            full = CN.AdditiveComposition(windows...)
            truncated = CN.AdditiveComposition(windows[1:(end - 1)]...)
            redundant = CN.AdditiveComposition(windows..., first(windows))
            grammar = [redundant, truncated, full, CN.AdditiveComposition(last(windows))]
            values = assignments(n, 0:1)
            concept(x) = XCSP3.satisfies_slide(slide, Dict(zip(names, x)))
            objective(candidate) = length(candidate.components)

            # With no initial examples, grammar order proposes the redundant
            # feasible composition first, before any cheaper candidate is checked.
            limited = learn_icn_composition(
                grammar, values, concept; objective, max_evaluations = 1)
            @test limited.status === :feasible && limited.termination === :evaluation_limit
            @test limited.completed_evaluations == 1
            @test limited.candidate === redundant && limited.score == length(positions) + 1

            best = learn_icn_composition(grammar, values, concept; objective)
            @test best.status === :optimal && best.termination === :exhausted
            @test best.completed_evaluations == length(grammar)
            @test best.scope == (; candidates = length(grammar), witnesses = length(values))
            @test best.candidate === full && best.score == length(positions)
            @test !isempty(best.counterexamples)

            # Encode the local relations in one-based binary domain positions.
            supports = if variant === :integer_extension
                [(1, 1), (1, 2), (2, 1)]
            elseif variant === :circular
                [(1, 1), (2, 2)]
            else
                [(1, 2), (2, 1)]
            end
            allowed = [(i, j) in supports for i in 1:2, j in 1:2]
            sizes = fill(2, n)
            tables = [(; scope, allowed) for scope in positions]
            compact = binary_tables_qubo(sizes, tables)
            incomplete = binary_tables_qubo(sizes, tables[1:(end - 1)])
            generic = QUBOConstraints.finite_tables_qubo(
                sizes, [(; scope, supports) for scope in positions])
            indexed_values = [value .+ 1 for value in values]
            indexed_concept(indices) = concept(indices .- 1)
            max_auxiliary_bits = 12

            generic_check = learn_qubo_composition(
                [generic], indexed_values, indexed_concept; max_auxiliary_bits)
            @test generic_check.status === :optimal &&
                  generic_check.termination === :exhausted
            @test generic_check.candidate === generic
            @test generic_check.score == length(positions) * length(supports) > 0

            encodings = [compact, incomplete, generic]
            qubo = learn_qubo_composition(
                encodings, indexed_values, indexed_concept; max_auxiliary_bits)
            @test qubo.status === :optimal && qubo.termination === :exhausted
            @test qubo.completed_evaluations == length(encodings)
            @test qubo.scope ==
                  (; candidates = length(encodings), witnesses = length(values))
            @test qubo.candidate === compact && qubo.score == 0
            @test !isempty(qubo.counterexamples)
            @test count(concept, values) in 1:(length(values) - 1)
            @test coverage_case!(:slide, variant).core_section !== nothing
        end
    end

    @testset "Every constraint variant in XCSP3-core has a replay case" begin
        entries = XCSP3.coverage_registry().entries
        required = Set{Tuple{Symbol, Symbol}}()
        for i in eachindex(entries)
            entry = entries[i]
            if entry.variant !== :section && !entry.proof_only &&
               entry.core_section !== nothing &&
               startswith(entry.core_section, r"[456]\.")
                push!(required, (entry.family, entry.variant))
            end
        end
        missing = sort!(collect(setdiff(required, witnessed)))
        @test isempty(missing)
    end

    @testset "Global Constraint Catalog arithmetic relations transfer to reserved domains" begin
        # Source definitions and examples, GCCat 5.1, 5.302 and 5.341.
        # https://sofdem.github.io/gccat/gccat/Cabs_value.html
        # https://sofdem.github.io/gccat/gccat/Copposite_sign.html
        # https://sofdem.github.io/gccat/gccat/Csame_sign.html
        left, right = CN.InputReference.(1:2)
        magnitude = view_grammar(((:abs, (right,)),), 2, 1, (:id, :neg, :abs);
            bindings = (; op = (==), val = left))
        signed = vcat((view_grammar(((:mul, (left, right)),), 2, 1, (:add, :sub, :mul);
                           bindings = (; op, val = 0)) for op in (
            (<), (<=), (>), (>=), (==)))...)
        abs_oracle(x) = x[1] >= 0 && (x[1] == x[2] || x[1] == -x[2])
        sign_oracle(x, same) = any(iszero, x) || (signbit(x[1]) == signbit(x[2])) == same
        wide = big(2)^80
        signed_reserved = ([-wide, -8, 6, 7, wide], [-wide, -3, 0, 1, 7, wide])
        cases = (
            (:abs_value, magnitude, abs_oracle, (1:6, -2:3),
                ([0, 7, 8, wide], [-wide, -8, 0, 7, wide]), (8, -8)),
            (:opposite_sign, signed, x -> sign_oracle(x, false),
                (-2:2, -2:2), signed_reserved, (6, -3)),
            (:same_sign, signed, x -> sign_oracle(x, true),
                (-2:2, -2:2), signed_reserved, (7, 1))
        )
        accepts(candidate, x) = iszero(candidate(collect(x)))
        function encode(candidate, domains)
            mask = [accepts(candidate, (a, b)) for a in domains[1], b in domains[2]]
            return binary_tables_qubo(
                length.(domains), ((; scope = (1, 2), allowed = mask),))
        end
        for (relation, grammar, oracle, training, reserved, example) in cases
            @testset "$relation" begin
                witnesses = vec([collect(row) for row in Iterators.product(training...)])
                positions = vec(collect(Iterators.product(map(eachindex, training)...)))
                decode_training(row) = (training[1][row[1]], training[2][row[2]])
                icn = learn_icn_composition(
                    grammar, witnesses, oracle; objective = Returns(1))
                encodings = map(candidate -> encode(candidate, training), grammar)
                qubo = learn_qubo_composition(
                    encodings, positions, row -> oracle(decode_training(row));
                    max_auxiliary_bits = 0)
                @test icn.status === qubo.status === :optimal
                @test icn.completed_evaluations == qubo.completed_evaluations ==
                      length(grammar)
                @test !isempty(icn.counterexamples) && !isempty(qubo.counterexamples)
                selected = findfirst(candidate -> candidate === qubo.candidate, encodings)
                @test grammar[selected] === icn.candidate

                # The selected grammar member is fixed before materializing the reserved mask.
                replay = encode(grammar[selected], reserved)
                @test oracle(example) && accepts(icn.candidate, example)
                for (i, a) in pairs(reserved[1]), (j, b) in pairs(reserved[2])
                    @test !(a in training[1] && b in training[2])
                    expected = oracle((a, b))
                    @test accepts(icn.candidate, (a, b)) == expected
                    bits = zeros(Int, size(replay.matrix, 1))
                    bits[replay.variables[1][i]] = bits[replay.variables[2][j]] = 1
                    energy = dot(bits, replay.matrix, bits) + replay.offset
                    @test energy >= 0 && iszero(energy) == expected
                end
            end
        end
    end

    @testset "GCCat among transfers across arity, membership and target" begin
        # GCCat 5.23 https://sofdem.github.io/gccat/gccat/Camong.html
        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        grammar = [(; membership, shift) for membership in (false, true)
                   for shift in (1, 0)]
        function compose_among(candidate)
            filter = candidate.membership ? :filter_equal_vals : :id
            network = CN.composition(selected_network((; vals = [1], op = (==), val = 2),
                layers, (filter, :id, :sum, :count_elements, :condition_residual)))
            return (row; included, target) -> Base.invokelatest(network, row;
                vals = included, op = (==), val = target + candidate.shift)
        end
        function encode_among(candidate, domains, included, target)
            layout = QUBOConstraints._one_hot_layout(length.(domains), ())
            bits = [bit for (domain, group) in zip(domains, layout.variables)
                    for (value, bit) in zip(domain, group)
                    if !candidate.membership || value in included]
            penalty_offset = QUBOConstraints._add_linear_square!(layout.matrix, bits,
                ones(Int, length(bits)), target + candidate.shift)
            return (;
                layout.matrix, layout.variables, offset = layout.offset + penalty_offset)
        end
        oracle(row, included, target) = sum(value -> count(==(value), row), included) ==
                                        target
        function energy(encoding, positions)
            bits = zeros(Int, size(encoding.matrix, 1))
            for (group, index) in zip(encoding.variables, positions)
                bits[group[index]] = 1
            end
            return dot(bits, encoding.matrix, bits) + encoding.offset
        end

        training = ntuple(_ -> 0:2, 4)
        included, target = [1], 2
        witnesses = vec([collect(row) for row in Iterators.product(training...)])
        positions = vec(collect(Iterators.product(map(eachindex, training)...)))
        compositions = map(compose_among, grammar)
        encodings = [encode_among(candidate, training, included, target)
                     for candidate in grammar]
        icn = learn_icn_composition(
            compositions, witnesses, row -> oracle(row, included, target);
            parameters = (; included, target), objective = Returns(1))
        qubo = learn_qubo_composition(
            encodings, positions, row -> oracle(row .- 1, included, target);
            max_auxiliary_bits = 0)
        @test icn.status === qubo.status === :optimal
        @test icn.completed_evaluations == qubo.completed_evaluations == length(grammar)
        @test !isempty(icn.counterexamples) && !isempty(qubo.counterexamples)
        winner = findfirst(candidate -> candidate === qubo.candidate, encodings)
        @test compositions[winner] === icn.candidate

        wide = big(2)^80
        held_out = ntuple(_ -> wide .+ (0:4), 5)
        members, expected_count = [wide + 1, wide + 3], 3
        replay = encode_among(grammar[winner], held_out, members, expected_count)
        @test size(replay.matrix, 1) == sum(length, held_out)
        accepted = 0
        for indices in Iterators.product(map(eachindex, held_out)...)
            row = [held_out[i][indices[i]] for i in eachindex(held_out)]
            expected = oracle(row, members, expected_count)
            @test iszero(icn.candidate(row; included = members, target = expected_count)) ==
                  expected
            cost = energy(replay, indices)
            @test cost >= 0 && iszero(cost) == expected
            accepted += expected
        end
        @test accepted == binomial(5, 3) * 2^3 * 3^2

        catalog_row, catalog_values = [4, 5, 5, 4, 1], [1, 5, 8]
        catalog_encoding = encode_among(
            grammar[winner], Tuple([value] for value in catalog_row), catalog_values, 3)
        @test oracle(catalog_row, catalog_values, 3)
        @test iszero(icn.candidate(catalog_row; included = catalog_values, target = 3))
        @test iszero(energy(catalog_encoding, (1, 1, 1, 1, 1)))
    end

    @testset "GCCat among_seq transfers across arity, window and bounds" begin
        # GCCat 5.28 https://sofdem.github.io/gccat/gccat/Camong_seq.html
        grammar = [(; membership, stride, interval)
                   for membership in (false, true) for stride in (2, 1)
                   for interval in (false, true)]
        layers = [CN.SimpleFilter, CN.Transformation,
            CN.Arithmetic, CN.Aggregation, CN.Comparison]
        starts(n, width, candidate) = 1:(candidate.stride):(n - width + 1)
        targets(candidate, bounds) = candidate.interval ? bounds :
                                     (first(bounds):first(bounds))
        window_counts(row, config) = [count(in(config.included),
                                          @view row[start:(start + config.width - 1)])
                                      for start in 1:(length(row) - config.width + 1)]
        oracle(row, config) = all(in(config.bounds), window_counts(row, config))
        function compose_sequence(candidate)
            filter = candidate.membership ? :filter_equal_vals : :id
            network = CN.composition(selected_network((; vals = [1], op = in, val = 0:1),
                layers, (filter, :id, :sum, :count_elements, :condition_residual)))
            return (row; config) -> sum(starts(
                length(row), config.width, candidate)) do start
                Base.invokelatest(network, row[start:(start + config.width - 1)];
                    vals = config.included, op = in, val = targets(
                        candidate, config.bounds))
            end
        end
        function encode_sequence(candidate, config)
            windows = starts(length(config.domains), config.width, candidate)
            allowed = targets(candidate, config.bounds)
            layout = QUBOConstraints._one_hot_layout(
                length.(config.domains), fill(length(allowed), length(windows)))
            offset = layout.offset
            for (start, selectors) in zip(windows, layout.selectors)
                source = [bit for i in start:(start + config.width - 1)
                          for (value, bit) in zip(config.domains[i], layout.variables[i])
                          if !candidate.membership || value in config.included]
                offset += QUBOConstraints._add_linear_square!(layout.matrix, selectors,
                    ones(Int, length(selectors)), 1)
                offset += QUBOConstraints._add_linear_square!(
                    layout.matrix, [source; collect(selectors)],
                    [ones(Int, length(source)); -collect(allowed)])
            end
            return (; layout.matrix, layout.variables, offset)
        end
        function minimum_energy(encoding, positions)
            bits = zeros(Int, size(encoding.matrix, 1))
            for (group, position) in zip(encoding.variables, positions)
                bits[group[position]] = 1
            end
            auxiliary = (last(last(encoding.variables)) + 1):length(bits)
            return minimum(0:((1 << length(auxiliary)) - 1)) do mask
                for (shift, bit) in enumerate(auxiliary)
                    bits[bit] = (mask >> (shift - 1)) & 1
                end
                encoding.offset + dot(bits, encoding.matrix, bits)
            end
        end
        row_at(config, positions) = [domain[position]
                                     for (domain, position) in zip(
            config.domains, positions)]
        positions(config) = vec(collect(Iterators.product(map(
            eachindex, config.domains)...)))
        fixture(n, domain, included, width, bounds) = (;
            domains = ntuple(_ -> domain, n), included, width, bounds)
        training = fixture(4, 0:2, [1], 2, 0:1)
        training_positions = positions(training)
        witnesses = [row_at(training, row) for row in training_positions]
        compositions = map(compose_sequence, grammar)
        encodings = [encode_sequence(candidate, training) for candidate in grammar]
        icn = learn_icn_composition(compositions, witnesses, row -> oracle(row, training);
            parameters = (; config = training), objective = Returns(1))
        qubo = learn_qubo_composition(
            encodings, training_positions, row -> oracle(row_at(training, row), training);
            max_auxiliary_bits = 6)
        @test icn.status === qubo.status === :optimal
        @test icn.completed_evaluations == qubo.completed_evaluations == length(grammar)
        @test !isempty(icn.counterexamples) && !isempty(qubo.counterexamples)
        winner = findfirst(candidate -> candidate === qubo.candidate, encodings)
        @test compositions[winner] === icn.candidate
        @test grammar[winner] == (; membership = true, stride = 1, interval = true)

        catalog_row = [9, 2, 4, 5, 5, 7, 2]
        catalog = (;
            domains = Tuple([value] for value in catalog_row), included = [0, 2, 4, 6, 8],
            width = 4, bounds = 1:2)
        @test window_counts(catalog_row, catalog) == [2, 2, 1, 1]
        for (config, accepted_count) in ((fixture(5, -2:1, [-2, 1], 3, 1:2), 512),
            (fixture(6, [4, 7, 9], [4, 9], 4, 2:3), 340), (catalog, 1))
            replay = encode_sequence(grammar[winner], config)
            accepted = icn_agreements = qubo_agreements = 0
            held_out = positions(config)
            for indices in held_out
                row = row_at(config, indices)
                expected = oracle(row, config)
                residual = icn.candidate(row; config)
                energy = minimum_energy(replay, indices)
                icn_agreements += isfinite(residual) && residual >= 0 &&
                                  iszero(residual) == expected
                qubo_agreements += energy >= 0 && iszero(energy) == expected
                accepted += expected
            end
            @test icn_agreements == qubo_agreements == length(held_out)
            @test accepted == accepted_count
        end
    end

    @testset "Global Constraint Catalog minimum distance transfers across threshold and arity" begin
        # GCCat 5.11 https://sofdem.github.io/gccat/gccat/Call_min_dist.html
        left, right = CN.InputReference.(1:2)
        slots = ((:sub, (left, right)), (:abs, (CN.ViewReference(1),)))
        leaves = vcat((view_grammar(slots, 2, 2, (:id, :abs);
                           bindings = (; op, val = CN.ParameterReference(:limit)), runtime = (;
                               limit = 2))
        for op in ((>), (==), (>=)))...)
        grammar = [(; leaf, all_pairs) for all_pairs in (false, true) for leaf in leaves]
        scopes(n, all_pairs) = [(i, j) for i in 1:n
                                for j in (i + 1):n if all_pairs || j == i + 1]
        function compose_pairs(candidate, n)
            return CN.AdditiveComposition((CN.RoutedComposition(candidate.leaf;
                                               input = CN.InputReference(collect(scope)), parameters = (;
                                                   limit = CN.ParameterReference(:limit)))
            for scope in scopes(n, candidate.all_pairs))...)
        end
        function encode(candidate, domains, limit)
            tables = map(scopes(length(domains), candidate.all_pairs)) do scope
                i, j = scope
                allowed = [iszero(candidate.leaf([a, b]; limit))
                           for a in domains[i], b in domains[j]]
                return (; scope, allowed)
            end
            return binary_tables_qubo(length.(domains), tables)
        end
        function oracle(x, limit)
            sorted = sort!(collect(x))
            return all(i -> sorted[i + 1] - sorted[i] >= limit, 1:(length(sorted) - 1))
        end
        function zero_energy(encoding, positions)
            bits = zeros(Int, size(encoding.matrix, 1))
            for (group, position) in zip(encoding.variables, positions)
                bits[group[position]] = 1
            end
            return iszero(dot(bits, encoding.matrix, bits) + encoding.offset)
        end

        training = (0:4, 0:4, 0:4)
        witnesses = vec([collect(row) for row in Iterators.product(training...)])
        positions = vec(collect(Iterators.product(map(eachindex, training)...)))
        compositions = map(candidate -> compose_pairs(candidate, 3), grammar)
        icn = learn_icn_composition(compositions, witnesses, row -> oracle(row, 2);
            parameters = (; limit = 2), objective = candidate -> length(candidate.components))
        encodings = map(candidate -> encode(candidate, training, 2), grammar)
        qubo = learn_qubo_composition(encodings, positions, row -> oracle(row .- 1, 2);
            max_auxiliary_bits = 0)
        @test icn.status === qubo.status === :optimal
        @test icn.completed_evaluations == qubo.completed_evaluations == 12
        @test !isempty(icn.counterexamples) && !isempty(qubo.counterexamples)
        selection = findfirst(candidate -> candidate === qubo.candidate, encodings)
        @test compositions[selection] === icn.candidate && grammar[selection].all_pairs

        chosen = grammar[selection]
        replay = compose_pairs(chosen, 4)
        wide = big(2)^80
        reserved = ntuple(_ -> wide .+ [0, 2, 3, 6, 9], 4)
        replay_qubo = encode(chosen, reserved, 3)
        source = Iterators.product(map(eachindex, reserved)...)
        accepted = 0
        for positions in source
            row = [reserved[i][positions[i]] for i in eachindex(reserved)]
            expected = oracle(row, 3)
            @test iszero(replay(row; limit = 3)) == expected
            @test zero_energy(replay_qubo, positions) == expected
            accepted += expected
        end
        @test accepted == factorial(4)

        # Published GCCat XML fixture, with the original unsorted variable order.
        example = [5, 1, 9, 3]
        @test oracle(example, 2) && iszero(replay(example; limit = 2))
        @test zero_energy(
            encode(chosen, Tuple([value] for value in example), 2), (1, 1, 1, 1))

        @testset "GCCat alldifferent_modulo transfers across modulus and arity" begin
            # https://sofdem.github.io/gccat/gccat/Calldifferent_modulo.html
            raw_pair(values; limit) = first(values) == last(values)
            modular_pair(values; limit) = iszero(mod(first(values) - last(values), limit))
            modulo_oracle(values, modulus) = allunique(mod.(values, modulus))
            candidates = [(; leaf, all_pairs) for all_pairs in (false, true)
                          for leaf in (raw_pair, modular_pair)]
            networks = [compose_pairs(candidate, 3) for candidate in candidates]
            quadratics = [encode(candidate, training, 3) for candidate in candidates]
            train_labels = row -> modulo_oracle(row, 3)
            learned_icn = learn_icn_composition(networks, witnesses, train_labels;
                parameters = (; limit = 3), objective = candidate -> length(candidate.components))
            learned_qubo = learn_qubo_composition(quadratics, positions,
                row -> train_labels(row .- 1); max_auxiliary_bits = 0)
            @test learned_icn.status === learned_qubo.status === :optimal
            @test learned_icn.completed_evaluations == learned_qubo.completed_evaluations ==
                  4
            @test !isempty(learned_icn.counterexamples) &&
                  !isempty(learned_qubo.counterexamples)
            winner = findfirst(
                candidate -> candidate === learned_qubo.candidate, quadratics)
            @test networks[winner] === learned_icn.candidate

            held_out = (wide .+ (0:4), -wide .+ (0:4), 10:14, -14:-10)
            chosen_modulo = candidates[winner]
            replay_modulo = compose_pairs(chosen_modulo, 4)
            quadratic_modulo = encode(chosen_modulo, held_out, 5)
            held_out_count = 0
            for indices in Iterators.product(map(eachindex, held_out)...)
                row = [held_out[i][indices[i]] for i in eachindex(held_out)]
                expected = modulo_oracle(row, 5)
                @test iszero(replay_modulo(row; limit = 5)) == expected
                @test zero_energy(quadratic_modulo, indices) == expected
                held_out_count += expected
            end
            @test held_out_count == 120

            catalog_example = [25, 1, 14, 3]
            @test iszero(replay_modulo(catalog_example; limit = 5))
            @test zero_energy(
                encode(chosen_modulo, Tuple([v] for v in catalog_example), 5),
                (1, 1, 1, 1))
        end
    end
end
