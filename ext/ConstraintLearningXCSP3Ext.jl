module ConstraintLearningXCSP3Ext

import CompositionalNetworks: AbstractICN
import ConstraintLearning: learn_icn_composition, learn_qubo_composition
import ConstraintLearning: _composition_stop_check, _CompositionSearchStopped,
                           _learn_qubo_composition
import QUBOConstraints: binary_tables_qubo, finite_tables_qubo, forbidden_tables_qubo
import XCSP3

_includes_cell(::Nothing, value) = true
_includes_cell(cell::Integer, value) = cell == value
_includes_cell(cell::AbstractVector, value) = value in cell
function _includes_cell(cell::Tuple, value)
    (isnothing(first(cell)) || first(cell) <= value) &&
        (isnothing(last(cell)) || value <= last(cell))
end

function _expression_variables!(names, expression)
    if expression isa XCSP3.ExpressionReference
        push!(names, expression.name)
    elseif expression isa XCSP3.ExpressionCall
        foreach(operand -> _expression_variables!(names, operand), expression.operands)
    end
    return names
end

_expression_variables(expression) = unique!(_expression_variables!(String[], expression))

function _finite_relation(constraint, domains, max_witnesses; check_stop = Returns(nothing))
    max_witnesses > 0 || throw(ArgumentError("witness budget must be positive"))
    arguments = constraint.arguments
    constraint.semantic in (:extension, :intension) && !hasproperty(arguments, :element) &&
        !hasproperty(arguments, :hybrid) &&
        all(name -> name in ("id", "class"), keys(constraint.attributes)) ||
        throw(ArgumentError("expected an ordinary integer XCSP3 extension or intension constraint"))
    XCSP3.validate_core_constraint(constraint)
    is_table = constraint.semantic === :extension
    variables = is_table ? unique(arguments.list) :
                _expression_variables(arguments.expression)
    isempty(variables) &&
        throw(ArgumentError("composition search requires at least one source variable"))
    source_domains = map(name -> domains[name], variables)
    all(domain -> domain isa AbstractVector && !isempty(domain), source_domains) ||
        throw(ArgumentError("source domains must be nonempty vectors or ranges"))
    sizes = Tuple(length.(source_domains))
    prod(big.(sizes)) <= max_witnesses ||
        throw(ArgumentError("source domains exceed witness budget"))
    values = try
        map(source_domains) do domain
            converted = BigInt[]
            seen = Set{BigInt}()
            for value in domain
                check_stop()
                value isa Integer && !(value isa Bool) && !(value in seen) ||
                    throw(ArgumentError("source domains must contain distinct integers"))
                converted_value = BigInt(value)
                push!(seen, converted_value)
                push!(converted, converted_value)
            end
            return converted
        end
    catch error
        error isa _CompositionSearchStopped || rethrow()
        return (; variables, values = Vector{BigInt}[], sizes, stopped = error.reason)
    end
    verifier = is_table ? XCSP3.satisfies_extension : XCSP3.satisfies_intension
    concept(input) = verifier(constraint, Dict(zip(variables, input)))
    return (; variables, values, sizes, concept)
end

function _finite_relation(instance::XCSP3.Instance; max_witnesses,
        max_variables, check_stop = Returns(nothing))
    (; variables, values, feasible, local_relations) = XCSP3.prepare_finite_integer_verifier(
        instance;
        max_assignments = max_witnesses, max_variables, check_stop)
    isempty(variables) &&
        throw(ArgumentError("composition search requires at least one source variable"))
    concept(input) = feasible(Dict(zip(variables, input)))
    return (; variables, values, sizes = Tuple(length.(values)), concept, local_relations)
end

"""
    learn_icn_composition(grammar, constraint::XCSP3.CoreConstraint, domains;
        max_witnesses, kwargs...)

Search an ICN network or a vector of callable ICN compositions against an
integer XCSP3 extension table or intension predicate. Enumerate the complete
product of the declared finite domains, bounded by `max_witnesses`, and pass
exact integer vectors to the candidates. Repeated references share a value.
The result includes the variable order and domains used for certification.
Time and cancellation cover source preparation, witness construction and search.
Other keywords configure the ICN search.
"""
function learn_icn_composition(grammar::Union{AbstractICN, AbstractVector},
        constraint::XCSP3.CoreConstraint, domains::AbstractDict; max_witnesses::Integer,
        time_limit::Real = Inf, cancelled = nothing, kwargs...)
    check_stop = _composition_stop_check(time_limit, cancelled)
    prepare() = _finite_relation(constraint, domains, max_witnesses; check_stop)
    return _learn_icn_relation(grammar, prepare, check_stop; kwargs...)
end

"""
    learn_icn_composition(grammar, instance::XCSP3.Instance;
        max_witnesses, max_variables=10000, kwargs...)

Search ICN compositions for the conjunction of all posted constraints in a
finite integer XCSP3 instance. The input vector follows scalar declaration
order. The complete declared product is bounded by `max_witnesses`. Objectives
of a source COP do not participate in the feasibility decision.
"""
function learn_icn_composition(grammar::Union{AbstractICN, AbstractVector},
        instance::XCSP3.Instance; max_witnesses::Integer, max_variables::Integer = 10000,
        time_limit::Real = Inf, cancelled = nothing, kwargs...)
    check_stop = _composition_stop_check(time_limit, cancelled)
    prepare() = _finite_relation(instance; max_witnesses, max_variables, check_stop)
    return _learn_icn_relation(grammar, prepare, check_stop; kwargs...)
end

function _learn_icn_relation(grammar, prepare, check_stop; kwargs...)
    relation = nothing
    witnesses = try
        check_stop()
        relation = prepare()
        hasproperty(relation, :stopped) &&
            throw(_CompositionSearchStopped(relation.stopped))
        vec(map(Iterators.product(relation.values...)) do row
            check_stop()
            collect(row)
        end)
    catch error
        error isa _CompositionSearchStopped || rethrow()
        variables = isnothing(relation) ? String[] : relation.variables
        domains = isnothing(relation) ? Vector{BigInt}[] : relation.values
        witness_count = isnothing(relation) ? 0 : prod(relation.sizes)
        scope = grammar isa AbstractICN ?
                (; candidates = 0, witnesses = witness_count,
            structural_candidates = 0, grammar_exhausted = false) :
                (; candidates = length(grammar), witnesses = witness_count)
        result = (; candidate = nothing, score = nothing,
            status = :unknown, termination = error.reason,
            scope, evaluations = 0, completed_evaluations = 0,
            counterexamples = Int[], variables, domains)
        return grammar isa AbstractICN ? merge(result, (; weights = nothing)) : result
    end
    (; variables, values, concept) = relation
    continue_search() = (check_stop(); false)
    result = learn_icn_composition(
        grammar, witnesses, concept; cancelled = continue_search, kwargs...)
    return merge(result, (; variables, domains = values))
end

"""
    learn_qubo_composition(constraint::XCSP3.CoreConstraint, domains;
        max_witnesses, max_auxiliary_bits, kwargs...)

Search QUBO encodings of an integer XCSP3 extension table or intension predicate
on the given finite domains. Supply a vector or range of distinct integers for
each referenced variable. Predicates must reference at least one variable.
Enumerate the complete product (bounded by `max_witnesses`), project ordinary,
wildcard, compressed and unary-interval cells, and verify candidate energies
against the corresponding XCSP3 verifier. Repeated columns share a source
variable. Conjunctions of unary and binary predicates also offer a candidate
that encodes each predicate separately on shared source bits.

Compare binary masks when applicable, tuple selectors, and direct conflict
patterns within the auxiliary bit ceiling. The result also reports
`formulation`, `variables`, `domains`, and the admitted `formulations` in candidate
order. The search deadline and cancellation cover candidate construction and
verification. An interruption during construction returns an unknown result.
During domain conversion the result can report the source variable order and
the witness scope before materialized domains are available.
An optional `objective(encoding)` ranks the verified encodings that fit the
auxiliary bit ceiling. The default objective counts auxiliary bits.
"""
function learn_qubo_composition(constraint::XCSP3.CoreConstraint, domains::AbstractDict;
        max_witnesses::Integer, max_auxiliary_bits::Integer, time_limit::Real = Inf,
        cancelled = nothing, kwargs...)
    check_stop = _composition_stop_check(time_limit, cancelled)
    relation = _finite_relation(constraint, domains, max_witnesses; check_stop)
    if hasproperty(relation, :stopped)
        scope = (; candidates = 0, witnesses = prod(relation.sizes))
        return (; candidate = nothing, score = nothing,
            status = :unknown, termination = relation.stopped,
            scope, evaluations = 0, completed_evaluations = 0, counterexamples = Int[],
            formulation = nothing, formulations = Symbol[], variables = relation.variables,
            domains = relation.values)
    end
    return _learn_qubo_relation(
        relation, constraint, check_stop; max_auxiliary_bits, kwargs...)
end

"""
    learn_qubo_composition(instance::XCSP3.Instance;
        max_witnesses, max_auxiliary_bits, max_variables=10000,
        max_local_assignments=max_witnesses, max_mixed_formulations=16, kwargs...)

Search finite QUBO table encodings of the feasible assignments to an integer
XCSP3 instance. All constraints are checked by the source verifier. The
instance contributes feasibility labels independently of any COP objective.
Also compare a conjunction of local conflict tables, using at most
`max_local_assignments` rows across all posted scopes to build that candidate.
Set that budget to zero to skip it.
For local scopes of arity three or more, also try replacing each conflict table
with its support table. `max_mixed_formulations` bounds those combinations before
auxiliary-budget filtering. A zero value disables the mixed grammar. When the
bound cuts off combinations, the result records the incomplete grammar.
The deadline and cancellation are shared by construction and verification.
The optional `objective(encoding)` has the same contract as for a single
constraint. It scores admitted encodings of feasibility.
"""
function learn_qubo_composition(instance::XCSP3.Instance; max_witnesses::Integer,
        max_auxiliary_bits::Integer, max_variables::Integer = 10000,
        max_local_assignments::Integer = max_witnesses, max_mixed_formulations::Integer = 16,
        time_limit::Real = Inf, cancelled = nothing, kwargs...)
    max_local_assignments >= 0 || throw(ArgumentError("negative local assignment budget"))
    max_mixed_formulations >= 0 || throw(ArgumentError("negative mixed formulation budget"))
    check_stop = _composition_stop_check(time_limit, cancelled)
    relation = try
        _finite_relation(instance; max_witnesses, max_variables, check_stop)
    catch error
        error isa _CompositionSearchStopped || rethrow()
        return (; candidate = nothing, score = nothing,
            status = :unknown, termination = error.reason,
            scope = (; candidates = 0, witnesses = 0,
                mixed_examined = 0, mixed_exhausted = false),
            evaluations = 0, completed_evaluations = 0, counterexamples = Int[],
            formulation = nothing, formulations = Symbol[], variables = String[], domains = Vector{BigInt}[],
            support_constraint_indices = Int[])
    end
    return _learn_qubo_relation(relation, nothing, check_stop;
        max_auxiliary_bits, max_local_assignments, max_mixed_formulations, kwargs...)
end

function _learn_qubo_relation(relation, constraint, check_stop; max_auxiliary_bits,
        max_local_assignments = 0, max_mixed_formulations = 0, kwargs...)
    max_auxiliary_bits >= 0 || throw(ArgumentError("negative auxiliary bit budget"))
    (; variables, values, sizes, concept) = relation
    scope = ntuple(identity, length(variables))
    accepts(witness) = concept((values[i][witness[i]] for i in scope))
    candidates = NamedTuple[]
    formulations = Symbol[]
    support_scopes = Vector{Int}[]
    function add_candidate(formulation, encoding, supported = Int[])
        check_stop()
        push!(formulations, formulation)
        push!(candidates, encoding)
        push!(support_scopes, supported)
    end
    mixed_examined = 0
    mixed_exhausted = true
    function generate_candidates!(witnesses)
        if max_local_assignments > 0
            tables = _scoped_tables(relation, max_local_assignments, check_stop)
            if tables !== nothing
                encoding = forbidden_tables_qubo(sizes, tables; max_auxiliary_bits)
                isnothing(encoding) || add_candidate(:scoped_conflicts, encoding)
                if max_mixed_formulations > 0
                    optional = findall(
                        table -> length(table.scope) >= 3 && !isempty(table.conflicts),
                        tables)
                    combinations = (big(1) << length(optional)) - 1
                    for mask in big(1):min(combinations, max_mixed_formulations)
                        check_stop()
                        mixed_examined += 1
                        supported = [i
                                     for (bit, i) in enumerate(optional)
                                     if isodd(mask >> (bit - 1))]
                        supports = tables[supported]
                        sum(table -> length(table.supports), supports; init = 0) <=
                        max_auxiliary_bits || continue
                        conflicts = [table
                                     for (i, table) in enumerate(tables) if i ∉ supported]
                        mixed = forbidden_tables_qubo(
                            sizes, conflicts; max_auxiliary_bits, supports)
                        isnothing(mixed) || add_candidate(:scoped_mixed, mixed,
                            [table.constraint_index for table in supports])
                    end
                    mixed_exhausted = mixed_examined == combinations
                end
            end
        end
        if constraint !== nothing && constraint.semantic === :extension
            allowed, direct_patterns = _extension_patterns(
                constraint.arguments, variables, values,
                sizes, scope, witnesses, check_stop)
        else
            allowed = map(witnesses) do witness
                check_stop()
                accepts(witness)
            end
            direct_patterns = witnesses[.!allowed]
            if constraint !== nothing
                tables = _conjunctive_tables(
                    constraint.arguments.expression, variables, values, check_stop)
                isnothing(tables) ||
                    add_candidate(:conjunction, binary_tables_qubo(sizes, tables))
            end
        end
        if length(scope) == 2
            mask = reshape(allowed, sizes)
            add_candidate(:binary, binary_tables_qubo(sizes, ((; scope, allowed = mask),)))
        end
        if count(allowed) <= max_auxiliary_bits
            add_candidate(:supports,
                finite_tables_qubo(sizes, ((; scope, supports = witnesses[allowed]),)))
        end
        conflicts = Iterators.map(direct_patterns) do pattern
            check_stop()
            pattern
        end
        direct = forbidden_tables_qubo(sizes, ((; scope, conflicts),); max_auxiliary_bits)
        isnothing(direct) || add_candidate(:conflicts, direct)
        check_stop()
        isempty(candidates) &&
            throw(ArgumentError("no generated table encoding fits the auxiliary bit budget"))
    end

    interrupted = false
    result = try
        check_stop()
        witnesses = vec(map(Iterators.product(map(width -> 1:width, sizes)...)) do witness
            check_stop()
            witness
        end)
        generate_candidates!(witnesses)
        _learn_qubo_composition(
            candidates, witnesses, accepts, check_stop; max_auxiliary_bits, kwargs...)
    catch error
        error isa _CompositionSearchStopped || rethrow()
        interrupted = true
        stopped_scope = (; candidates = length(candidates), witnesses = prod(sizes))
        (; candidate = nothing, score = nothing,
            status = :unknown, termination = error.reason,
            scope = stopped_scope, evaluations = 0, completed_evaluations = 0, counterexamples = Int[])
    end
    index = findfirst(candidate -> candidate === result.candidate, candidates)
    formulation = isnothing(index) ? nothing : formulations[index]
    summary = (; formulation, formulations, variables, domains = values)
    constraint !== nothing && return merge(result, summary)
    status, termination = result.status, result.termination
    if !mixed_exhausted && termination === :exhausted
        status = isnothing(index) ? :unknown : :feasible
        termination = :formulation_limit
    end
    scope = merge(
        result.scope, (; mixed_examined, mixed_exhausted = mixed_exhausted && !interrupted))
    support_constraint_indices = isnothing(index) ? Int[] : support_scopes[index]
    return merge(
        result, summary, (; status, termination, scope, support_constraint_indices))
end

function _scoped_tables(relation, max_assignments, check_stop)
    (; variables, sizes, values, local_relations) = relation
    constraints = local_relations()
    remaining = big(max_assignments)
    for (; scope) in constraints
        check_stop()
        remaining -= prod(i -> big(sizes[i]), scope; init = big(1))
        remaining >= 0 || return nothing
    end

    tables = NamedTuple[]
    for (constraint_index, (; scope, accepts)) in enumerate(constraints)
        if isempty(scope)
            # A violated constant contributes an unconditional penalty.
            accepts(Dict{String, BigInt}()) || push!(tables,
                (;
                    constraint_index, scope = (1,), supports = Tuple[], conflicts = [(nothing,)]))
            continue
        end
        supports = NTuple{length(scope), Int}[]
        conflicts = similar(supports, 0)
        for row in Iterators.product(map(i -> 1:sizes[i], scope)...)
            check_stop()
            assignment = Dict(variables[i] => values[i][position]
            for (i, position) in zip(scope, row))
            push!(accepts(assignment) ? supports : conflicts, row)
        end
        push!(tables, (; constraint_index, scope, supports, conflicts))
    end
    return tables
end

function _extension_patterns(
        arguments, variables, values, sizes, scope, witnesses, check_stop)
    columns = [findall(==(name), arguments.list) for name in variables]
    unary = length(arguments.list) == 1
    projected = map(collect(arguments.entries)) do entry
        check_stop()
        row = unary ? (entry,) : entry
        map(values, columns) do domain, positions
            [ordinal
             for (ordinal, value) in enumerate(domain)
             if all(position -> _includes_cell(row[position], value), positions)]
        end
    end
    filter!(row -> all(!isempty, row), projected)
    allowed = map(witnesses) do witness
        check_stop()
        matched = any(row -> all(i -> witness[i] in row[i], scope), projected)
        return matched == arguments.positive
    end
    direct_patterns = if arguments.positive
        witnesses[.!allowed]
    else
        Iterators.flatten(Iterators.product(
                              (length(row[i]) == sizes[i] ? (nothing,) : row[i] for i in scope)...)
        for row in projected)
    end
    return allowed, direct_patterns
end

function _conjunctive_tables(expression, variables, values, check_stop)
    length(variables) > 2 && expression isa XCSP3.ExpressionCall &&
        expression.operator === :and || return nothing
    tables = NamedTuple[]
    for operand in expression.operands
        names = _expression_variables(operand)
        1 <= length(names) <= 2 || return nothing
        indices = map(name -> findfirst(==(name), variables), names)
        i, j = first(indices), last(indices)
        rule = XCSP3.CoreConstraint(
            nothing, :intension, (; expression = operand, wrapped = false))
        allowed = map(Iterators.product(values[i], values[j])) do (a, b)
            check_stop()
            i == j && a != b ||
                XCSP3.satisfies_intension(rule, Dict(variables[i] => a, variables[j] => b))
        end
        push!(tables, (; scope = (i, j), allowed))
    end
    return tables
end

end
