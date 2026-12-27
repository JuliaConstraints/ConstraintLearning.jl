"""
    δ(X[, Y]; discrete = true)

Compute the extrema over a collection `X`` or a pair of collection `(X, Y)`.
"""
function δ(X; discrete = true)
    mn, mx = extrema(X)
    return mx - mn + discrete
end

function δ(X, Y; discrete = true)
    return δ(Iterators.flatten((X, Y)); discrete)
end

"""
    sub_eltype(X)

Return the element type of the first element of a collection.
"""
sub_eltype(X) = eltype(first(X))

"""
    domain_size(ds::Number)

Extends the domain_size function when `ds` is number (for dispatch purposes).
"""
domain_size(ds::Number) = ds

"""
    make_training_sets(X, penalty, args...)

Return a pair of solutions and non solutions sets based on `X` and `penalty`.
Supply the training domain size when `penalty` requires `dom_size`.
"""
function make_training_sets(X, penalty, p, ds)
    solutions = Vector[]
    violations = Vector[]
    base_predicate = isnothing(p) ? penalty :
                     (x; kwargs...) -> penalty(x; param = p, kwargs...)
    predicate = base_predicate
    for row in X
        values = collect(row)
        feasible = try
            predicate(values)
        catch error
            error isa UndefKeywordError && error.var === :dom_size || rethrow()
            predicate = x -> base_predicate(x; dom_size = ds)
            predicate(values)
        end
        push!(feasible ? solutions : violations, values)
    end
    return solutions, violations
end

# REVIEW - Is it correct? Make a CI test
function make_training_sets(X, penalty::Vector{T}, _) where {T <: Real}
    solutions = Set{Vector{Int}}()
    non_sltns = Set{Vector{Int}}()

    foreach(
        (c, p) -> (cv = collect(c); push!(p ? non_sltns : solutions, cv)),
        Iterators.zip(X, penalty)
    )

    return solutions, non_sltns
end

"""
    make_set_penalty(X, X̅, args...; kargs)

Return the training assignments and a penalty with targets zero for solutions
and one for violations. An unlabelled assignment has target 0.5.
"""
function make_set_penalty(X, X̅)
    penalty = x -> x ∈ X ? 0.0 : x ∈ X̅ ? 1.0 : 0.5
    X_train = union(X, X̅)
    return X_train, penalty
end

make_set_penalty(X, X̅, ::Nothing) = make_set_penalty(X, X̅)

function make_set_penalty(X, X̅, icn_conf; parameters...)
    dom_size = δ(Iterators.flatten(X), Iterators.flatten(X̅))
    learned = icn(X, X̅; dom_size, metric = icn_conf.metric,
        optimizer = icn_conf.optimizer, parameters...)
    penalty = _learned_penalty(learned, dom_size, length(first(X)))
    X_train = union(X, X̅)
    return X_train, penalty
end
