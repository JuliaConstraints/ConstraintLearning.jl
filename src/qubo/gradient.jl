struct QUBOGradientOptimizer <: QUBOConstraints.AbstractOptimizer
    binarization::Symbol
    η::Float64
    precision::Int
    oversampling::Bool
end

"""
    QUBOGradientOptimizer(; binarization=:one_hot, η=0.001, precision=5,
                            oversampling=false)

Train a QUBO matrix by gradient descent using the exact derivative of the squared error.
"""
function QUBOGradientOptimizer(;
        binarization = :one_hot,
        η = 0.001,
        precision = 5,
        oversampling = false
)
    return QUBOGradientOptimizer(binarization, η, precision, oversampling)
end

"""
    predict(x, Q)

Return the predictions given by `Q` for a given configuration `x`.
"""
predict(x, Q) = transpose(x) * Q * x
predict(x::Vector{Float64}, Q::Matrix{Float64}) = dot(x, Q, x)

"""
    loss(x, y, Q)

Loss of the prediction given by `Q`, a training set `y`, and a given configuration `x`.
"""
loss(x, y, Q) = (predict(x, Q) .- y) .^ 2

function _gradient_step!(Q, x, target, η)
    # Compute the residual once, before changing any entry of Q.
    scale = 2 * (predict(x, Q) - target)
    for j in axes(Q, 2), i in axes(Q, 1)
        Q[i, j] -= η * (scale * x[i] * x[j])
    end
    return Q
end

# Convert a binary feature vector once per example, reusing the same storage
# across training steps. Keep the original representation for the callback.
function _gradient_step!(Q::Matrix{Float64}, x::AbstractVector{Bool}, target, η,
        features::Vector{Float64})
    axes(x) == axes(features) || throw(DimensionMismatch("inconsistent feature width"))
    copyto!(features, x)
    return _gradient_step!(Q, features, target, η)
end

_gradient_step!(Q, x, target, η, features) = _gradient_step!(Q, x, target, η)

function _gradient_step!(Q::Matrix{Float64}, x::Vector{Float64}, target::Real, η::Real)
    axes(Q, 1) == axes(Q, 2) == axes(x, 1) ||
        throw(DimensionMismatch("inconsistent QUBO dimensions"))
    scale = 2 * (predict(x, Q) - target)
    @inbounds for j in axes(Q, 2)
        iszero(x[j]) && isfinite(scale) && isfinite(η) && continue
        @simd for i in axes(Q, 1)
            Q[i, j] -= η * (scale * x[i] * x[j])
        end
    end
    return Q
end

_binary_features(x, domains, binarization) = Bool.(binarize(x, domains; binarization))

"""
    make_df(X, Q, penalty, binarization, domains; feasible_target, threshold)

DataFrame arrangement to output some basic evaluation of a matrix `Q`.
"""
function make_df(X, Q, penalty, binarization, domains; feasible_target, threshold)
    df = DataFrame()
    for (i, x) in enumerate(X)
        if i == 1
            df = DataFrame(transpose(x), :auto)
        else
            push!(df, transpose(x))
        end
    end

    assignments = map(r -> Vector(r), eachrow(df))
    features = binarization === :none ? assignments :
               map(x -> _binary_features(x, domains, binarization), assignments)
    df[!, :penalty] = map(penalty, features)
    df[!, :predict] = map(x -> predict(x, Q), features)

    df[!, :shifted] = df[!, :predict] .- threshold
    df[!, :accurate] = (df[!, :penalty] .== feasible_target) .==
                       (df[!, :predict] .< threshold)

    return df
end

"""
    preliminaries(args)

Preliminaries to the training process in a `QUBOGradientOptimizer` run.
"""
function preliminaries(X, domains, binarization)
    if binarization == :none
        n = length(first(X))
        return X, zeros(n, n)
    else
        Y = map(x -> _binary_features(x, domains, binarization), X)
        n = length(first(Y))
        return Y, zeros(n, n)
    end
end

function preliminaries(X, _)
    n = length(first(X))
    return X, zeros(n, n)
end

function _balanced_examples(targets)
    groups = Dict{Any, Vector{Int}}()
    for (index, target) in enumerate(targets)
        push!(get!(Vector{Int}, groups, target), index)
    end
    order = collect(eachindex(targets))
    count = maximum(length, values(groups))
    for group in sort!(collect(values(groups)); by = first)
        append!(order, Iterators.take(Iterators.cycle(group), count - length(group)))
    end
    return order
end

"""
    train!(Q, X, penalty, η, precision, X_test, oversampling, binarization, domains, penalty_rows)

Training inner method.
"""
function train!(Q, X, penalty, η, precision, X_test, oversampling, binarization, domains,
        penalty_rows)
    targets, penalty = _qubo_targets(penalty, X, penalty_rows)
    order = oversampling ? _balanced_examples(targets) : eachindex(targets)
    features = eltype(X) <: AbstractVector{Bool} ? Vector{Float64}(undef, size(Q, 1)) :
               nothing
    for index in order
        x, target = X[index], targets[index]
        _gradient_step!(Q, x, target, η, features)
    end

    Q .= round.(precision .* Q)

    feasible_target = minimum(targets)
    threshold = minimum(
        (predict(x, Q) for (x, target) in zip(X, targets)
        if target > feasible_target);
        init = Inf)
    # A single-class training set supplies no threshold for classification.
    threshold = isfinite(threshold) ? threshold : missing
    df = make_df(X_test, Q, penalty, binarization, domains; feasible_target, threshold)
    return pretty_table(DataFrames.describe(df[
        !, [:penalty, :predict, :shifted, :accurate]]))
end

function _qubo_targets(penalty, inputs, size_rows)
    try
        return map(penalty, inputs), penalty
    catch error
        error isa UndefKeywordError && error.var === :dom_size || rethrow()
        dom_size = δ(Iterators.flatten(size_rows))
        sized_penalty = x -> penalty(x; dom_size)
        return map(sized_penalty, inputs), sized_penalty
    end
end

@testitem "QUBO source penalty uses domain values independently of binary features" tags=[:qubo] default_imports=false begin
    using ConstraintDomains, ConstraintLearning, Test

    high = big(typemax(Int)) + 1
    domains = [domain(high:(high + 1))]
    rows = [[high], [high + 1]]
    for binarization in (:one_hot, :domain_wall)
        evaluated = BigInt[]
        function source_penalty(x)
            push!(evaluated, only(x))
            return x[1] == high ? 0.0 : 1.0
        end
        optimizer = QUBOGradientOptimizer(;
            binarization, η = 0.1, precision = 10, oversampling = true)
        matrix = qubo(
            [rows[1], rows...], source_penalty, domains; optimizer, penalty_space = :source)
        @test size(matrix) == (2, 2)
        @test Set(evaluated) == Set([high, high + 1])
        first_bits, last_bits = [ConstraintLearning.binarize(x, domains; binarization)
                                 for x in rows]
        @test first_bits' * matrix * first_bits < last_bits' * matrix * last_bits
    end
    @test size(qubo([[0], [1]], x -> Float64(sum(x)))) == (2, 2)
    @test size(qubo([[0]], [[1]])) == (2, 2)
    domains = [domain(1:2)]
    solutions, violations = [[1]], [[2]]
    _, labelled_penalty = ConstraintLearning.make_set_penalty(solutions, violations)
    @test labelled_penalty([1]) == 0.0
    @test labelled_penalty([2]) == 1.0
    @test labelled_penalty([3]) == 0.5
    for binarization in (:one_hot, :domain_wall)
        optimizer = QUBOGradientOptimizer(; binarization, η = 0.1, precision = 10)
        matrix = qubo(solutions, violations, domains; optimizer)
        feasible = ConstraintLearning.binarize([1], domains; binarization)
        infeasible = ConstraintLearning.binarize([2], domains; binarization)
        @test feasible' * matrix * feasible < infeasible' * matrix * infeasible
    end
    score_tie = ConstraintLearning.make_df(vcat(solutions, violations), zeros(1, 1),
        labelled_penalty, :none, domains; feasible_target = 0.0, threshold = 0.0)
    @test score_tie.accurate == [false, true]
    uncalibrated = ConstraintLearning.make_df(solutions, zeros(1, 1),
        labelled_penalty, :none, domains; feasible_target = 0.0, threshold = missing)
    @test all(ismissing, uncalibrated.accurate)
    sizes = Int[]
    check_size = (x; dom_size) -> (push!(sizes, dom_size); Float64(only(x) - high))
    qubo(rows, check_size, [domain(high:(high + 1))]; penalty_space = :source)
    @test !isempty(sizes) && all(==(2), sizes)

    import CompositionalNetworks as CN
    icn_conf = (; metric = :hamming,
        optimizer = CN.StructuralEnumerationOptimizer(; max_candidates = 512))
    passing, failing = [[1, 2], [2, 1]], [[1, 1], [2, 2]]
    domains = fill(domain(1:2), 2)
    @test size(qubo(vcat(passing, failing), allunique, domains; icn_conf)) == (4, 4)
    @test size(qubo(passing, failing, domains; icn_conf)) == (4, 4)
    rows = vcat(passing, failing)
    optimizer = QUBOOneHotLeastSquaresOptimizer()
    sized_concept(x; dom_size, param) = dom_size == param && allunique(x)
    sized_matrix = qubo(rows, sized_concept, domains; icn_conf, optimizer, param = 2)
    _, learned_penalty = ConstraintLearning.make_set_penalty(passing, failing, icn_conf)
    matrix = qubo(passing, failing, domains; icn_conf, optimizer)
    for row in rows
        bits = ConstraintLearning.binarize(row, domains)
        energy = ConstraintLearning.predict(bits, matrix)
        @test energy == Base.invokelatest(learned_penalty, row)
        @test iszero(energy) == allunique(row)
        @test ConstraintLearning.predict(bits, sized_matrix) == energy
    end
end

"""
    train(X, penalty[, d]; optimizer = QUBOGradientOptimizer(), X_test = X)

Learn a QUBO matrix on training set `X` for a constraint defined by `penalty` with optional domain information `d`. By default, it uses a `QUBOGradientOptimizer` and `X` as a testing set.
"""
function train(
        X,
        penalty,
        domains::Vector{D};
        optimizer = QUBOGradientOptimizer(),
        X_test = X,
        penalty_space = :encoded
) where {D <: DiscreteDomain}
    penalty_space in (:source, :encoded) ||
        throw(ArgumentError("Expected :source or :encoded penalty space"))
    return _train_qubo(optimizer, X, penalty, domains; X_test, penalty_space)
end

function _train_qubo(optimizer, X, penalty, domains; X_test, penalty_space)
    if penalty_space === :source && optimizer.binarization !== :none
        predict_penalty = penalty
        penalty = (x; parameters...) -> predict_penalty(
            debinarize(x, domains; binarization = optimizer.binarization); parameters...)
    end
    Y, Q = preliminaries(X, domains, optimizer.binarization)
    train!(
        Q, Y, penalty, optimizer.η, optimizer.precision, X_test,
        optimizer.oversampling, optimizer.binarization, domains,
        penalty_space === :source ? X : Y
    )
    return Q
end

function train(
        X,
        penalty,
        dom_stuff = nothing;
        optimizer = QUBOGradientOptimizer(),
        X_test = X,
        penalty_space = :encoded
)
    return train(X, penalty, to_domains(X, dom_stuff); optimizer, X_test, penalty_space)
end

## SECTION - Test Items
@testitem "QUBOConstraints" tags=[:qubo, :gradient] default_imports=false begin
    using ConstraintLearning
    using QUBOConstraints

    X₃₃ = [rand(0:2, 3) for _ in 1:10]
    X₃₃_test = [rand(0:2, 3) for _ in 1:100]

    B₉ = [rand(Bool, 9) for _ in 1:10]
    B₉_test = [rand(Bool, 9) for _ in 1:2000]

    training_configs = [
        Dict(
            :info => "No binarization on ⟦0,2⟧³",
            :train => X₃₃,
            :test => X₃₃_test,
            :encoding => :none,
            :binarization => :none
        ),
        Dict(
            :info => "Domain Wall binarization on ⟦0,2⟧³",
            :train => X₃₃,
            :test => X₃₃_test,
            :encoding => :none,
            :binarization => :domain_wall
        ),
        Dict(
            :info => "One-Hot pre-encoded on ⟦0,2⟧³",
            :train => B₉,
            :test => B₉_test,
            :encoding => :one_hot,
            :binarization => :none
        )
    ]

    function all_different(x, encoding)
        encoding == :none && (return allunique(x))
        isv = if encoding == :one_hot
            mapreduce(i -> is_valid(x[i:(i + 2)], Val(encoding)), *, 1:3:9)
        else
            mapreduce(i -> is_valid(x[i:(i + 1)], Val(encoding)), *, 1:2:6)
        end
        if isv
            b = all_different(debinarize(x; binarization = encoding), :none)
            return b ? -1.0 : 1.0
        else
            return length(x)
        end
    end

    function all_different(x, encoding, binarization)
        return all_different(x, encoding == :none ? binarization : encoding)
    end

    for config in training_configs
        println("\nTest for $(config[:info])")
        penalty = x -> all_different(x, config[:encoding], config[:binarization])
        optimizer = QUBOGradientOptimizer(; binarization = config[:binarization])
        qubo(config[:train], penalty; optimizer, X_test = config[:test])
        # qubo(config[:train], penalty; optimizer, X_test = config[:test], icn_conf = ICNConfig())
    end
end
