"""
    QUBOOneHotLeastSquaresOptimizer()

Fit a symmetric QUBO by least squares on valid one-hot assignments. For one or
two variables each assignment has an independent coefficient, so its optimal
prediction is the exact mean of its observed targets. Unobserved assignments
receive zero energy in this case.

For three or more variables, solve the normal equations exactly. The result is a
`Rational{BigInt}` matrix for all arities. Targets must be finite integers, rationals, or
floating-point numbers. The dense normal equations use quadratic space and
up to cubic arithmetic operations in the number of observed monomials.

Use an exhaustive training table when all valid assignments must be scored.
Energies on invalid one-hot bit patterns are unspecified.
"""
struct QUBOOneHotLeastSquaresOptimizer <: QUBOOptimizer end

function _train_qubo(
        ::QUBOOneHotLeastSquaresOptimizer, X, penalty, domains; X_test, penalty_space)
    arity = length(domains)
    arity > 0 ||
        throw(ArgumentError("one-hot least squares requires at least one variable"))
    isempty(X) && throw(ArgumentError("one-hot least squares requires training rows"))
    widths = length.(domains)
    width = sum(widths)
    encoded = [_binary_features(row, domains, :one_hot) for row in X]
    inputs = penalty_space === :source ? X : encoded
    targets, _ = _qubo_targets(penalty, inputs, inputs)
    if arity >= 3
        return _one_hot_exact_fit(encoded, targets, width, arity)
    end
    matrix = zeros(Rational{BigInt}, width, width)
    counts = Dict{Tuple{Int, Int}, Int}()
    for (bits, value) in zip(encoded, targets)
        active = findall(bits)
        length(active) == arity ||
            throw(ArgumentError("training row is outside the one-hot domains"))
        i, j = first(active), last(active)
        matrix[i, j] += _exact_qubo_target(value)
        counts[(i, j)] = get(counts, (i, j), 0) + 1
    end
    for ((i, j), count) in counts
        mean_target = matrix[i, j] / count
        if i == j
            matrix[i, i] = mean_target
        else
            matrix[i, j] = matrix[j, i] = mean_target / 2
        end
    end
    return matrix
end

function _exact_qubo_target(value)
    value isa Union{Integer, Rational, AbstractFloat} && isfinite(value) ||
        throw(ArgumentError("exact least-squares targets must be finite integers, rationals, or floats"))
    return Rational{BigInt}(value)
end

function _one_hot_exact_fit(encoded, targets, width, arity)
    monomials = Dict{Tuple{Int, Int}, Int}()
    features = map(encoded) do bits
        active = findall(bits)
        length(active) == arity ||
            throw(ArgumentError("training row is outside the one-hot domains"))
        return [get!(monomials, (active[i], active[j]), length(monomials) + 1)
                for j in eachindex(active) for i in 1:j]
    end

    coefficient_count = length(monomials)
    gram = zeros(Rational{BigInt}, coefficient_count, coefficient_count)
    rhs = zeros(Rational{BigInt}, coefficient_count)
    for (indices, value) in zip(features, targets)
        target = _exact_qubo_target(value)
        for i in indices
            rhs[i] += target
            for j in indices
                gram[j, i] += 1
            end
        end
    end

    coefficients = _solve_one_hot_normal_equations!(gram, rhs)
    matrix = zeros(Rational{BigInt}, width, width)
    for ((i, j), index) in monomials
        coefficient = coefficients[index]
        if i == j
            matrix[i, i] = coefficient
        else
            matrix[i, j] = matrix[j, i] = coefficient / 2
        end
    end
    return matrix
end

function _solve_one_hot_normal_equations!(gram, rhs)
    n = length(rhs)
    for column in 1:n
        pivot = gram[column, column]
        # A zero diagonal in the remaining positive semidefinite block
        # implies a zero row and column. The normal equations are consistent.
        iszero(pivot) && continue
        for row in (column + 1):n
            iszero(gram[row, column]) && continue
            scale = gram[row, column] / pivot
            for j in (column + 1):n
                gram[row, j] -= scale * gram[column, j]
            end
            rhs[row] -= scale * rhs[column]
        end
    end

    # Set free coefficients to zero and solve for the pivot coefficients.
    coefficients = zeros(eltype(rhs), n)
    for row in n:-1:1
        pivot = gram[row, row]
        iszero(pivot) && continue
        residual = rhs[row]
        for j in (row + 1):n
            residual -= gram[row, j] * coefficients[j]
        end
        coefficients[row] = residual / pivot
    end
    return coefficients
end
