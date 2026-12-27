"""
    qubo(X, penalty[, domains]; penalty_space=:encoded, ...)

Fit a quadratic penalty. With binary encoding, `:source` evaluates the
callback on the decoded domain values. `:encoded` uses the binary features
directly. The quadratic gradient is computed separately from the callback.
"""
function qubo(
        X,
        penalty::Function,
        dom_stuff = nothing;
        param = nothing,
        icn_conf = nothing,
        optimizer = QUBOGradientOptimizer(),
        X_test = X,
        penalty_space = :encoded
)
    objective = isnothing(param) ? penalty :
                (x; parameters...) -> penalty(x; param, parameters...)
    if icn_conf !== nothing
        dom_size = δ(Iterators.flatten(X))
        learned = icn(X, objective; dom_size, metric = icn_conf.metric,
            optimizer = icn_conf.optimizer)
        objective = _learned_penalty(learned, dom_size, length(first(X)))
        penalty_space = :source
    end
    return train(X, objective, dom_stuff; optimizer, X_test, penalty_space)
end

function _learned_penalty(learned, dom_size, numvars)
    x -> Base.invokelatest(learned, x; dom_size, numvars)
end

function qubo(
        X,
        X̅,
        dom_stuff = nothing;
        icn_conf = nothing,
        optimizer = QUBOGradientOptimizer(),
        param = nothing,
        X_test = union(X, X̅)
)
    X_train, penalty = isnothing(icn_conf) ? make_set_penalty(X, X̅) :
                       make_set_penalty(
        X, X̅, icn_conf; (isnothing(param) ? (;) : (; param))...)
    return train(X_train, penalty, dom_stuff; optimizer, X_test, penalty_space = :source)
end
