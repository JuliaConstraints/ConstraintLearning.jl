module GradientCases
import ConstraintLearning as CL

function prepare(n, stride)
    bits = [i % stride == 0 for i in 1:n]
    Q = zeros(n, n)
    scratch = Vector{Float64}(undef, n)
    return (; Q, bits, scratch, active = count(bits))
end

function operation(ctx)
    # Include the reset so every invocation starts with the same residual.
    fill!(ctx.Q, 0)
    return CL._gradient_step!(ctx.Q, ctx.bits, 1.0, 0.125, ctx.scratch)
end

function verify(ctx, result)
    result === ctx.Q && ctx.scratch == ctx.bits && sum(result) == ctx.active^2 / 4 &&
        all(result[i, j] == (ctx.bits[i] && ctx.bits[j] ? 0.25 : 0.0)
        for i in axes(result, 1), j in axes(result, 2))
end

function make_case(params)
    n, stride = params["size"], params["stride"]
    return (; prepare = () -> prepare(n, stride), operation, verify)
end
end
