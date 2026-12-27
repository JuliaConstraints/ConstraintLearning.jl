@testitem "Public learning preserves a weighted integer-view network" default_imports=false begin
    using Test
    import ConstraintLearning as CL
    import CompositionalNetworks as CN
    struct ViewReplay <: CN.AbstractOptimizer
        weights::BitVector
    end
    function CN.optimize!(network::CN.AbstractICN, configs::CN.Configurations,
            metric::Function, optimizer::ViewReplay; parameters...)
        @test network isa CN.ViewICN
        @test CN.apply!(network, optimizer.weights)
        network => iszero(metric(network, configs; parameters...))
    end
    n = CN.learnable_views((; op = (==), val = 1), [1];
        input = CN.ReshapedReference((CN.ViewReference(1),), (1,)),
        views = (CN.ViewNode(1, (CN.InputReference(1),)),))
    operation = only(b
    for b in CN.view_weight_blocks(n) if b.node == 1 && b.role == :operation)
    n.weights[operation.range] .= [false, false, true, false] # abs, genuinely selectable
    fill!(parent(n.child.weights), false)
    offset = Ref(0)
    for (layer, op) in zip(n.child.layers, (:id, :sum, :sum, :condition_residual))
        parent(n.child.weights)[offset[] + only(findall(==(op), collect(keys(layer.fn))))] = true
        offset[] += length(layer.fn)
    end
    n.weights[n.child_range] .= n.child.weights
    saved = copy(n.weights)
    f = CL.icn([[1], [-1]], [[0], [-2], [2]]; network = n,
        metric = :zero_set_loss, optimizer = ViewReplay(saved))
    @test f([-1]) == 0 && f([1]) == 0
    @test f([0]) > 0 && f([3]) > 0
    @test n.weights == saved && isempty(n.constants)
end
