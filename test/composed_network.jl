@testitem "Public ICN learning preserves a supplied composed search space" default_imports=false begin
    using Test
    import ConstraintLearning as CL
    import CompositionalNetworks as CN
    import ConstraintDomains as CD

    # A replay optimizer deliberately selects an existing witness. This checks
    # public plumbing, not discovery speed or optimizer quality.
    struct ReplayWitness <: CN.AbstractOptimizer
        weights::BitVector
    end
    function CN.optimize!(network::CN.AbstractICN, configurations::CN.Configurations,
            metric::Function, optimizer::ReplayWitness; candidate_observer = nothing, parameters...)
        @test network isa CN.ComposedICN
        @test CN.apply!(network, optimizer.weights)
        return network => iszero(metric(network, configurations; parameters...))
    end
    params = (; vals = [1, 2], op = (==))
    network = CN.learnable_composition(params; include_direct = false, max_depth = 1)
    for b in CN.composition_weight_blocks(network)
        network.weights[b.range] .= false
        network.weights[first(b.range)] = true
    end
    child = network.components[1].network
    fill!(parent(child.weights), false)
    offset = Ref(0)
    for (layer, op) in zip(child.layers, (:id, :sum, :sum, :condition_residual))
        parent(child.weights)[offset[] + only(findall(==(op), collect(keys(layer.fn))))] = true
        offset[] += length(layer.fn)
    end
    blocks = filter(b -> b.component == 1 && b.role == :operation,
        CN.composition_weight_blocks(network))
    network.weights[first(first(blocks).range):last(last(blocks).range)] .= child.weights
    reduction = only(b
    for b in CN.composition_weight_blocks(network)
    if b.component == 1 && b.role == :reduction)
    network.weights[reduction.range] .= [false, false, true, false]
    @test CN.check_weights_validity(network, network.weights)
    saved = copy(network.weights)
    solutions = [[1, 0, 0], [1, 1, 0]]
    non_solutions = [[0, 0, 0], [1, 1, 1]]
    f = CL.icn(solutions, non_solutions; network, metric = :zero_set_loss,
        optimizer = ReplayWitness(saved), params...)
    @test f([0, 1, 0]; params...) == 0
    @test f([0, 0, 0]; params...) > 0
    @test network.weights == saved
    @test_throws ArgumentError CL.icn(solutions, non_solutions; network, icn = network)
    @test isempty(network.constants) # only the copy is trained
    @test_throws ArgumentError CL.icn(solutions, non_solutions;
        network = :invalid, optimizer = ReplayWitness(saved), params...)

    domains = [CD.domain(0:1) for _ in 1:3]
    concept = (x; vals, op) -> sum(x) in vals
    f2 = CL.icn(domains, concept; network, metric = :zero_set_loss,
        configurations = (solutions, non_solutions),
        optimizer = ReplayWitness(saved), params...)
    @test f2([1, 1, 1]; params...) > 0

    # Public default now reaches collection branches too, without network=.
    automatic = CN.learnable_composition((; dom_size = 1, params...))
    for b in CN.composition_weight_blocks(automatic)
        automatic.weights[b.range] .= false
        automatic.weights[first(b.range)] = true
    end
    automatic_child = automatic.components[2].network
    fill!(parent(automatic_child.weights), false)
    offset[] = 0
    for (layer, op) in zip(automatic_child.layers, (:id, :sum, :sum, :condition_residual))
        parent(automatic_child.weights)[offset[] + only(findall(==(op), collect(keys(layer.fn))))] = true
        offset[] += length(layer.fn)
    end
    blocks = filter(b -> b.component == 2 && b.role == :operation,
        CN.composition_weight_blocks(automatic))
    automatic.weights[first(first(blocks).range):last(last(blocks).range)] .= automatic_child.weights
    reduction = only(b
    for b in CN.composition_weight_blocks(automatic)
    if b.component == 2 && b.role == :reduction)
    automatic.weights[reduction.range] .= [false, false, true, false]
    output = only(b
    for b in CN.composition_weight_blocks(automatic)
    if b.component == 0 && b.role == :outputs)
    automatic.weights[output.range] .= false
    automatic.weights[first(output.range) + 1] = true
    f3 = CL.icn(solutions, non_solutions; metric = :zero_set_loss,
        optimizer = ReplayWitness(copy(automatic.weights)), params...)
    @test f3([1, 0, 0]; params...) == 0
    @test f3([1, 1, 1]; params...) > 0
end
