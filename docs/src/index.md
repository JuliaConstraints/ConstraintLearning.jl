# Learning a penalty

ConstraintLearning learns penalty functions from examples. Use `icn` to fit
a compositional network or `qubo` to fit a quadratic penalty matrix.

## Learn a quadratic penalty

For two binary variables, assign a penalty of one when both are set and
zero otherwise. Each row is one training example.

```@example quadratic
using ConstraintLearning

rows = [[0, 0], [0, 1], [1, 0], [1, 1]]
penalty(x) = Float64(x[1] * x[2])
optimizer = QUBOGradientOptimizer(binarization = :none, η = 0.1, precision = 10)
Q = qubo(rows, penalty; optimizer, penalty_space = :source)
@assert size(Q) == (2, 2)
scores = [x' * Q * x for x in rows]
```

The scores are fitted values. Compare them with the target penalties before
using the matrix. For nonbinary variables, choose `:one_hot` or `:domain_wall`
and keep `penalty_space = :source` if the callback expects original values.
The default `:encoded` passes binary features to the callback instead.

For a feature vector `x` and target `y`, the gradient of the squared error
with respect to `Q` is `2 * (x' * Q * x - y) * x * x'`. Only the quadratic
model is differentiated, so the penalty callback can use discrete logic.

## One-hot least squares

For two-valued domains, one-hot encoding assigns two bits to each variable.
Use exact least squares for a small table where exact rational energies are
useful. An unobserved assignment can have zero energy, so include all inputs
that you intend to classify.

```@example exact
using ConstraintDomains, ConstraintLearning
domains = [domain(1:2)]
Q = qubo([[1], [2]], last, domains;
    optimizer = QUBOOneHotLeastSquaresOptimizer(), penalty_space = :source)
@assert Q == [1 0; 0 2]
Q
```

## Learn a compositional network

For a pair of integers, use distinctness as the target concept. This example
bounds the number of structures considered. The resulting scores should be
checked against the concept before deploying the learned function.

```@example network
using ConstraintLearning
import CompositionalNetworks as CN
examples = [[1, 2], [2, 1], [1, 1], [2, 2]]
network = CN.ICN(; parameters = [:dom_size, :numvars])
optimizer = CN.StructuralEnumerationOptimizer(; max_candidates = 512)
learned = icn(examples, allunique; optimizer, icn = network)
scores = [Base.invokelatest(learned, x; dom_size = 2, numvars = 2) for x in examples]
@assert all(isfinite, scores)
collect(zip(examples, allunique.(examples), scores))
```

Supply a network with either `network` or `icn`. The optimizer trains a copy,
so the caller can reuse the original weights and constants. Without a supplied
network, structured parameters such as `vals` can select a composed search space.

### Optional Metaheuristics backend

Load Metaheuristics in the same project as ConstraintLearning. The following
example uses a small genetic search budget. Inspect the evaluation count and
check predictions independently before using the fitted penalty.

```julia
using ConstraintLearning, Metaheuristics
optimizer = ICNMetaheuristicsOptimizer(:ga; evaluations=128, seed=1,
    parameters=(N=16, p_mutation=0.1, p_crossover=0.5))
fit = icn([[1, 1], [2, 2]], [[1, 2], [2, 1]]; optimizer, metric=:zero_set_loss)
@assert 0 < optimizer.telemetry[:icn_evaluations] <= 128
scores = [Base.invokelatest(fit, x; dom_size=2, numvars=2) for x in ([1, 1], [2, 2], [1, 2], [2, 1])]
iszero.(scores) == [true, true, false, false]
```

Each evaluation thread gets a separate network and weight buffer. An optional
`candidate_observer` receives an independent weight snapshot per evaluation.
Use a separate optimizer instance per concurrent fit because telemetry belongs
to the optimizer.

## Validate and reuse a learned penalty

`learn_icn_composition` returns a search result. Pass that result and
independent held-out vectors to `register_learned_penalty!`; validation
requires feasible and infeasible witnesses of one arity and rejects any
counterexample before changing the library. A finite sample does not establish
exactness, so the original predicate remains the satisfaction certificate.

```@example learned_penalty_library
using ConstraintLearning

import Constraints as C
slots = ((:all_index_pairs,), (:first_indices,), (:second_indices,),
    (:gather,), (:gather,), (:compare,), (:reduce_boolean_score,))
training = vec([collect(row) for row in Iterators.product(fill(1:3, 3)...)])
heldout = vec([collect(row) for row in Iterators.product(fill(4:6, 3)...)])

learned = learn_icn_composition((;), training, allunique;
    operation_slots=slots, max_structural_candidates=5000, stop_at_first=true)
library = C.PenaltyLibrary()
register_learned_penalty!(library, :all_different, :pairs, learned, heldout;
    preferred=true)

entry = C.select_penalty(library, :all_different; arity=3)
@assert entry.candidate.exactness === :surrogate
@assert all(x -> iszero(entry.evaluator(x)) == allunique(x), heldout)
@assert C.select_penalty(library, :all_different; arity=2) === nothing
@assert C.select_penalty(library, :all_different; arity=3,
    require_exact=true) === nothing

mktempdir() do directory
    path = joinpath(directory, "learned.toml")
    C.save_penalties(path, library)
    restored = C.load_penalties(path)
    saved = C.select_penalty(restored, :all_different; arity=3)
    @assert all(x -> iszero(saved.evaluator(x)) == allunique(x), heldout)

    child = raw"""
    using Constraints
    heldout = vec([collect(row) for row in Iterators.product(fill(4:6, 3)...)])
    library = load_penalties(ARGS[1])
    entry = select_penalty(library, :all_different; arity=3)
    @assert entry.candidate.exactness === :surrogate
    @assert all(x -> iszero(entry.evaluator(x)) == allunique(x), heldout)
    @assert !any(m -> nameof(m) === :ConstraintLearning,
        values(Base.loaded_modules))
    """
    run(`$(Base.julia_cmd()) --startup-file=no --threads=$(Threads.nthreads()) --project=$(Base.active_project()) -e $child $path`)
end
```

Training uses values `1:3`. Validation uses
disjoint values `4:6`. Selection checks arity and exactness, and saving stores
the portable composition. Training state and workspaces stay in memory. The
same file is reloaded in a fresh Julia process without loading the trainer;
its path is passed as an argument and the temporary directory is removed
afterward.

See [API](@ref) for `register_learned_penalty!`.

## Memory and performance

Training a dense quadratic matrix takes storage proportional to the square
of the encoded width. For homogeneous binary feature rows, the gradient loop
reuses one floating-point conversion vector across examples. A call to
`qubo` also constructs the output and training diagnostics. Time the entire
call separately from the numerical update. Exact rational fitting has
different memory costs, especially above two variables.

## Extensions

Loading ConstraintProgrammingExtensions enables its bridge grammar. Load
XCSP3 for the optional XCSP3 integration. Neither is required to fit the
quadratic model above.
