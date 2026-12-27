module ConstraintLearningMOIExt

import ConstraintLearning as CL
import MathOptInterface as MOI

const MOIU = MOI.Utilities

# Affine bridge grammar: three generators, witness evaluation and conversion
# to scalar affine constraints. The grammar depends only on MathOptInterface.
include("moi/affine_composition.jl")

function CL.learn_bridge_composition(signature::Type, dimension::Integer,
        witnesses::AbstractVector, concept; max_atoms::Integer = 2,
        max_candidates::Integer = 100_000, time_limit::Real = Inf, cancelled = nothing,
        objective = candidate -> length(candidate.atoms), kwargs...)
    check_stop = CL._composition_stop_check(time_limit, cancelled)
    candidates = affine_compositions(signature, Int(dimension);
        max_atoms = Int(max_atoms), max_candidates = Int(max_candidates))
    return CL._learn_ranked_composition(accepts_composition, objective,
        concept, candidates, witnesses, check_stop, Returns(0); kwargs...)
end

function CL.learn_bridge_composition(signature::Type, witnesses::AbstractVector, concept;
        max_clauses::Integer = 2, max_candidates::Integer = 100_000,
        layout::Symbol = :vector,
        time_limit::Real = Inf, cancelled = nothing,
        objective = candidate -> length(candidate.clauses), kwargs...)
    generate = if layout === :vector
        affine_pattern_compositions
    elseif layout === :aligned_blocks_and_scalar
        affine_aligned_compositions
    else
        throw(ArgumentError("unknown affine source layout: $layout"))
    end
    check_stop = CL._composition_stop_check(time_limit, cancelled)
    candidates = generate(signature;
        max_clauses = Int(max_clauses), max_candidates = Int(max_candidates))
    return CL._learn_ranked_composition(accepts_composition, objective,
        concept, candidates, witnesses, check_stop, Returns(0); kwargs...)
end

end
