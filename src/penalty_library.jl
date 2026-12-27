"""
    register_learned_penalty!(library, id, name, result, heldout; parameters=(;), ...)

Check a fitted composition on independent inputs before adding it to a library.
The caller supplies held-out vectors of one arity containing both feasible and
infeasible examples. A finite sample does not establish exactness, so search
continues to use the original predicate to certify satisfaction.
"""
function register_learned_penalty!(library::Constraints.PenaltyLibrary,
        id::Symbol, name::Symbol, result, heldout;
        version::VersionNumber = Constraints.constraint_spec(id).version,
        parameters::NamedTuple = (;), variant::Symbol = id, domain::Symbol = :any,
        preferred::Bool = false, provenance::AbstractString = "ICN")
    result.status in (:feasible, :optimal) || throw(ArgumentError("no feasible candidate"))
    candidate = result.candidate
    candidate isa Constraints.PortablePenalty ||
        throw(ArgumentError("expected a compiled composition"))
    predicate = Constraints.concept(Constraints.constraint_spec(id; version).implementation)
    arity = nothing
    feasible = infeasible = 0
    for x in heldout
        x isa AbstractVector || throw(ArgumentError("expected a vector witness"))
        isnothing(arity) && (arity = length(x))
        length(x) == arity || throw(DimensionMismatch("mixed validation arities"))
        expected = predicate(x; parameters...)
        value = candidate(x; parameters...)
        value isa Real && isfinite(value) && value >= 0 ||
            throw(ArgumentError("invalid candidate penalty"))
        iszero(value) == expected || throw(ArgumentError("held-out counterexample"))
        if expected
            feasible += 1
        else
            infeasible += 1
        end
    end
    min(feasible, infeasible) > 0 ||
        throw(ArgumentError("validation requires both feasible and infeasible witnesses"))
    origin = "$provenance (held out: $feasible feasible, $infeasible infeasible)"
    return Constraints.register_penalty!(
        library, id, name, candidate; version, arity, preferred,
        variant, domain, signature = keys(parameters), provenance = origin, exactness = :surrogate)
end
