using Test, Constraints, ConstraintLearning
@testset "Validate a learned penalty before reuse" begin
    slots = ((:all_index_pairs,), (:first_indices,), (:second_indices,),
        (:gather,), (:gather,), (:compare,), (:reduce_boolean_score,))
    training = vec([collect(row) for row in Iterators.product(fill(1:3, 3)...)])
    heldout = vec([collect(row) for row in Iterators.product(fill(4:6, 3)...)])
    learned = learn_icn_composition((;), training, allunique;
        operation_slots = slots, max_structural_candidates = 5000, stop_at_first = true)
    library = PenaltyLibrary()
    @test_throws ArgumentError register_learned_penalty!(library, :all_different,
        :empty, learned, Vector{Int}[])
    @test_throws ArgumentError register_learned_penalty!(library, :all_equal,
        :wrong, learned, heldout)
    @test isempty(library.entries)
    register_learned_penalty!(
        library, :all_different, :pairs, learned, heldout; preferred = true)
    entry = select_penalty(library, :all_different; arity = 3)
    @test entry.candidate.exactness === :surrogate
    @test select_penalty(library, :all_different; arity = 2) === nothing
    @test select_penalty(library, :all_different; arity = 3, require_exact = true) ===
          nothing
    @test all(x -> iszero(entry.evaluator(x)) == allunique(x), heldout)
    mktempdir() do directory
        file = joinpath(directory, "learned.toml")
        save_penalties(file, library)
        @test all(
            x -> iszero(select_penalty(load_penalties(file), :all_different;
                arity = 3).evaluator(x)) == allunique(x),
            heldout[1:2])
        witnesses = vec([collect(row) for row in Iterators.product(fill(1:6, 3)...)])
        scores = [string(Float64(learned.candidate(x))) for x in witnesses]
        tampered = joinpath(directory, "tampered.toml")
        write(tampered,
            replace(
                read(file, String), "exactness = \"surrogate\"" => "exactness = \"exact\""))
        @test_throws ArgumentError load_penalties(tampered)
        # Start a new Julia session with no loaded trainer or solver.
        script = raw"""
        using Constraints, Test
        @test !any(m -> nameof(m) === :ConstraintLearning, values(Base.loaded_modules))
        library = load_penalties(ARGS[1])
        entry = select_penalty(library, :all_different; arity=3)
        @test entry.candidate.exactness === :surrogate
        rows = Iterators.product(fill(1:6, 3)...)
        @test length(ARGS) == length(rows) + 1
        for (i, row) in enumerate(rows)
            score = entry.evaluator(collect(row))
            @test score == parse(Float64, ARGS[i+1])
            @test iszero(score) == allunique(row)
        end
        """
        project = dirname(Base.active_project())
        @test success(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $script $file $scores`)
    end
end
