module ConstraintLearning

# SECTION - imports
using ConstraintDomains
using LinearAlgebra: dot
import LocalSearchSolvers
import Constraints
import MetaStrategist

using CompositionalNetworks
import Evolutionary
using TestItems

import QUBOConstraints
import QUBOConstraints: binarize, debinarize
using DataFrames
using PrettyTables: pretty_table

# SECTION - exports
export icn
export qubo
export learn_composition, learn_icn_composition, learn_qubo_composition
export learn_bridge_composition
export register_learned_penalty!

"""
    learn_bridge_composition(signature, witnesses, concept; kwargs...)
    learn_bridge_composition(signature, dimension, witnesses, concept; kwargs...)

Search a typed bridge grammar and verify each proposed composition against an
independent Boolean oracle. Load MathOptInterface to use the
affine grammar carried by ConstraintLearningMOIExt. With no dimension, the result can be applied at other arities.
The optional `layout = :aligned_blocks_and_scalar` selects the source shape of
two equally sized vector blocks and a scalar at one end. The grammar chooses
which end holds the scalar and which block it modifies.
"""
function learn_bridge_composition end

export ICNConfig
export ICNGeneticOptimizer
export ICNLocalSearchOptimizer
export ICNOptimizer
export ICNMetaheuristicsOptimizer

export QUBOGradientOptimizer
export QUBOOneHotLeastSquaresOptimizer
export QUBOOptimizer

# SECTION - includes common
include("common.jl")

# SECTION - ICN
include("icn/base.jl")
include("icn/genetic.jl")
include("icn/cbls.jl")
include("icn/metaheuristics.jl")
include("icn.jl")

# SECTION - QUBO
include("qubo/base.jl")
include("qubo/gradient.jl")
include("qubo/one_hot_least_squares.jl")
include("qubo.jl")
include("composition_search.jl")
include("penalty_library.jl")

end
