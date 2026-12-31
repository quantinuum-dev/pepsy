# Companion to ccs_ladder.py. One process per method for peak RSS.
using PauliPropagation, MajoranaPropagation
using Statistics: median

length(ARGS) == 3 || error("usage: ccs_ladder.jl UPSTREAM METHOD STEPS")
upstream, method, steps = ARGS[1], ARGS[2], parse(Int, ARGS[3])
include(joinpath(abspath(upstream), "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation

const N = 6
const edges = [(1, 2), (3, 4), (5, 6), (1, 3), (2, 4), (3, 5), (4, 6)]
const field = 0.37
const coupling = -0.43

function patchwork(steps, width)
    cycle = [PauliRotation(:Z, i, field) for i in 1:N]
    append!(cycle, [PauliRotation([:X, :X], collect(edge), coupling) for edge in edges])
    moments = zerostate!(PatchworkPauliSum(N, edges, width))
    cache = PropagationCache(moments)
    closure = ConditionalClosure(edges; depth=3)
    for _ in 1:steps
        propagate!(cycle, cache; heisenberg=false, closure, thread=false)
    end
    return [getcoeff(moments, :Z, i) for i in 1:N]
end

function majorana(steps, threshold)
    # Hermitian Majorana strings use i^(weight/2 mod 2). In this site
    # order both nearest and next-nearest XX have sign -1, as does Z.
    cycle = [MajoranaRotation(MajoranaString(N, [2i-1, 2i])) for i in 1:N]
    append!(cycle, [MajoranaRotation(MajoranaString(N, collect(2i:2j-1))) for (i,j) in edges])
    angles = [fill(-field, N); fill(-coupling, length(edges))]
    vacuum = FockState(N, Int[])
    return map(1:N) do i
        obs = MajoranaSum(N, [2i-1, 2i], false; coeff=-1.0)
        for _ in 1:steps
            propagate!(cycle, obs, angles; min_abs_coeff=threshold)
        end
        real(overlapwithfock(obs, vacuum))
    end
end

function simulate(name, steps)
    name == "patch4" && return patchwork(steps, 4)
    name == "patch6" && return patchwork(steps, 6)
    name == "majorana" && return majorana(steps, 0.0)
    name == "majorana-cut" && return majorana(steps, 1.e-3)
    error("unknown method")
end

z = simulate(method, steps)
elapsed = median([@elapsed simulate(method, steps) for _ in 1:3])
println(join((method, steps, elapsed, Sys.maxrss(), z...), ','))
