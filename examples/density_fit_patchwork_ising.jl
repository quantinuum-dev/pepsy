# Readouts from the authors' PatchworkPropagation implementation.
using PauliPropagation

root, n_arg, steps_arg, dt_arg, h_arg, order_arg = ARGS
include(joinpath(abspath(root), "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation

n, steps, order = parse.(Int, (n_arg, steps_arg, order_arg))
dt, h = parse.(Float64, (dt_arg, h_arg))
topology = [(i, i + 1) for i in 1:(n - 1)]
sites = collect((n - 4) ÷ 2 + 1:(n - 4) ÷ 2 + 4)
patches = [connectedpatches(topology, order); [sites]]
state = zerostate!(PatchworkPauliSum(n, patches; topology=topology))
cache = PropagationCache(state)
field = [PauliRotation(:X, q, -h * dt) for q in 1:n]
coupling = [PauliRotation([:Z, :Z], [q, q + 1], -2dt) for q in 1:(n - 1)]
gates = [field; coupling; field]
axes = (:I, :X, :Y, :Z)

function read_moment(state, first, letters)
    positions = findall(!=(:I), collect(letters))
    isempty(positions) && return 1.0
    return getcoeff(state, [letters[i] for i in positions], first .+ positions .- 1)
end

for step in 1:steps
    propagate!(gates, cache; heisenberg=false)
    energy = -(sum(getcoeff(state, [:Z, :Z], [i, i + 1]) for i in 1:(n - 1)) +
               h * sum(getcoeff(state, :X, i) for i in 1:n)) / n
    observable = getcoeff(state, fill(:Z, 4), sites)
    moments = Float64[]
    for first in 1:(n - 2), a in axes, b in axes, c in axes
        push!(moments, read_moment(state, first, (a, b, c)))
    end
    println(join([step; energy; observable; moments], ','))
end
