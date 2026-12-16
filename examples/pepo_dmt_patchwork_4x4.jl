# Export Pauli moments from the authors' implementation for the match to Pepsy's OBC quench.
using PauliPropagation

upstream, output = ARGS
include(joinpath(abspath(upstream), "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation

const N = 16
const DT = 0.25
const FIELD = 0.7
const AXES = (:I, :X, :Y, :Z)
const PROBE_STEPS = (1, 4, 10, 20)

site(x, y) = 4 * (x - 1) + y
edges = Tuple{Int,Int}[]
for x in 1:4, y in 1:4
    y < 4 && push!(edges, (site(x,y), site(x,y+1)))
    x < 4 && push!(edges, (site(x,y), site(x+1,y)))
end
triples = sort!(filter(p -> length(p) == 3, connectedpatches(edges, 3; nqubits=N)))
@assert length(triples) == 52
preparation = [PauliRotation(:Y, i, pi/2) for i in 1:N]
field = [PauliRotation(:X, i, -FIELD * DT) for i in 1:N]
coupling = [PauliRotation([:Z, :Z], collect(edge), -2DT) for edge in edges]
schedule = [field; coupling; field]
probe = [PauliRotation([:Z, :Z], [site(2,2), site(2,3)], -2DT)]

function write_panels(io, cover, depth, step, probe, state, triples)
    for patch in triples
        values = Float64[]
        for a in AXES, b in AXES, c in AXES
            letters = (a, b, c)
            active = findall(!=(:I), letters)
            value = isempty(active) ? 1.0 :
                getcoeff(state, [letters[i] for i in active], patch[active])
            push!(values, value)
        end
        println(io, join((cover, depth, step, Int(probe), patch..., values...), ','))
    end
end

open(output, "w") do io
    println(io, join(("cover", "depth", "step", "probe", "i", "j", "k",
                      ("p$i" for i in 0:63)...), ','))
    for (cover, depth) in ((3, -1), (3, 2), (4, -1), (4, 3), (5, -1), (5, 3), (6, -1), (6, 3))
        state = zerostate!(PatchworkPauliSum(N, edges, cover))
        closure = depth < 0 ? nothing : ConditionalClosure(edges; depth)
        cache = PropagationCache(state)
        propagate!(preparation, cache; heisenberg=false, thread=false, closure=nothing)
        @assert all(i -> isapprox(getcoeff(state, :X, i), 1.; atol=1e-12), 1:N)
        write_panels(io, cover, depth, 0, false, state, triples)
        seconds = @elapsed for step in 1:20
            propagate!(schedule, cache; heisenberg=false, thread=false, closure)
            write_panels(io, cover, depth, step, false, state, triples)
            if step in PROBE_STEPS
                next_state = deepcopy(state)
                propagate!(probe, PropagationCache(next_state); heisenberg=false, thread=false, closure)
                write_panels(io, cover, depth, step, true, next_state, triples)
            end
        end
        flush(io)
        println(stderr, "cover=$cover depth=$depth strings=$(length(state)) seconds=$seconds")
    end
end
