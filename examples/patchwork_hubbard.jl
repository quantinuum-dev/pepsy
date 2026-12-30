# Run from the Pepsy root. See docs/api/optimizers/patchwork_hubbard.md.
using PauliPropagation, MajoranaPropagation

length(ARGS) == 2 || error("usage: patchwork_hubbard.jl UPSTREAM OUTPUT.csv")
upstream, output = ARGS
include(joinpath(abspath(upstream), "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation

# Row-major square with one negative hopping amplitude (π flux).
const BONDS = [(1, 2), (3, 4), (1, 3), (2, 4)]
const HOPS = [1.0, 1.0, 1.0, -1.0]
const DT = 0.15
const U = 8.0
const STEPS = 4
const INITIAL = (1, 2, 0, 1)  # up, down, hole, up

function dirac_state(ell)
    state = PatchworkDiracSum(4, BONDS, ell; spinful=true)
    blocks = [(fermions=[2s - 1, 2s], terms=[(INITIAL[s] << (2s - 2)) => 1.0])
              for s in 1:4]
    productstate!(state, blocks)
    return state
end

function dirac_readout(state, site)
    zu = zexpectation(state, [site])
    zd = zexpectation(state, (), [site])
    zz = zexpectation(state, [site], [site])
    return ((1 - zu) / 2, (1 - zd) / 2, (1 - zu - zd + zz) / 4)
end

# Independent occupation-basis reference. Rotate each 10/01 pair once,
# including the fermion parity of the modes strictly between the endpoints.
function exact_step!(psi)
    for ((a, b), t) in zip(BONDS, HOPS), spin in 0:1
        left, right = 1 << (2a - 2 + spin), 1 << (2b - 2 + spin)
        between = (right - 1) ⊻ (2left - 1)  # All BONDS have a < b.
        for x in 0:255
            x & (left | right) == left || continue
            y = x ⊻ (left | right)
            sign = isodd(count_ones(x & between)) ? -1 : 1
            c, s = cos(t * DT), im * sign * sin(t * DT)
            u, v = psi[x + 1], psi[y + 1]
            psi[x + 1], psi[y + 1] = c * u + s * v, s * u + c * v
        end
    end
    for x in 0:255
        doubles = count(s -> (x >> (2s - 2)) & 3 == 3, 1:4)
        psi[x + 1] *= cis(-U * DT * doubles)
    end
    return psi
end

function exact_readout(psi, site)
    up = 1 << (2site - 2)
    return Tuple(sum(abs2(psi[x + 1]) for x in 0:255 if x & mask == mask)
                 for mask in (up, 2up, 3up))
end

function compare_hubbard(io)
    gates = [[FermionicRotation(hop, [a, b]) for (a, b) in BONDS for hop in (:hopup, :hopdn)];
             [FermionicRotation(:nupndn, [s]) for s in 1:4]]
    angles = [repeat(-DT .* HOPS; inner=2); fill(U * DT, 4)]
    println(io, "ell,step,site,pwp_up,pwp_down,pwp_double,exact_up,exact_down,exact_double")
    for ell in 2:4
        state = dirac_state(ell)
        psi = zeros(ComplexF64, 256)
        psi[1 + sum(INITIAL[s] << (2s - 2) for s in 1:4)] = 1
        worst = 0.0
        for step in 0:STEPS
            if step > 0
                propagate!(gates, state, angles; pairgates=true)
                exact_step!(psi)
            end
            values = [dirac_readout(state, site) for site in 1:4]
            @assert isapprox(sum(v -> v[1], values), 2; atol=1e-11)
            @assert isapprox(sum(v -> v[2], values), 1; atol=1e-11)
            for site in 1:4
                exact = exact_readout(psi, site)
                worst = max(worst, maximum(abs.(values[site] .- exact)))
                println(io, join((ell, step, site, values[site]..., exact...), ','))
            end
        end
        println(stderr, "ell=$ell  max_abs_error=$worst")
        if ell == 4
            @assert worst < 1e-11
        end
    end
end

open(compare_hubbard, output, "w")
