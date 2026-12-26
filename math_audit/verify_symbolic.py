"""Check the algebra of the expanded clearing and planting model with exact arithmetic."""

from itertools import combinations
from math import comb

import sympy as sp


def verify_reactions():
    u, v, p, m, b, s = sp.symbols("u v P M B sigma", nonnegative=True)
    au, av, lu, lv, eta, delta = sp.symbols(
        "alpha_u alpha_v lambda_u lambda_v eta delta", positive=True
    )
    g = p * (1 - u - v)
    native = u * (au * g - lu) + eta * b * g
    invader = v * (av * g - lv - delta * m) + s * g

    assert sp.expand(native.subs(u, 0) - b * eta * p * (1 - v)) == 0
    assert sp.expand(invader.subs(v, 0) - p * s * (1 - u)) == 0
    assert sp.expand((native + invader).subs(v, 1 - u)
                     + lu * u + (lv + delta * m) * (1 - u)) == 0
    assert sp.factor(sp.diff(native, v)) == -p * (au * u + eta * b)
    assert sp.factor(sp.diff(invader, u)) == -p * (av * v + s)

    z = sp.Symbol("z", real=True)
    cooperative = tuple(f.subs(u, 1 - z) for f in (-native, invader))
    assert sp.expand(sp.diff(cooperative[0], v) - p * (au * (1 - z) + eta * b)) == 0
    assert sp.expand(sp.diff(cooperative[1], z) - p * (av * v + s)) == 0
    for parameter, expected in (
        (lu, sp.Matrix([u, 0])),
        (eta, sp.Matrix([-b * g, 0])),
        (delta, sp.Matrix([0, -m * v])),
        (s, sp.Matrix([0, g])),
    ):
        assert (sp.Matrix([-native, invader]).diff(parameter) - expected).applyfunc(sp.simplify) == sp.zeros(2, 1)

    beta = av / au
    r = beta * lu - lv
    treated_log_ratio = invader / v - beta * native / u
    assert sp.cancel(treated_log_ratio.subs({m: 0, b: 0}) - r - s * g / v) == 0
    resident = 1 - lu / (au * p)
    assert sp.simplify((av * p * (1-u) - lv).subs(u, resident) - r) == 0
    log_u, log_v = sp.symbols("log_u log_v", cls=sp.Function)
    x = sp.Symbol("x", real=True)
    for y in (log_u(x), log_v(x)):
        ratio = sp.diff(sp.exp(y), x, 2) / sp.exp(y)
        assert sp.simplify(ratio - sp.diff(y, x, 2) - sp.diff(y, x)**2) == 0
    print("PASS reaction faces, comparison signs, ODE log ratio, rare growth and spatial log identity")
    return native, invader, (u, v, p, m, b, s, au, av, lu, lv, eta, delta)


def verify_native_bound():
    a, loss, e, c = sp.symbols("a loss e C", positive=True)
    t = sp.Symbol("t", nonnegative=True)
    linear = a - loss - e
    root = (linear + sp.sqrt(linear**2 + 4*a*e)) / (2*a)
    assert sp.simplify(-a*root**2 + linear*root + e) == 0
    k = 1 - loss/a
    barrier = k / (1 - (1 - k/c)*sp.exp(-(a-loss)*t))
    assert sp.simplify(barrier.subs(t, 0) - c) == 0
    assert sp.simplify(sp.diff(barrier, t) - barrier*(a-loss-a*barrier)) == 0
    base = root.subs({a: 2, loss: sp.Rational(1, 2), e: sp.Rational(8, 25)})
    assert (base - sp.Rational(79, 100)).is_positive
    assert (sp.Rational(4, 5) - base).is_positive
    print("PASS controlled ceiling and logistic barrier; baseline root =", base.evalf(14))


def verify_schedule_counts():
    choices = tuple(map(frozenset, combinations(range(8), 4)))
    exact = [sum(len(m & b) == k for m in choices for b in choices) for k in range(5)]
    assert exact == [comb(8, 4)*comb(4, k)*comb(4, 4-k) for k in range(5)]
    assert [sum(exact[:k+1]) for k in range(5)] == [70, 1190, 3710, 4830, 4900]
    assert 4 * sp.Rational(4, 5) * sp.Rational(25, 4) == 20
    print("PASS exact schedule counts", exact, "and doses (20, 20)")


def verify_spatial_counterexample(native, invader, symbols):
    u, v, p, m, b, s, au, av, lu, lv, _, _ = symbols
    q = sp.Rational
    fixed = {p: 1, m: 0, b: 0, s: 0, au: 2, av: q(3, 2), lu: q(1, 2), lv: q(3, 10)}
    u_rhs, v_rhs = native.subs(fixed), invader.subs(fixed)

    def log_average_rate(profile):
        means = [sum(component)/2 for component in zip(*profile, strict=True)]
        average = [sum(f.subs({u: uu, v: vv}) for uu, vv in profile)/2 for f in (u_rhs, v_rhs)]
        return means, average[1]/means[1] - q(3, 4)*average[0]/means[0]

    even = ((q(1, 2), q(1, 10)),) * 2
    both = (even,
            ((q(2, 5), q(1, 10)), (q(3, 5), q(1, 10))),
            ((q(1, 2), q(1, 20)), (q(1, 2), q(3, 20))))
    outcomes = [log_average_rate(profile) for profile in both]
    assert all(mean == [q(1, 2), q(1, 10)] for mean, _ in outcomes)
    rates = [rate for _, rate in outcomes]
    assert rates == [q(3, 40), q(21, 200), q(3, 80)]
    print("PASS spatial averaging counterexample; identical means, log-ratio rates", rates)


def verify_endpoint_counterexample():
    # Set the initial invader density equal to the necessary ceiling. Before a
    # first hit of u_min, the ODE identity gives v(t) <= v_max at that hit.
    q = sp.Rational
    p = q(4, 5) + q(4, 5)/sp.pi**2
    u0, u_min, v_max, beta, r, horizon = q(7, 10), q(13, 20), q(1, 20), q(3, 4), q(3, 40), 10
    ceiling = v_max*(u0/u_min)**beta * sp.exp(-r*horizon)
    native_derivative_at_hit = u_min*(2*p*(1-u_min-v_max)-q(1, 2))
    assert native_derivative_at_hit.is_positive
    assert (v_max-ceiling).is_positive
    assert (1-u0-ceiling).is_positive
    print("PASS strict ODE counterexample certificate; v(0) =", ceiling.evalf(14),
          "and lower bound on du/dt at a putative first hit =", native_derivative_at_hit.evalf(14))


def main():
    reactions = verify_reactions()
    verify_native_bound()
    verify_schedule_counts()
    verify_spatial_counterexample(*reactions)
    verify_endpoint_counterexample()


if __name__ == "__main__":
    main()
