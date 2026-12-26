"""Rational enclosures for the single homogeneous schedule in Section 4.2.
The derivatives used here apply on the first four periods, before the switch.
No floating point numbers enter the bounds.
"""
from fractions import Fraction as Q
from math import factorial

a = Q('0.1')
seed = Q('0.016') * Q('0.8')
loss = Q('0.01') + Q('0.116') * Q('0.8')
h = Q(1, 100)
scale = 10**12


def round12(x):
    return Q(round(x*scale), scale)


def taylor3(u, v):
    vacant = 1-u-v
    f = (a*u+seed)*vacant - Q('.005')*u
    g = (a*vacant-loss)*v
    j11, j12 = a*vacant - a*u - seed - Q('.005'), -a*u-seed
    j21, j22 = -a*v, a*vacant-loss-a*v
    u2, v2 = j11*f+j12*g, j21*f+j22*g
    u3 = j11*u2+j12*v2-2*a*f*(f+g)
    v3 = j21*u2+j22*v2-2*a*g*(f+g)
    return (round12(u+h*f+h*h*u2/2+h**3*u3/6),
            round12(v+h*g+h*h*v2/2+h**3*v3/6))


def exponential(x):
    # Truncate after degree 50 and enclose the tail using a geometric series.
    assert 0 <= x < 52
    y = sum(x**k/factorial(k) for k in range(51))
    return y, y+x**51/factorial(51)/(1-x/52)


def verify():
    # Infinity norms on the capacity triangle. D^3 F vanishes identically.
    F, L, H = Q('.113'), Q('.303'), Q('.4')
    assert max(a+seed, loss) <= F
    assert max(2*(a+seed)+Q('.005'),2*a+loss) <= L
    assert H >= 4*a
    M2 = L*F
    M3 = H*F*F + L*M2
    M4 = 3*H*F*M2 + L*M3
    assert M4 < Q('.01')
    u, v = Q('.1813178663'), Q('.2')
    for _ in range(2500):
        u, v = taylor3(u, v)
        assert u > 0 and v > 0 and u+v < 1
    # e^(Lh) <= 1/(1-Lh). An upper bound for the propagated local errors.
    factor = 1/(1-L*h)
    err = (Q('.01')*h**4/24 + Q(1, 2*scale))*(factor**2500-1)/(factor-1)
    assert err < Q('.000004')
    print("Rational rounded centre at t=25",u,v,"error <",Q('.000004'))
    ul, uh, vl, vh = map(Q, ['.71141','.71144','.04566','.04569'])
    assert ul < u-err < u+err < uh and vl < v-err < v+err < vh
    assert uh+vh < Q('.90') and ul>Q('.65') and vh<Q('.05')
    for s in (10,17,25):
        A, B = Q('.95'), Q('.90')
        e, E = exponential(A*s/10)
        g, G = exponential(B*s/10)
        d = 1+ul*(e-1)/A+vl*(g-1)/B
        D = 1+uh*(E-1)/A+vh*(G-1)/B
        low, high = vl*g/D, vh*G/d
        zlow, zhigh = (ul*e+vl*g)/D, (uh*E+vh*G)/d
        if s==10:
            assert zhigh < B and high < Q('.04970')
        if s==17:
            assert low > Q('.05019')
        if s==25:
            assert zlow > B and high < Q('.04965')
        # Outward truncation for display only, with rational comparisons above.
        print('elapsed',s,'v x 10^7', [low*10**7//1,-(-high*10**7//1)],
              'total x 10^7', [zlow*10**7//1,-(-zhigh*10**7//1)])


if __name__ == '__main__':
    verify()
