"""T2 (SymPy exact): (1) equal-Kd entropic storage identity dW/dU_i = ln(v_i/v*) for a k-step arc, k=1,2,3;
(2) exact entropic dissipation identity  Wdot = phi(u)-phi(y) - sum KL ;  (3) strict convexity of W;
(4) exact curl defect  d_{U2} ln v1 - d_{U1} ln v2 = -(K1-K2)/(D (K1+E)(K2+E)) for K1 != K2.
E(U) defined implicitly by E + sum U_i E/(K_i+E) = Etot; derivatives via implicit differentiation."""
import sympy as sp, json

out = {}
# ---------- (1)-(3): equal Kd, general k
for k in (1, 2, 3):
    U = sp.symbols(f"U1:{k+1}", positive=True)
    c = sp.symbols(f"c1:{k+1}", positive=True)
    K, vs, Et, E = sp.symbols("K vstar Etot E", positive=True)
    q = sum(U)
    qs = sp.symbols("q", positive=True)
    # E(q): E + q E/(K+E) = Etot  ->  F(E,q)=0 ; dE/dq = -F_q/F_E
    F = E + qs * E / (K + E) - Et
    dE_dq = sp.simplify(-sp.diff(F, qs) / sp.diff(F, E))
    h = E / (K + E)
    dlnh_dq = sp.simplify(sp.diff(sp.log(h), E) * dE_dq)       # d/dq ln h(q)
    v = [c[i] * U[i] * h for i in range(k)]                    # v_i = c_i U_i h
    # W = sum U_i (ln(c_i U_i/v*) - 1) + int_0^q ln h ; dW/dU_i = ln(c_i U_i/v*) + ln h
    # (derivative of the integral term w.r.t. U_i is ln h(q) by the fundamental theorem of calculus)
    gradW = [sp.log(c[i] * U[i] / vs) + sp.log(h) for i in range(k)]
    chk1 = [sp.simplify(sp.expand_log(gradW[i] - sp.log(v[i] / vs), force=True)) for i in range(k)]
    # dissipation identity: Wdot = sum_i ln(v_i/v*) Udot_i, Udot_1 = u - v_1, Udot_i = v_{i-1}-v_i
    u = sp.symbols("u", positive=True)
    vv = [u] + v
    Wdot = sum(sp.log(v[i] / vs) * (vv[i] - vv[i + 1]) for i in range(k))
    phi = lambda r: r * sp.log(r / vs) - r + vs
    KL = lambda a, b: a * sp.log(a / b) - a + b
    rhs = phi(u) - phi(v[-1]) - KL(u, v[0]) - sum(KL(v[i], v[i + 1]) for i in range(k - 1))
    chk2 = sp.simplify(sp.expand_log(sp.expand(Wdot - rhs), force=True))
    # convexity: Hess W = diag(1/U_i) + (ln h)'(q) 11^T ; show q|(ln h)'| = r/(1+r), r = qK/(K+E)^2 <1
    r = qs * K / (K + E) ** 2
    chk3 = sp.simplify(-qs * dlnh_dq - r / (1 + r))
    out[f"k={k}"] = dict(grad_identity=[str(x) for x in chk1], dissipation_identity=str(chk2), convexity_margin_identity=str(chk3))
    print(f"k={k}: dW/dU_i - ln(v_i/v*) = {chk1}; Wdot - [phi(u)-phi(y)-sumKL] = {chk2}; q|(ln h)'| - r/(1+r) = {chk3}", flush=True)

# ---------- (4) curl defect, K1 != K2
U1, U2, K1, K2, c1, c2, E, Et = sp.symbols("U1 U2 K1 K2 c1 c2 E Etot", positive=True)
F = E + U1 * E / (K1 + E) + U2 * E / (K2 + E) - Et
FE = sp.diff(F, E)
E1 = -sp.diff(F, U1) / FE
E2 = -sp.diff(F, U2) / FE
D = 1 + U1 * K1 / (K1 + E) ** 2 + U2 * K2 / (K2 + E) ** 2
assert sp.simplify(FE - D) == 0
lnv1 = sp.log(c1) + sp.log(U1) + sp.log(E) - sp.log(K1 + E)
lnv2 = sp.log(c2) + sp.log(U2) + sp.log(E) - sp.log(K2 + E)
d21 = sp.diff(lnv1, E) * E2        # d/dU2 ln v1  (U1, c1 explicit parts don't depend on U2)
d12 = sp.diff(lnv2, E) * E1        # d/dU1 ln v2
curl = sp.simplify(d21 - d12)
target = -(K1 - K2) / (D * (K1 + E) * (K2 + E))
print("curl =", curl, "; curl - closed form =", sp.simplify(curl - target), flush=True)
out["curl"] = dict(curl=str(curl), closed_form=str(target), diff=str(sp.simplify(curl - target)))
json.dump(out, open("data/t6_entropic_identity_T2.json", "w"), indent=1)
