# -*- coding: utf-8 -*-
"""Second prose pass: split the where-chains, fix attribution and symbols."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
s = io.open(P, encoding="utf-8").read()

E = []


def add(a, b):
    E.append((a, b))


add(r"A family $f\in\mathcal{F}$ is a triple $(g_f,A_f,\mathcal{E}_f)$ where $g_f$ is a program that maps a seed and a difficulty level to an instance $x\in\mathcal{X}_f$, where $\mathcal{X}_f$ is the instance space, where $A_f:\mathcal{X}_f\to\mathcal{Y}_f$ is the exact answer map computed by a solver on the answer space $\mathcal{Y}_f$, and where $\mathcal{E}_f$ is a set of intervention operators.",
    r"A family $f\in\mathcal{F}$ is a triple $(g_f,A_f,\mathcal{E}_f)$. Its generator $g_f$ maps a seed and a difficulty level to an instance $x\in\mathcal{X}_f$, where $\mathcal{X}_f$ is the instance space. The map $A_f:\mathcal{X}_f\to\mathcal{Y}_f$ is the exact answer map, which a solver computes on the answer space $\mathcal{Y}_f$, and $\mathcal{E}_f$ is a set of intervention operators.")

add(r"An operator $e\in\mathcal{E}_f$ maps an instance to an edited instance $e(x)$ and carries a certificate $c_e\in\{\mathrm{change},\mathrm{preserve},\mathrm{action}\}$ that the solver issues after recomputing the answer, where $\mathrm{change}$ means $A_f(e(x))\neq A_f(x)$, where $\mathrm{preserve}$ means equality, and where $\mathrm{action}$ means that the answers agree after a known bijection",
    r"An operator $e\in\mathcal{E}_f$ maps an instance to an edited instance $e(x)$ and carries a certificate $c_e\in\{\mathrm{change},\mathrm{preserve},\mathrm{action}\}$ that the solver issues after recomputing the answer. The value $\mathrm{change}$ means $A_f(e(x))\neq A_f(x)$, $\mathrm{preserve}$ means equality, and $\mathrm{action}$ means that the answers agree after a known bijection")

add(r"CCT has three parts, the certified operator set of a root, the pool that projects it, and the flat token objective that consumes the projection. The first subsection states the object, the second states the objective and the third states how the alignment is used beyond the loss.",
    r"CCT has three parts, the certified operator set of a root, the pool that projects it, and the flat token objective that consumes the projection. The three subsections below take them in that order.")

add(r"has three uses that the loss does not consume.", r"has three uses that the flat loss does not consume.")
add(r"which separates a stale parent answer from a wrong update at the level of the trace rather than at the level of the final number.",
    r"which separates a stale parent answer from a wrong update in the trace rather than in the final number.")
add(r"And the pair of token spans $(\mathcal{T}^{\mathrm{up}},\mathcal{T}^{\mathrm{pre}})$ defines the masked variant",
    r"The third use is the pair of token spans $(\mathcal{T}^{\mathrm{up}},\mathcal{T}^{\mathrm{pre}})$, which defines the masked variant")

add(r"The failure matters because a fluent trace hides it, so final answer accuracy never shows which state went wrong, and the edit rather than the problem is the unit that supervision has to reach.",
    r"Because a fluent trace hides the failure, final answer accuracy never shows which state went wrong, and the edit rather than the problem is the unit that supervision has to reach.")
add(r"so each state is labeled changed, preserved or answer transforming, and the pair enters an ordinary token objective with no extra term.",
    r"so each state is labeled changed or preserved, and the pair enters an ordinary token objective with no extra term.")
add(r"and the study separates the view types that practice mixes, so the gain is attributed to one of them rather than to the union of all of them.",
    r"and the study separates the view types that practice mixes, so the gain is attributed to particular view types rather than to the union of all of them.")
add(r"so the study separates the view types that practice mixes, so the gain is attributed to one of them rather than to the union of all of them.",
    r"so the study separates the view types that practice mixes, so the gain is attributed to particular view types rather than to the union of all of them.")

add(r"The variant is a change of measure on the same estimator at a fixed budget, since it reweights the token spans of a pool that already presents the states, so by the argument above the prediction is that it is neutral at best.",
    r"The variant reweights the token spans of a pool that already presents the states, so at a fixed budget it is a change of measure on the same estimator, and the argument above predicts that it is neutral at best.")

add(r"The family set has six constructors and three of them supply the historical comparison, so a family whose solver returns no exact answer sits outside the scope of the certification.",
    r"The family set has six families and three of them supply the historical comparison. Certification needs a solver that returns the exact answer, so a family without one lies outside the construction.")
add(r"which bounds what a budget can buy and is why the scaling rows are read as a comparison between pools at matched budget rather than as a claim that more supervision always helps.",
    r"which bounds what a budget can buy. Every comparison in this paper therefore holds the token budget fixed rather than testing whether more supervision helps.")
add(r"The bounds of Theorem~\ref{thm:prop} are union bounds on state error, and they do not turn a surrogate decrease into a test time gain.",
    r"Theorem~\ref{thm:prop} is a union bound on state error, and that bound does not turn a surrogate decrease into a test time gain.")

add(r"where $w$ is a weight vector over the five classes with $w_u\ge0$ and $\sum_u w_u=1$.",
    r"where $w$ is a weight vector over the five classes with $w_u\ge0$ and $\sum_u w_u=1$.")

# symbol hygiene
add(r"let $\pi_U$ be the pool that keeps the classes in $U$", r"let $\Pi_U$ be the pool that keeps the classes in $U$")
add(r"the canonical pool is $\pi_{\{0\}}$, the symmetry pool is $\pi_{\{0,\mathrm{sym}\}}$, the counterfactual pool is $\pi_{\{0,\mathrm{chg}\}}$, the mixed pool is $\pi_{\{0,\mathrm{sym},\mathrm{chg}\}}$ and the full pool is $\pi_{U}$ for all five classes.",
    r"the canonical pool is $\Pi_{\{0\}}$, the symmetry pool is $\Pi_{\{0,\mathrm{sym}\}}$, the counterfactual pool is $\Pi_{\{0,\mathrm{chg}\}}$, the mixed pool is $\Pi_{\{0,\mathrm{sym},\mathrm{chg}\}}$ and the full pool is $\Pi_{U}$ for all five classes.")
add(r"The margins are tested with a one sided interval and an equivalence test rather than read off a non significant difference.",
    r"The margins are tested with one sided tests and an equivalence test rather than read off a non significant difference.")
add(r"the flat token objective is its marginalisation over the classes of $U$",
    r"the flat token objective is its marginalization over the classes of $U$")
add(r"The set is closed under composition in the sense of Lemma~\ref{lem:comp}, because the composition of two certified operators is certified and its mask is contained in the union of the two masks.",
    r"Composition is supported in the sense of Lemma~\ref{lem:comp}, because the composition of two certified operators is certified and its mask is contained in the union of the two masks.")

miss = 0
for a, b in E:
    if a not in s:
        print("MISS:", a[:70].replace("\n", " "))
        miss += 1
    else:
        s = s.replace(a, b, 1)
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("applied", len(E) - miss, "of", len(E))
