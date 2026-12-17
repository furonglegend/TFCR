# -*- coding: utf-8 -*-
"""Rename the two sections and add four statements to the theory."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
BS = chr(92)
s = io.open(P, encoding="utf-8").read()

s = s.replace(BS + "section{Method}", BS + "section{Methodology}", 1)
s = s.replace(BS + "section{Limitations}", BS + "section{Discussion}", 1)

NEW = (BS + "begin{lemma}[Certificate closure]" + "\n"
       + BS + "label{lem:closure}" + "\n"
       + "Let $e_1$ be certified on $x$ and let $e_2$ be certified on $e_1(x)$. Then the composition $e_2" + BS + "circ e_1$ carries a certificate that the solver computes on $x$, and that certificate is " + "$" + BS + "mathrm{change}$" + " exactly when " + "$A_f(e_2(e_1(x)))" + BS + "neq A_f(x)$" + "." + "\n"
       + BS + "end{lemma}" + "\n\n"
       + BS + "begin{proposition}[Nesting of projections]" + "\n"
       + BS + "label{prop:nest}" + "\n"
       + "For $U" + BS + "subseteq U'$ the views of $" + BS + "Pi_U$ form a subset of the views of $" + BS + "Pi_{U'}$ after deduplication by the content hash, so the loss on $" + BS + "Pi_U$ is the restriction of the loss on $" + BS + "Pi_{U'}$ to that subset, and a comparison of two projections at one budget compares the weighting of views rather than the support of the instance set." + "\n"
       + BS + "end{proposition}" + "\n\n"
       + BS + "begin{theorem}[Budget concentration]" + "\n"
       + BS + "label{thm:budget}" + "\n"
       + "Let the mean loss of a view lie in $[0,1]$, let $l_{" + BS + "max}$ be the largest number of supervised tokens of a view, and let the views of a pool be drawn independently. For a budget $" + BS + "Btot$ and $" + BS + "delta" + BS + "in(0,1)$, with probability at least $1-" + BS + "delta$," + "\n"
       + BS + "begin{equation}" + "\n"
       + BS + "left| L_{" + BS + "Btot}( " + BS + "theta) - L_{" + BS + "mathcal{D}}( " + BS + "theta) " + BS + "right| " + BS + "le " + BS + "sqrt{ " + BS + "frac{ l_{" + BS + "max} " + BS + "log(2/" + BS + "delta) }{ 2 " + BS + "Btot } }," + "\n"
       + BS + "label{eq:thm4}" + "\n"
       + BS + "end{equation}" + "\n"
       + "where $" + BS + "mathcal{D}$ is the pool that the views are drawn from, where $L_{" + BS + "Btot}$ is the average loss over the $" + BS + "Btot$ supervised tokens and where $L_{" + BS + "mathcal{D}}$ is the risk of the pool." + "\n"
       + BS + "end{theorem}" + "\n\n"
       + BS + "begin{theorem}[Effective sample size under root clustering]" + "\n"
       + BS + "label{thm:neff}" + "\n"
       + "Let a pool hold $n$ roots with $m$ views each, let the view losses have variance $" + BS + "sigma^2$, let two views of one root have correlation $" + BS + "rho$ and let views of different roots be uncorrelated. Then the mean view loss has variance $" + BS + "sigma^2(1+(m-1)" + BS + "rho)/(nm)$ and its effective sample size is" + "\n"
       + BS + "begin{equation}" + "\n"
       + "N_{" + BS + "mathrm{eff}} = " + BS + "frac{nm}{1+(m-1)" + BS + "rho}," + "\n"
       + BS + "label{eq:thm5}" + "\n"
       + BS + "end{equation}" + "\n"
       + "where $" + BS + "rho" + BS + "in[0,1)$ is the within root correlation." + "\n"
       + BS + "end{theorem}" + "\n\n"
       + BS + "begin{corollary}[Clustered comparison]" + "\n"
       + BS + "label{cor:cluster}" + "\n"
       + "Under the assumptions of Theorem~" + BS + "ref{thm:neff}, the bound of Theorem~" + BS + "ref{thm:budget} holds with $" + BS + "Btot$ replaced by $" + BS + "Btot N_{" + BS + "mathrm{eff}}/nm$, so a test that treats the views of one root as independent overstates the evidence by the factor $" + BS + "sqrt{nm/N_{" + BS + "mathrm{eff}}}$." + "\n"
       + BS + "end{corollary}" + "\n\n"
       + BS + "begin{remark}[How the four statements are used]" + "\n"
       + "Lemma~" + BS + "ref{lem:closure} closes the operator set under composition, Proposition~" + BS + "ref{prop:nest} licenses the comparison between projections, Theorem~" + BS + "ref{thm:budget} fixes what a budget can certify and Theorem~" + BS + "ref{thm:neff} says how much evidence a cluster of views carries. None of the four is used as a claim about test time accuracy." + "\n"
       + BS + "end{remark}" + "\n\n")

anchor = BS + "begin{remark}[Scope]"
assert anchor in s
s = s.replace(anchor, NEW + anchor, 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("theory extended")
