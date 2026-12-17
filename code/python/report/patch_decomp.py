# -*- coding: utf-8 -*-
"""Reinstate the three population decomposition as a proposition in the method."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
BS = chr(92)
s = io.open(P, encoding="utf-8").read()

block = (BS + "subsection{The counterfactual risk and its populations}" + "\n"
         + BS + "label{sec:decomp}" + "\n\n"
         + BS + "begin{proposition}[Three populations]" + "\n"
         + BS + "label{prop:decomp}" + "\n"
         + "For a certified change edit with a correct parent answer the counterfactual risk splits into the probability of a wrong update from a correct parent, the probability that a correct parent does not transfer and the probability that the parent itself is wrong, as in " + BS + "eqref{eq:decomp}." + "\n"
         + BS + "end{proposition}" + "\n\n"
         + "The statement of Proposition~" + BS + "ref{prop:decomp} separates three populations, and its proof is in Appendix~" + BS + "ref{app:proofs}." + "\n"
         + BS + "begin{equation}" + "\n"
         + BS + "Rcf=" + BS + "Pr(C" + BS + "cap U^{c})+" + BS + "Pr(C" + BS + "cap U" + BS + "cap C'^{c})+" + BS + "Pr(C^{c}" + BS + "cap C'^{c})," + "\n"
         + BS + "label{eq:decomp}" + "\n"
         + BS + "end{equation}" + "\n"
         + "where " + "$U$" + " is the event that a correct parent answer transfers, where " + "$C'$" + " is the event that the policy answers the edited instance correctly, and where " + "$C^{c}" + BS + "cap C'^{c}$" + " is the joint failure in which the parent is already wrong. The first term is a wrong update from a correct parent, the second is a correct parent whose answer does not transfer, and the third is a joint failure that no pair with a correct parent can reach." + "\n\n"
         + "The decomposition decides the design of the pool. The first term is the population that a change edit addresses, so a pool must present pairs whose traces differ on exactly the states that the edit moves. A pool of canonical views never presents such a pair, and a pool of symmetry views presents pairs whose answers agree, which leaves the first term unconstrained and explains why symmetry augmentation and canonical training can both fit a pool and still miss an edited instance. The third term is not reachable from pairs with a correct parent, so the construction leaves it to the root distribution and does not claim it." + "\n\n")

anchor = BS + "subsection{The objective and the uses of the alignment}"
assert anchor in s, "anchor"
s = s.replace(anchor, block + anchor, 1)

# label the proof appendix so the pointer resolves
if BS + "section{Proofs}" in s:
    s = s.replace(BS + "section{Proofs}", BS + "section{Proofs}" + "\n" + BS + "label{app:proofs}", 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("decomposition block inserted")
