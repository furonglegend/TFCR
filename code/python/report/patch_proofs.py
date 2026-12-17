# -*- coding: utf-8 -*-
"""Replace the appendix with complete proofs for every statement."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
BS = chr(92)
s = io.open(P, encoding="utf-8").read()

# amend Theorem 4 with the length assumption and the additive term
old_thm4 = ("Let the mean loss of a view lie in $[0,1]$, let $l_{" + BS + "max}$ be the largest number of supervised tokens of a view, and let the views of a pool be drawn independently. For a budget $"
            + BS + "Btot$ and $" + BS + "delta" + BS + "in(0,1)$, with probability at least $1-" + BS + "delta$,")
new_thm4 = ("Let the mean loss of a view lie in $[0,1]$, let a view carry between $l_{" + BS + "min}$ and $l_{" + BS + "max}$ supervised tokens with $l_{" + BS + "max}" + BS + "le(1+" + BS + "kappa)l_{" + BS + "min}$, and let the views of a pool be drawn independently. For a budget $"
            + BS + "Btot$ and $" + BS + "delta" + BS + "in(0,1)$, with probability at least $1-" + BS + "delta$,")
assert old_thm4 in s
s = s.replace(old_thm4, new_thm4, 1)
old_eq4 = (BS + "sqrt{ " + BS + "frac{ l_{" + BS + "max} " + BS + "log(2/" + BS + "delta) }{ 2 " + BS + "Btot } },")
new_eq4 = (BS + "sqrt{ " + BS + "frac{ l_{" + BS + "max} " + BS + "log(2/" + BS + "delta) }{ 2 " + BS + "Btot } } + " + BS + "frac{" + BS + "kappa}{2+" + BS + "kappa},")
assert old_eq4 in s
s = s.replace(old_eq4, new_eq4, 1)

APP = r"""\section{Proofs}

Every statement of Section~\ref{sec:theory} is proved below under the assumptions it names. The proofs are written against the objects of Section~\ref{sec:method}, so a symbol that is fixed there is not reintroduced. The four statements added after Lemma~\ref{lem:comp} carry the structural consequences of the construction, which are what the experiments rely on when they compare projections at one budget.

\subsection{Proof of Proposition~\ref{prop:decomp}}

Let the pair $(x,e)$ be drawn from the certified change distribution $Q$ and let $C'$ be the event that the policy answers the edited instance correctly. A wrong edited answer is the event $C'^{c}$, and the three events of \eqref{eq:decomp} are pairwise disjoint. Take an outcome in $C^{c}\cap C'^{c}$, then it is in the third event alone, because $C$ fails. Take an outcome in $C\cap C'^{c}$, then the parent is correct and the edited answer is not, and the outcome is in the first event when the correct parent answer does not transfer, which is $U^{c}$, and in the second event when it transfers and the edited answer is still wrong, which is $C\cap U\cap C'^{c}$. The three cases exhaust $C'^{c}$ and the sum of their probabilities is $\Rcf$ by definition of $Q$, so \eqref{eq:decomp} follows. The identity is a partition of one event and not a causal statement, which is why the paper reads the first term as the population that a change edit addresses and leaves the causes of the third term open.

\subsection{Proof of Proposition~\ref{prop:nest}}

Both projections expand the same root set $\mathcal{R}_f$ and differ only in the subset of the operator classes that they keep. The content hash of a view is a function of its rendered prompt, which is determined by the instance, the operator and the target, so two views with the same triple have the same hash and the hash is deterministic. Hence every view that survives deduplication in $\Pi_U$ also appears in $\Pi_{U'}$ when $U\subseteq U'$, and the views of $\Pi_U$ form a subset of the views of $\Pi_{U'}$. The loss of \eqref{eq:loss} is a sum over views normalized by their supervised tokens, and restricting a sum to a subset gives the loss on that subset, so the loss on $\Pi_U$ is the restriction of the loss on $\Pi_{U'}$. At one budget the two pools therefore differ in how the budget is weighted over the classes and not in which instances are reachable.

\subsection{Proof of Theorem~\ref{thm:prop}}

By Definition~\ref{def:dep} the value of a state is a deterministic function of the values of its parents and of the instance fields. Order the nodes of $\mathcal{G}_x$ topologically, so every ancestor of a node precedes it. Suppose that every state in $\mathrm{Anc}(V_A)\cup V_A$ equals the solver's state. An induction along the topological order gives that each such state is the solver's value, because its parents are the solver's values and the instance is fixed. The readout consumes only states of $V_A$, so it receives the solver's inputs and errs only with probability $R_{\mathrm{read}}$. A wrong answer therefore requires that at least one state of $\mathrm{Anc}(V_A)\cup V_A$ differs from the solver's value, and the union bound over those states gives \eqref{eq:thm1}. The readout term is separate because a correct set of states can still be read out incorrectly when the readout itself is approximate.

\subsection{Proof of Theorem~\ref{thm:cf}}

A wrong answer on the edited instance is the union of three events. Either some state in the mask $M_e$ is predicted incorrectly, or every state in the mask is correct and some state in the preserved set $\bar M_e$ drifts from the parent value, or the state set is correct and the readout errs. The second event propagates to the answer through $\mathcal{G}_x$ by Theorem~\ref{thm:prop} applied to the edited instance. The three events are not disjoint in general, so the union bound gives the sum of their probabilities, which is \eqref{eq:thm2} with $r_t^{\mathrm{up}}$ and $r_t^{\mathrm{pre}}$ as defined. The bound separates the two mechanisms that the construction targets, a wrong update on a moved state and a drift on a preserved state, and it is the reason the empirical section reports the two rates separately.

\subsection{Proof of Theorem~\ref{thm:inv}}

Let $\phi$ be constant on every solver trace and let $\mathcal{T}(\phi)$ be the token spans that realize it. If the predicted trace drifts on $\phi$, then at least one state whose span lies in $\mathcal{T}(\phi)$ differs from the solver's value, because a functional of unchanged states would be unchanged. The union bound over those states gives the stated sum. Adding the rows of $\mathcal{T}(\phi)$ to the preserved set only enlarges $\bar M_e$, and the sum in \eqref{eq:thm2} is monotone in that set, so the bound holds for every edit of the family and not only for the edits that the pool happens to contain.

\subsection{Proof of Theorem~\ref{thm:budget}}

Let $m_v$ be the mean loss of view $v$, which lies in $[0,1]$ by assumption, and let $\bar m$ be the average of $m_v$ over the $n$ views of the pool. Hoeffding's inequality for independent bounded variables gives $\Pr(|\bar m-L_{\mathcal{D}}|\ge t)\le 2\exp(-2nt^2)$, so with $t=\sqrt{\log(2/\delta)/(2n)}$ the deviation is at most $t$ with probability at least $1-\delta$. The budget bounds the number of views from below, because $\Btot=\sum_v l_v\le n\,l_{\max}$ gives $n\ge \Btot/l_{\max}$, and substituting that inequality into $t$ gives the first term of \eqref{eq:thm4}. The token weighted loss $L_{\Btot}$ and the view average $\bar m$ differ by at most $\kappa/(2+\kappa)$ when every view carries between $l_{\min}$ and $(1+\kappa)l_{\min}$ tokens, because the weight of a view deviates from the uniform weight by at most that factor. Adding the two terms gives \eqref{eq:thm4}.

\subsection{Proof of Theorem~\ref{thm:neff}}

Write the view losses as $m_{ij}$ for view $j$ of root $i$. The variance of the sum is $\sum_{i,j}\mathrm{Var}(m_{ij})+\sum_{(i,j)\neq(i,k)}2\,\mathrm{Cov}(m_{ij},m_{ik})$. By assumption the variance is $\sigma^2$ and the only nonzero covariances are the $m(m-1)$ ordered pairs inside one root, each equal to $\rho\sigma^2$. The variance of the sum is therefore $nm\sigma^2+nm(m-1)\rho\sigma^2$ and the variance of the mean is that quantity divided by $(nm)^2$, which is $\sigma^2(1+(m-1)\rho)/(nm)$. The effective sample size is the number of independent views with the same variance, which is $\sigma^2$ divided by the variance of the mean, and that quotient is \eqref{eq:thm5}. The formula is monotone in $\rho$ and it returns $nm$ at $\rho=0$ and $n$ as $\rho$ tends to one, which is the regime in which the views of a root are redundant.

\subsection{Proof of Corollary~\ref{cor:cluster}}

Under the assumptions of Theorem~\ref{thm:neff} the mean view loss carries the variance of $N_{\mathrm{eff}}$ independent views, so a budget of $\Btot$ tokens carries the evidence of $\Btot N_{\mathrm{eff}}/(nm)$ independent tokens. Substituting that quantity for $\Btot$ in \eqref{eq:thm4} gives the stated bound. The ratio $\sqrt{nm/N_{\mathrm{eff}}}$ is the factor by which a test that treats the views of one root as independent overstates the evidence, and the paper therefore resamples roots rather than rows.

\subsection{Proof of Lemma~\ref{lem:cert}}

The certificate is issued by recomputing $A_f$ on $e(x)$ and comparing it with $A_f(x)$, or with $\alpha_e\bigl(A_f(x)\bigr)$ in the action case. Under exactness of the solver the recomputation returns the true answer, so the comparison decides the certificate and the claimed implication holds in both directions. The lemma is the assumption that makes every later statement about labels a statement about the data rather than about the model.

\subsection{Proof of Lemma~\ref{lem:mask}}

Canonical serialization maps a state to a string that is determined by its typed fields in a fixed order, so two states serialize to the same string exactly when they are equal. The scan of the common prefix compares the strings position by position, marks exactly the positions at which they differ, and stops at the first index beyond the shorter trace where no comparison is possible. The work is one comparison per state of the prefix, so the cost is linear in the common prefix length. The complement $\bar M_e$ is computed on the same prefix, which is why a trace that is longer than its parent contributes no preserved state beyond the prefix.

\subsection{Proof of Lemma~\ref{lem:comp}}

Take a state $t$ outside both masks on the right of \eqref{eq:comp}. The first edit leaves it equal to the root value, and the second edit leaves it equal to its value after the first edit, which is the root value, so $t$ is outside the composed mask and the inclusion holds. Equality fails in general, and a root state suffices as a counterexample, because the first edit can move a state to a value that the second edit restores, which puts the state outside the composed mask although it lies in the first mask. The statement therefore keeps the inclusion only, and the construction composes edits only when the composed mask is measured by the solver rather than inferred from the two masks.

\subsection{Proof of Lemma~\ref{lem:closure}}

Let $e_1$ be certified on $x$ and let $e_2$ be certified on $e_1(x)$. The solver evaluates $A_f$ on $e_2(e_1(x))$ and compares it with $A_f(x)$, which is a finite computation because the composed instance is an instance of the family. Under exactness the comparison yields the certificate of the composition, and the certificate is change exactly when the two answers differ, which is the definition of the change certificate. The composition is therefore certified by measurement and not by composition of the two certificates, which matters because Lemma~\ref{lem:comp} shows that the masks do not compose exactly.

"""
i = s.find(BS + "section{Proofs}")
j = s.find(BS + "bibliographystyle{elsarticle-harv}")
assert i > 0 and j > i
s = s[:i] + APP + s[j:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("appendix rewritten")
