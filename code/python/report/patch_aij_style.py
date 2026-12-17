# -*- coding: utf-8 -*-
"""AIJ house style: authors, numbered references, section names, declarations, Corollary 1."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
s = io.open(P, encoding="utf-8").read()

E = []


def add(a, b):
    E.append((a, b))


# 1. front matter: real authors, two affiliations, two corresponding authors
add(r"""\author{Anonymous}
\address{}""",
    r"""\author[zju,cor1]{Rong Fu}
\ead{rongfu.legend@zju.edu.cn}
\author[ali]{Hu Wei}
\ead{kongwang@alibaba-inc.com}
\author[zju,ali,cor2]{Ruichen Mao}
\ead{maoruichen@zhejianglab.org}
\author[zju]{Jing Ying}
\ead{csyingj@zju.edu.cn}
\author[zju]{Weidong Geng}
\ead{gengwd@zju.edu.cn}

\affiliation[zju]{organization={Zhejiang University},
            addressline={Hangzhou},
            country={China}}
\affiliation[ali]{organization={Alibaba Group},
            country={China}}

\cortext[cor1]{Corresponding author.}
\cortext[cor2]{Corresponding author.}""")

# 2. section names that AIJ uses
add(r"\section{Theory}", r"\section{Theoretical analysis}")
add(r"\section{Conclusion}", r"\section{Conclusions}")

# 3. the corollary states a variance fact and a tail fact, not a borrowed concentration bound
old_cor = r"""\begin{corollary}[Clustered comparison]
\label{cor:cluster}
Under the assumptions of Theorem~\ref{thm:neff}, the bound of Theorem~\ref{thm:budget} holds with $\Btot$ replaced by $\Btot N_{\mathrm{eff}}/nm$, so a test that treats the views of one root as independent overstates the evidence by the factor $\sqrt{nm/N_{\mathrm{eff}}}$.
\end{corollary}"""
new_cor = r"""\begin{corollary}[Clustered comparison]
\label{cor:cluster}
Let the view losses satisfy the variance model of Theorem~\ref{thm:neff}, let $\sigma_r^2=\sigma^2(1+(m-1)\rho)/m$ be the variance of the mean loss of one root, and let the root means be sub-Gaussian with parameter $\sigma_r$. Then the mean view loss has standard deviation $\sigma/\sqrt{N_{\mathrm{eff}}}$, which equals $\sigma_r/\sqrt{n}$, and for $\delta\in(0,1)$ it deviates from its expectation by at most
\begin{equation}
\sigma_r\sqrt{\frac{2\log(2/\delta)}{n}}=\sigma\sqrt{\frac{2\log(2/\delta)}{N_{\mathrm{eff}}}}
\label{eq:cor1}
\end{equation}
with probability at least $1-\delta$, where $n$ is the number of roots and $m$ is the number of views per root. A test that treats the $nm$ views of one root as independent understates the standard error by the factor $\sqrt{nm/N_{\mathrm{eff}}}$, so its interval is widened by that factor.
\end{corollary}"""
add(old_cor, new_cor)

# 4. the appendix proof follows the new statement
old_proof = r"""Under the assumptions of Theorem~\ref{thm:neff} the mean view loss carries the variance of $N_{\mathrm{eff}}$ independent views, so a budget of $\Btot$ tokens carries the evidence of $\Btot N_{\mathrm{eff}}/(nm)$ independent tokens. Substituting that quantity for $\Btot$ in \eqref{eq:thm4} gives the stated bound. The ratio $\sqrt{nm/N_{\mathrm{eff}}}$ is the factor by which a test that treats the views of one root as independent overstates the evidence, and the paper therefore resamples roots rather than rows."""
new_proof = r"""The variance of the mean view loss is $\sigma^2/N_{\mathrm{eff}}$ by \eqref{eq:thm5}, and $\sigma^2/N_{\mathrm{eff}}=\sigma_r^2/n$ under the stated $\sigma_r^2$, so the standard deviation is $\sigma/\sqrt{N_{\mathrm{eff}}}=\sigma_r/\sqrt{n}$. The mean is an average of the $n$ root means, which are independent by the assumption that views of different roots are uncorrelated. A sub-Gaussian average of $n$ independent variables with parameter $\sigma_r$ deviates by $t$ with probability at most $2\exp(-nt^2/(2\sigma_r^2))$, and setting that probability to $\delta$ gives $t=\sigma_r\sqrt{2\log(2/\delta)/n}$, which is \eqref{eq:cor1}. The ratio $\sqrt{nm/N_{\mathrm{eff}}}$ compares the standard error of the $nm$ views with the standard error of the mean, and the paper therefore resamples roots rather than rows. No concentration of the token weighted loss follows from this statement alone, which is why Theorem~\ref{thm:budget} is stated separately."""
add(old_proof, new_proof)

# 5. AIJ declarations, placed after the proofs and before the references
decl = r"""\section*{CRediT authorship contribution statement}

\textbf{Rong Fu:} Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing of the original draft, Visualization. \textbf{Hu Wei:} Conceptualization, Resources, Supervision, Writing, review and editing. \textbf{Ruichen Mao:} Methodology, Software, Validation, Formal analysis, Writing, review and editing. \textbf{Jing Ying:} Supervision, Writing, review and editing. \textbf{Weidong Geng:} Supervision, Funding acquisition, Writing, review and editing.

\section*{Declaration of competing interest}

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{Acknowledgements}

The authors thank the developers of the open source libraries that the experiments build on.

"""
add(r"\end{document}", decl + r"\end{document}")

# 6. numbered references, as in the published AIJ papers
add(r"\bibliographystyle{elsarticle-harv}", r"\bibliographystyle{elsarticle-num}")

miss = 0
for a, b in E:
    if a not in s:
        print("MISS:", a[:70].replace("\n", " | "))
        miss += 1
    else:
        s = s.replace(a, b, 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("applied", len(E) - miss, "of", len(E))
