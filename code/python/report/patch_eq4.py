# -*- coding: utf-8 -*-
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
s = io.open(P, encoding="utf-8").read()

old = r"""\min_{\theta,q}\ \Rcf(\theta)\quad\text{subject to}\quad \Rnat(\theta)\le \Rnat(\theta_b)+\varepsilon,\quad \Rpre(\theta)\le \Rpre(\theta_b)+\varepsilon_0,\quad \mathrm{Cost}(q)\le \Btot,"""
new = r"""\begin{aligned}
\min_{\theta,q}\quad & \Rcf(\theta)\\
\text{subject to}\quad & \Rnat(\theta)\le \Rnat(\theta_b)+\varepsilon,\\
& \Rpre(\theta)\le \Rpre(\theta_b)+\varepsilon_0,\\
& \mathrm{Cost}(q)\le \Btot,
\end{aligned}"""

assert old in s, "eq not found"
s = s.replace(old, new, 1)
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("equation restructured")
