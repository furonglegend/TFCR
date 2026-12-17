# -*- coding: utf-8 -*-
"""Add the last citations, drop the last century ones, move the figures."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
BS = chr(92)
s = io.open(P, encoding="utf-8").read()

E = []


def add(a, b):
    E.append((a, b))


# 1. statistics: name the procedures without the old citations
add("is controlled by the Holm procedure " + BS + "citep{holm1979simple}",
    "is controlled by the Holm procedure")
add("at a preset two point margin " + BS + "citep{schuirmann1987comparison}",
    "at a preset two point margin, which is the two one sided test")

# 2. LoRA in the setup
add("a model whose training uses a low rank adapter",
    "a model whose training uses a low rank adapter " + BS + "citep{hu2021lora}")
add("The four key arms, canonical, symmetry, counterfactual and the mixed pool, are trained on seeds 17, 23 and 29",
    "Every arm trains a low rank adapter " + BS + "citep{hu2021lora} from the same frozen initialization and stops on the token count. The four key arms, canonical, symmetry, counterfactual and the mixed pool, are trained on seeds 17, 23 and 29")

# 3. preserve versus modify line in related work
add("In the present setting a symmetry view is one operator class among several, its answer moves through a known inverse action rather than staying fixed, and the pool treats it as a transformation of the pair rather than as an augmentation of the input alone.",
    "Editing studies separate what an intervention must preserve from what it may change, for attribute editing " + BS + "citep{yin2024benchmarking,kim2026camila}, for semantic augmentation " + BS + "citep{xun2025cleanerclip} and for context aware evaluation " + BS + "citep{kim2025preserve}, and the present construction makes the same distinction per state with a solver certificate rather than per input with a metric. In the present setting a symmetry view is one operator class among several, its answer moves through a known inverse action rather than staying fixed, and the pool treats it as a transformation of the pair rather than as an augmentation of the input alone.")

# 4. mixup and aggregation
add("and the geometry of rewriting versus reweighting has been analyzed for language models " + BS + "citep{wang2026rewriting}.",
    "the geometry of rewriting versus reweighting has been analyzed for language models " + BS + "citep{wang2026rewriting}, and interpolating between examples provably helps a decision boundary " + BS + "citep{oh2023provable}.")

# 5. retrospective reasoning line
add("and reinforcement learning on verifiable rewards scales mathematical reasoning " + BS + "citep{shao2024deepseekmath}.",
    "reinforcement learning on verifiable rewards scales mathematical reasoning " + BS + "citep{shao2024deepseekmath}, and retrospective step selection improves it further " + BS + "citep{liu2025safe}.")

# 6. the decomposition becomes a proposition with its proof in the appendix
old_dec = ("The decomposition\n" + BS + "begin{equation}\n" + BS + "Rcf=\\Pr(C\\cap U^{c})+\\Pr(C\\cap U\\cap C'^{c})+\\Pr(C^{c}\\cap C'^{c})\n" + BS + "label{eq:decomp}\n" + BS + "end{equation}\nseparates three populations")
new_dec = ("The decomposition of Proposition~" + BS + "ref{prop:decomp},\n" + BS + "begin{equation}\n" + BS + "Rcf=\\Pr(C\\cap U^{c})+\\Pr(C\\cap U\\cap C'^{c})+\\Pr(C^{c}\\cap C'^{c}),\n" + BS + "label{eq:decomp}\n" + BS + "end{equation}\nseparates three populations")
add(old_dec, new_dec)

miss = 0
for a, b in E:
    if a not in s:
        print("MISS:", a[:80].replace("\n", " "))
        miss += 1
    else:
        s = s.replace(a, b, 1)

# 7. proposition statement in the method, proof body in the appendix
prop = (BS + "begin{proposition}[Three populations]\n" + BS + "label{prop:decomp}\n"
        + "For a certified change edit the counterfactual risk splits into the probability of a wrong update from a correct parent, the probability that a correct parent does not transfer and the probability that the parent itself is wrong, as in " + BS + "eqref{eq:decomp}.\n"
        + BS + "end{proposition}\n\n")
anchor = "The decomposition of Proposition~" + BS + "ref{prop:decomp},"
if anchor in s:
    s = s.replace(anchor, prop + anchor, 1)
else:
    print("MISS anchor for proposition")

proof = (BS + "subsection{Proof of Proposition~" + BS + "ref{prop:decomp}}\n"
         + "The events " + "$C$" + " and " + "$U$" + " partition the edited instance into four cells. A wrong answer on the edited instance belongs to the cell in which the parent is correct and the edited answer is not, to the cell in which the parent is correct, the edited answer is correct and the transfer fails, or to the cell in which the parent is already wrong. The first cell is " + "$C" + BS + "cap U^{c}$" + ", the second is " + "$C" + BS + "cap U" + BS + "cap C'^{c}$" + " where " + "$C'$" + " is the event that the policy answers the edited instance correctly, and the third is " + "$C^{c}" + BS + "cap C'^{c}$" + ". The cells are disjoint and their union is the event of a wrong edited answer, so summing them gives " + BS + "eqref{eq:decomp}." + "\n\n")
marker = BS + "subsection{Proof of Theorem~" + BS + "ref{thm:prop}}"
if marker in s:
    s = s.replace(marker, proof + marker, 1)
else:
    print("MISS proof anchor")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("applied", len(E) - miss, "of", len(E))
