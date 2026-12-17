# -*- coding: utf-8 -*-
"""Remap the old citation keys and replace Introduction and Related work."""
import io
import re

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
s = io.open(P, encoding="utf-8").read()

MAP = {
    "kaushik2020": "kaushik2019learning",
    "gardner2020": "gardner2020evaluating",
    "ribeiro2020": "ribeiro2020beyond",
    "geirhos2020": "geirhos2020shortcut",
    "cobbe2021gsm8k": "cobbe2021training",
    "mirzadeh2024gsmsymbolic": "mirzadeh2025gsm",
    "li2024gsmplus": "li2024gsm",
    "stojanovski2025reasoninggym": "stojanovski2026reasoning",
    "zeng2026rlve": "zeng2025rlve",
    "zeng2025cures": "zeng2026cures",
    "cohen2016": "cohen2016group",
    "bronstein2021": "bronstein2021geometric",
    "elesedy2021": "elesedy2021provably",
    "wang2023selfconsistency": "wang2022self",
    "chen2023universalsc": "chen2023universal",
    "shanmugam2021": "shanmugam2021better",
    "lightman2023verify": "lightman2024let",
    "killamsetty2021gradmatch": "killamsetty2021grad",
    "holm1979": "holm1979simple",
    "schuirmann1987": "schuirmann1987comparison",
}
for old, new in MAP.items():
    s = s.replace("{" + old + "}", "{" + new + "}")
    s = s.replace("{" + old + ",", "{" + new + ",")
    s = s.replace("," + old + "}", "," + new + "}")
    s = s.replace("," + old + ",", "," + new + ",")

INTRO = r"""\section{Introduction}

A policy that answers a constructive problem correctly has not necessarily learned the computation that produces the answer. Change one count of a counting problem, or one price of a recursive inventory problem, and a model that solved the original instance returns the old answer or an answer built from a partly updated computation. The response almost always changes, so the failure is not a refusal to answer differently, and the trace is fluent, so the failure is not a failure of language. What fails is one state of the trace whose update was missed, and every later state inherits the mistake. The failure is visible in the trace and it is not visible in the aggregate accuracy.

Data centric robustness edits the input and recomputes the label, from counterfactually augmented data \citep{kaushik2019learning} and contrast sets \citep{gardner2020evaluating} to behavioral suites \citep{ribeiro2020beyond} and the shortcut literature \citep{geirhos2020shortcut}. Minimal contrastive editing \citep{ross2021explaining}, counterfactuals of counterfactuals \citep{filandrianos2023counterfactuals} and graph based generation \citep{lymperopoulos2024optimal} carry the same instrument to text and images, and recent work makes an intervention executable \citep{vashishtha2026executable}, regularizes sensitivity along the trace \citep{akter2026counterfactual} or localizes agent failures by counterfactual replay \citep{li2026localizing,bonagiri2026causalflow}. These lines edit the input or diagnose a failure after the fact. None of them certifies the edited label with a solver and aligns the parent trace with the edited trace, so none of them states which state of the computation the edit moves and which state it leaves alone.

Procedural environments supply unlimited verified instances \citep{cobbe2021training,mirzadeh2025gsm,li2024gsm,stojanovski2026reasoning,liu2026synlogic,zeng2026logigen}, adaptive control selects difficulty online \citep{xu2026scaler,zeng2025rlve}, and gradient statistics order the curriculum \citep{zeng2026cures}. Process supervision scores intermediate steps \citep{lightman2024let,zhang2024evaluating,zhang2025groundedprm,pronesti2026beyond,gull2025engtrace,yuan2026verifiable} and recent variants condition the reward on the dependency structure of the computation \citep{chen2026dependency,liu2026rlpgr,zhu2026hpfa,lyu2025mitigating}. The failure state itself has become an object of study \citep{ma2026beyond}. What these lines do not do is separate, at a fixed budget, the states that an edit moves from the states that it must leave unchanged, and that separation is exactly what a pair of certified traces provides.

The budget is the second gap. Budget aware decoding and training allocate tokens per query \citep{li2026selfbudgeter,han2025token,wang2024reasoning,wen2026budgetthinker,alpay2026budgeted}, and data selection ranks examples by gradient, by role or by compute responsiveness \citep{killamsetty2021grad,killamsetty2022automata,yu2020gradient,zhu2026beyond,he2026beyond}. Published comparisons, however, usually match the number of sequences, while supervised tokens, solver calls and distinct roots are three different resources. With a fixed token budget the useful question is which views deserve the next unit of budget, not whether more views help.

The failure matters because a fluent trace hides it, so final answer accuracy never shows which state went wrong, and the edit rather than the problem is the unit that supervision has to reach. This paper builds the supervision from the relation that a certified pair makes available and answers both gaps with one construction, certified counterfactual trace supervision, which the paper refers to as CCT. A solver certifies every edit and aligns the parent trace with the edited trace, the alignment labels each state as changed or preserved, the pair enters an ordinary token objective, and the views of a root form one operator set whose projections are the pools that practice mixes. Every arm trains through the same loss at the same measured token count, so a comparison between pools is a comparison of supervision rather than of compute.

Our contributions are as follows. First, a formalization of budgeted counterfactual trace supervision in which a certified operator set over a root, its projections and the alignment define the supervision, and in which the natural, counterfactual and preservation risks are separate quantities over a token budget. Second, a construction that turns the formalization into data, with solver certified change, preserve and action operators, work first targets and a six family benchmark whose solvers agree with brute force enumeration. Third, a budget matched separation of the view types, where the mixed projection beats the canonical pool on the counterfactual, held-out, compositional and new family banks, where the symmetry projection comes close on the original families and falls back to canonical level where the dependency is deep, and where the mixed projection converts a larger token budget into accuracy while the canonical pool does not. Finally, an analysis of the label structure and of the risk decomposition under a stated scope, and a matched budget test of the dependency aware reweighting that rejects it, which is what allows the measured gain to belong to the pool rather than to the objective.

\section{Related work}

Counterfactual and contrast data. Minimal edits with recomputed labels are the classical instrument for sensitivity \citep{kaushik2019learning,gardner2020evaluating}, behavioral suites make the perturbations systematic \citep{ribeiro2020beyond}, and the shortcut literature explains why a model can fit a cue that survives an edit \citep{geirhos2020shortcut}. Text level generators extend the instrument with contrastive editing \citep{ross2021explaining}, back translation \citep{filandrianos2023counterfactuals} and graph based search \citep{lymperopoulos2024optimal}, and domain applications range from knowledge tracing \citep{cui2024interpretable} and few shot vision \citep{sun2023counterfactual} to relation extraction \citep{li2026counterfactual}. Executable counterfactuals \citep{vashishtha2026executable} come closest to the present setting, because the intervention is a program rather than a paraphrase. The present work adds three things to that line, an exact solver that certifies the new label, an aligned pair of traces and a state level label that separates changed from preserved states.

Sensitivity and failure attribution. Trace sensitive regularization \citep{akter2026counterfactual}, counterfactual replay for agent repair \citep{li2026localizing,bonagiri2026causalflow} and failure state analysis \citep{ma2026beyond} ask where a policy departs from the computation, and attribution methods for multi hop reasoning \citep{lyu2025mitigating} ask how an error propagates. These methods diagnose a single model. The present study turns the same question into a supervision unit at training time and measures the resulting change on held out edits.

Process supervision and verifiable rewards. Step level verification \citep{lightman2024let} scores intermediate states, symbolic checks score them with a program \citep{zhang2024evaluating}, and grounded, tree guided reward models score them against a reference trace \citep{zhang2025groundedprm,pronesti2026beyond}. Verifiable process rewards for agents \citep{yuan2026verifiable}, engineering traces \citep{gull2025engtrace} and verifier supervision \citep{huang2026beyond} extend the target beyond the final answer, and dependency aware rewards condition it on the computation graph \citep{chen2026dependency,liu2026rlpgr,zhu2026hpfa}. A reweighting restricted to the states that an intervention moves can be read as a solver supervised step objective, which is a sharper target than a uniform step score. The present study tests that target at a matched budget and reports the outcome rather than assuming it.

Symmetry and equivariance. Group actions give generalization guarantees for models that respect them \citep{cohen2016group,elesedy2021provably} and structured priors more broadly \citep{bronstein2021geometric}. Data augmentation and equivariant networks trade off differently as the group grows \citep{wang2022data}, symmetrization can be learned \citep{kim2023learning}, group actions support combinatorial generalization \citep{hwang2023maganet} and symmetry aware training helps automated planning \citep{fritzsche2026symmetry}. In the present setting a symmetry view is one operator class among several, its answer moves through a known inverse action rather than staying fixed, and the pool treats it as a transformation of the pair rather than as an augmentation of the input alone.

Procedural environments and adaptive training. Verified procedural data \citep{cobbe2021training,mirzadeh2025gsm,li2024gsm,stojanovski2026reasoning} and synthetic logic or agentic task generators \citep{liu2026synlogic,zeng2026logigen} supply instances with exact answers. Adaptive environment control \citep{xu2026scaler,zeng2025rlve} supplies the difficulty signal, curriculum construction from gradient statistics \citep{zeng2026cures} orders the examples, and reinforcement learning on verifiable rewards scales mathematical reasoning \citep{shao2024deepseekmath}. The present study keeps the environments and asks which view type supplies the supervision, so its selection control is the uniform pool of the same size rather than a stronger ranking rule.

Budgeted supervision and data selection. Budget aware reasoning allocates tokens per query at inference and at training \citep{li2026selfbudgeter,han2025token,wang2024reasoning,wen2026budgetthinker,alpay2026budgeted}, and budgeted trace structures change the shape of the computation \citep{alpay2026budgeted}. Data selection ranks examples by gradient matching \citep{killamsetty2021grad,killamsetty2022automata}, by multi task gradient surgery \citep{yu2020gradient}, by role specific signals at a token budget \citep{zhu2026beyond} and by compute responsiveness \citep{he2026beyond}. The present study matches the supervised token count exactly, reports the realized counts, and reads the scaling rows as what a pool makes of a budget.

Aggregation and composition. Self consistency aggregates samples \citep{wang2022self}, universal self consistency aggregates free form outputs \citep{chen2023universal}, and test time augmentation aggregates transformed views \citep{shanmugam2021better}. Compositional generalization is measured through abstract representations and algorithmic tasks \citep{ito2022compositional,ito2025quantifying,jain2026exploring}, and the geometry of rewriting versus reweighting has been analyzed for language models \citep{wang2026rewriting}. The present study aggregates over transformed views only as a separate inference experiment and keeps the training comparison at greedy decoding.

"""
i = s.find(r"\section{Introduction}")
j = s.find(r"\section{Method}")
assert i > 0 and j > i, "section markers"
s = s[:i] + INTRO + s[j:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("introduction and related work replaced")
