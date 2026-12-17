# -*- coding: utf-8 -*-
"""Split Related work into subsections and reword it."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
s = io.open(P, encoding="utf-8").read()

NEW = r"""\section{Related work}

\subsection{Counterfactual and contrast data}

Minimal edits with recomputed labels are the oldest instrument for measuring sensitivity \citep{kaushik2019learning,gardner2020evaluating}, behavioral suites turn the perturbations into a test plan \citep{ribeiro2020beyond}, and the shortcut literature explains why a model can fit a cue that survives such an edit \citep{geirhos2020shortcut}. Text level generators extend the instrument through contrastive editing \citep{ross2021explaining}, back translation of counterfactuals \citep{filandrianos2023counterfactuals} and graph based search \citep{lymperopoulos2024optimal}, while domain studies apply it to knowledge tracing \citep{cui2024interpretable}, few shot vision \citep{sun2023counterfactual} and relation extraction \citep{li2026counterfactual}. Executable counterfactuals \citep{vashishtha2026executable} come closest to the present setting, because there the intervention is a program rather than a paraphrase. The present work adds an exact solver that certifies the new label, an aligned pair of traces and a state level label that separates changed from preserved states.

\subsection{Sensitivity, failure attribution and repair}

A related line asks where a policy departs from the computation. Trace sensitive regularization \citep{akter2026counterfactual}, counterfactual replay for agent repair \citep{li2026localizing,bonagiri2026causalflow} and failure state analysis \citep{ma2026beyond} localize the departure after training, and attribution methods for multi hop reasoning \citep{lyu2025mitigating} describe how an error propagates. These methods diagnose a single model and leave the training signal untouched. The present study converts the same question into a supervision unit and measures the resulting change on held out edits.

\subsection{Process supervision and verifiable rewards}

Step level verification \citep{lightman2024let} scores intermediate states, symbolic checks score them with a program \citep{zhang2024evaluating}, and tree guided reward models score them against a reference trace \citep{zhang2025groundedprm,pronesti2026beyond}. Verifiable process rewards for agents \citep{yuan2026verifiable}, engineering traces \citep{gull2025engtrace} and verifier supervision \citep{huang2026beyond} push the target beyond the final answer, and dependency aware rewards condition it on the computation graph \citep{chen2026dependency,liu2026rlpgr,zhu2026hpfa}. A reweighting restricted to the states that an intervention moves is a sharper target than a uniform step score, and the present study tests that target at a matched budget instead of assuming it.

\subsection{Symmetry, equivariance and constrained editing}

Group actions carry generalization guarantees for models that respect them \citep{cohen2016group,elesedy2021provably} and structured priors follow more broadly \citep{bronstein2021geometric}. Augmentation and equivariant networks trade off differently as the group grows \citep{wang2022data}, symmetrization can be learned \citep{kim2023learning}, group actions support combinatorial generalization \citep{hwang2023maganet} and symmetry aware training helps automated planning \citep{fritzsche2026symmetry}. Editing studies add a constraint that an intervention must preserve, for attribute editing \citep{yin2024benchmarking,kim2026camila}, for semantic augmentation \citep{xun2025cleanerclip} and for context aware evaluation \citep{kim2025preserve}. The present construction states the same constraint per state with a solver certificate rather than per input with a metric, and it treats a symmetry view as a transformation of the pair rather than as an augmentation of the input alone.

\subsection{Procedural environments and adaptive training}

Verified procedural data \citep{cobbe2021training,mirzadeh2025gsm,li2024gsm,stojanovski2026reasoning} and synthetic logic or agentic generators \citep{liu2026synlogic,zeng2026logigen} supply instances with exact answers. Adaptive environment control \citep{xu2026scaler,zeng2025rlve} supplies the difficulty signal, curriculum construction from gradient statistics \citep{zeng2026cures} orders the examples, reinforcement learning on verifiable rewards scales mathematical reasoning \citep{shao2024deepseekmath}, and retrospective step selection improves it further \citep{liu2025safe}. The present study keeps the environments fixed and asks which view type supplies the supervision, so its selection control is the uniform pool of the same size rather than a stronger ranking rule.

\subsection{Budgeted supervision and data selection}

Budget aware reasoning allocates tokens per query at inference and at training \citep{li2026selfbudgeter,han2025token,wang2024reasoning,wen2026budgetthinker}, and budgeted trace structures change the shape of the computation rather than only its length \citep{alpay2026budgeted}. Data selection ranks examples by gradient matching \citep{killamsetty2021grad,killamsetty2022automata}, by multi task gradient surgery \citep{yu2020gradient}, by role specific signals at a token budget \citep{zhu2026beyond} and by compute responsiveness \citep{he2026beyond}. The present study matches the supervised token count, reports the realized counts, and reads the scaling rows as what a pool makes of a budget.

\subsection{Aggregation and compositional generalization}

Self consistency aggregates samples \citep{wang2022self}, universal self consistency aggregates free form outputs \citep{chen2023universal}, and test time augmentation aggregates transformed views \citep{shanmugam2021better}. Compositional generalization is measured through abstract representations and algorithmic tasks \citep{ito2022compositional,ito2025quantifying,jain2026exploring}, the geometry of rewriting versus reweighting has been analyzed for language models \citep{wang2026rewriting}, and interpolating between examples provably helps a decision boundary \citep{oh2023provable}. The present study uses aggregation over transformed views only as a separate inference experiment and keeps the training comparison at greedy decoding.

"""
i = s.find(r"\section{Related work}")
j = s.find(r"\section{Method}")
assert i > 0 and j > i
s = s[:i] + NEW + s[j:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("related work split into subsections")
