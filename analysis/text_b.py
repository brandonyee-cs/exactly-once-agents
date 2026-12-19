ABSTRACT = r"""
A language-model agent that changes an outside system has to survive a crash without repeating or dropping a side effect.
We kill a small agent runtime with SIGKILL thousands of times against seven checkpoint designs and compare what the runtime believes with a ledger kept by a service that never crashes.
With a scripted policy, in which a step takes a few milliseconds, a snapshot taken after every step duplicates the effect that was in flight in @@e1_D1_dup@@ percent of crashes at a service latency of 20 ms.
The share of a step spent between sending a request and saving state predicts that rate to within about @@win_meanerr@@ points on average, but only after we revised the window definitions with the kill outcomes in view. The one prediction made before the kills, at a held-out latency, came out low for all three designs.
Keys built from the content of a tool call are exact while the policy is a script.
With a greedy model they depend on a detail of inference that a restart changes. A running llama.cpp process builds its cache one token at a time, a restarted process builds it in one batch, and the two disagree enough that @@o_r0_rate@@ percent of free-text notes changed after a restart in one model on one engine.
A journal of the model's output was exact in every setting, and re-evaluating the generated tokens as a batch removed the change in regeneration.
"""


S1 = r"""
Agents that call tools change things outside themselves: they open tickets, send messages and move money.
When the process that runs such an agent dies partway through a step, the effect of that step may or may not have reached the outside system, and the agent's own records may or may not say so.
Framework documentation commonly tells developers to make tool calls safe to retry, and the argument against that advice is that a restored language model writes a slightly different request the second time, so the retry no longer matches the original \cite{acrfence}.
Four recent studies probe parts of this problem.
One injects faults at the service boundary and counts duplicate effects across nine recent models and three harnesses \cite{limbo}, and one proposes a shared log in which every action is written before it runs and shows recovery after a single killed worker \cite{logact}.
A third probes five agent workflow frameworks, including a real SIGKILL of three of them, against a formal resume contract \cite{khan2026}. A fourth injects ten classes of fault into a controlled agent runtime and compares recovery configurations against an oracle kept at the target \cite{xu2026}.
What we add is an outcome rate for each of seven checkpoint designs under kills drawn uniformly across a run. We also add a model that predicts those rates from the timing of a step and a measurement of what a restarted model regenerates inside the window that a kill leaves.

We ask three questions in order, and the first is where each of seven checkpoint designs duplicates or drops an effect when the runtime is killed.
The second is whether the rate at which that happens follows from the timing of a step.
The third is whether a restarted model regenerates the same tool call, since every design that identifies a call by its content depends on the answer.
Sections~\ref{sec:system} to~\ref{sec:window} answer the first two with a scripted policy, and Sections~\ref{sec:replay} and~\ref{sec:llm} answer the third with a language model on two tasks.
Section~\ref{sec:cost} prices the design that tolerated every fault we injected.
We contribute a kill-injection harness with a ledger kept outside the runtime and measured exposure windows for seven designs. We also contribute a model of those windows, which we tested at one held-out latency, and a finding that restart-time regeneration under greedy decoding depends on how the cache was built. A test isolates the cause on the open-ended task, and the cause is an instance of the batch-invariance problem described for inference engines \cite{he2025,vosti2026}.
"""

S2 = r"""
The agent is a work-order triage runtime that reads a queue of requests and, for each one, chooses a tool (open a ticket, notify, escalate or skip) and a short title.
Each choice becomes one call to an effect service, a separate process that is never killed and that stands in for any outside system.
The service commits a ledger row to SQLite with full synchronous writes, returns the stored result when it sees a key it has already committed, and sleeps for a latency drawn from a log-normal distribution with median $L$, half before the commit and half after.
Because the service does not know that its client died, a request that has been sent always lands, and this single fact sets the width of every window we measure below.

The runtime loops over steps, and each step builds a prompt from the request and all earlier steps, asks the policy for a call, sends the call, and then saves state in the way its design prescribes.
Table~\ref{tab:designs} lists the seven designs and what each does on restart, and two details of the setup matter for the results.
A SIGKILL does not discard data that a process has already written to the operating system, so a log entry counts as saved the moment the write returns and not when the following fsync returns.
The scripted policy maps a request to a call by hashing it, which makes it fully deterministic and lets us separate bugs in the effect layer from nondeterminism in a model.

\begin{table}[H]\centering\small
\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}p{3.6cm}>{\raggedright\arraybackslash}X@{}}
\toprule
 & Design & What is saved, and what restart does\\
\midrule
D0 & No checkpoint & Nothing; restart from step 0\\
D1 & End-of-step snapshot & Snapshot after each effect; restart regenerates the step that was in flight\\
D2a & Write-ahead log, at-least-once & Intent before the effect, commit after; restart resends an uncommitted intent\\
D2b & Write-ahead log, at-most-once & Same log; restart skips an uncommitted intent\\
D3h & Content-hash key & Snapshot as D1; key is a hash of run, tool and title; restart regenerates the step\\
D3s & Step-scoped key & Snapshot as D1; key is run and step number; restart regenerates the step\\
D4 & Journal of model output & Model output written before the effect; step-scoped key; restart replays the journal\\
\bottomrule
\end{tabularx}
\caption{The seven checkpoint designs. Keys are sent to the service, which returns the stored result for a key it has seen.}\label{tab:designs}
\end{table}

\fig{\begin{tikzpicture}[x=10mm,y=10mm,font=\small]
\node[box] (a) at (0,0) {decide};
\node[box,right=2mm of a] (b) {intent\\saved};
\node[box,right=2mm of b] (c) {request\\sent};
\node[box,right=2mm of c,minimum width=22mm] (d) {service commits\\and replies};
\node[box,right=2mm of d] (e) {state\\saved};
\draw[shock,line width=3pt] ($(b.south)+(0,-4mm)$) -- node[below=1mm,black,font=\footnotesize] {D2b loses} ($(c.south)+(0,-4mm)$);
\draw[base,line width=3pt] ($(c.south)+(0,-11mm)$) -- node[below=1mm,black,font=\footnotesize] {D1 and D2a duplicate} ($(e.south)+(0,-11mm)$);
\draw[ghost] (c.south) -- ++(0,-11mm);
\draw[ghost] (e.south) -- ++(0,-11mm);
\draw[ghost] (b.south) -- ++(0,-4mm);
\end{tikzpicture}}{One step of the runtime, left to right. A kill inside the red span loses the effect under the at-most-once log, because the intent is saved and the request has not left the process. A kill inside the blue span duplicates it under the snapshot and the at-least-once log, because the request has landed and the state has not yet been saved.}

After every trial a checker compares the ledger with the intended sequence of calls and with the runtime's own final record, and it reads the ledger only after the restarted process has exited and the service has finished every request that was already in flight (three median latencies plus 60 ms, then until the row count stops changing), because a request sent just before the kill commits after a delay.
A trial is exact when each step has one ledger row whose content matches the intended call and the runtime's record, duplicate when some step has two or more rows, lost when some step has none, and divergent when the ledger row differs from what the runtime believes it did.
A second SQL count of duplicate steps over the same ledger must agree with the checker on every trial, which guards the bucketing code and not the service, and a run without a kill must be exact for every design, which it was.
A first version of the campaign read the ledger immediately after the restarted process exited, which can miss a request that commits late. The settle step kept waiting beyond its first poll in @@settle_ext@@ of the @@settle_tot@@ killed trials of the rerun, and the first-read files are in \texttt{results/pre\_settle}; they are not paired with the rerun, because kill offsets depend on the calibration times that each campaign re-measures. The scripted uniform and targeted campaigns (E1, E2 and E8) were rerun, and the model-in-the-loop, live-model, pilot and recovery-time runs were not, because their in-flight window is short against a restart or a model step that takes seconds.
The injector has two modes, and the uniform mode sends SIGKILL at an offset drawn uniformly over the length of an uninterrupted run, restarts the runtime once, lets it finish and checks.
The targeted mode makes the runtime or the service kill the runtime at a named point in a named step, which gives the outcome conditional on where the kill lands; this is crash-point enumeration in the style of file-system testing \cite{alice}.
We exclude trials in which the kill landed before the first effect and left no trace, defined as no ledger row at the moment of death and no saved state, and we report their count and the effect of including them.
"""

S3 = r"""
Table~\ref{tab:e1} gives the outcome of the uniform kills at the operating point $L=20$\,ms, with @@e1_trials@@ trials over three latencies, of which @@e1_killed@@ ended in a kill, @@e1_prestart@@ of these were excluded because no ledger row and no saved state existed at the moment of death (a request already in flight still lands afterwards), and @@e1_analysed@@ are analysed.
Rows are designs, and cells are percentages of killed trials, each with a Wilson 95 percent interval (the score interval for a binomial proportion, which stays inside 0 to 100 at small counts).
The first fact is that no checkpoint at all duplicates in every trial, as expected, and the second is that the common designs fail most of the time they are hit.
The snapshot duplicates the in-flight effect in @@e1_D1_dup@@ percent of kills and the at-least-once log in @@e1_D2a_dup@@ percent.
The at-most-once log never duplicates and instead loses the effect in @@e1_D2b_lost@@ percent, which is the price of removing the duplicates.
Both key designs and the journal were exact in every kill, which with a scripted policy is a property of the service's unique key as much as of the design.
The exclusion is not neutral, because a request that has been sent still lands after its client dies. Of the excluded trials @@pre_dup@@ ended in a duplicate, and counting them lowers the snapshot's rate from @@pre_D1_L20_ex@@ to @@pre_D1_L20_in@@ percent at $L=20$\,ms and from @@pre_D1_L0_ex@@ to @@pre_D1_L0_in@@ percent at $L=0$.

\begin{table}[H]\centering\small
\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}p{4cm}rrrr@{}}
\toprule
 & Design & Kills & Exact & Duplicate & Lost\\
\midrule
@@table1@@
\bottomrule
\end{tabularx}
\caption{Outcome of uniform SIGKILLs with a scripted policy at $L=20$\,ms. Percent of killed trials with Wilson 95 percent intervals in parentheses; no trial was divergent.}\label{tab:e1}
\end{table}

The targeted kills in Figure~\ref{fig:heat} show where each design fails, and every cell is deterministic: all forty trials per cell gave the same outcome.
The snapshot and the at-least-once log are exposed from the moment the request is sent until the state is saved, which covers the sent, committed and acknowledged points.
The at-most-once log is exposed only at the point just after the intent is saved, and the keyed designs are not exposed anywhere.
Keys protect a scripted policy completely because the regenerated call is identical, so the service sees the same key twice and stores one row.

\fig{\begin{tikzpicture}[x=11mm,y=7mm]
@@fig_heat@@
\end{tikzpicture}}{Outcome of a kill at each named point (columns) for each design (rows), forty trials per cell at $L=20$\,ms. Green cells were exact, orange duplicated an effect and blue lost one.\label{fig:heat}}
"""

S4 = r"""
The uniform rates in Table~\ref{tab:e1} follow from the timing of a step.
Kill offsets are drawn uniformly over 95 percent of the median length of a calibration run, so the probability that it falls in a window is the length of the window divided by the length of the step.
For the snapshot and the at-least-once log the window runs from the moment the request has been written to the moment the state becomes visible. For the at-most-once log the window to lose an effect runs from the moment the intent becomes visible to the moment the request has been written.
We measured these intervals directly in $@@n_nokill@@$ uninterrupted steps in total over the three latencies and computed the predicted rates from them. We revised the window definitions after comparing the first rates with the kill outcomes, so only the held-out latency below is a prediction made before the kills.
The prediction divides the median window by the mean step; this mixes a median with a mean, and we state this because the held-out predictions below were made with it.

Figure~\ref{fig:window} sets the predicted rates beside the observed rates at all three latencies for the three designs that have a window, and the mean absolute error is @@win_meanerr@@ percentage points and the largest is @@win_maxerr@@ points. Of the nine, @@win_cover@@ predictions fall inside the Wilson interval of the observation.
The two largest misses are @@win_misses@@, @@win_miss_dir@@.
The mix of a median with a mean may explain the misses at the long latencies, because a latency with a long right tail has a mean above its median.
We therefore recomputed all predictions after the fact with the mean window over the mean step, which we label post hoc.
It is closer to the observed rate than the original prediction in @@ph_closer@@ of the nine comparisons, but at $L=0$ it over-predicts by up to @@ph_L0_over@@ points.
Over all nine comparisons its mean absolute error is @@ph_meanerr@@ points (largest @@ph_maxerr@@), against @@win_meanerr@@ points for the original prediction, and @@ph_cover@@ predictions fall inside the interval.
The offsets also reach past the last effect of a run, and a kill that lands after the final effect and ends in an exact outcome could not have duplicated or lost anything, so those kills dilute every observed rate. Dropping the @@il_dropped@@ exact kills in that tail gives a mean absolute error of @@il_meanerr@@ points for the original prediction with @@il_cover@@ predictions inside the interval, and the observed rate is above the prediction in @@il_pos@@ of 9 comparisons. Dropping every kill that left all 20 rows, whatever its outcome, gives @@il_alt_err@@ points with @@il_alt_cover@@ inside, so the cut is a sensitivity check and the filter cannot identify completion by itself. On the same kills the post hoc estimator has a mean absolute error of @@il_ph_err@@ points with @@il_ph_cover@@ predictions inside the interval and a largest over-prediction of @@il_L0_over@@ points at $L=0$; the estimator and the cut were both chosen after we had seen these outcomes, so this is not a test.
The same model explains why the rates climb with latency: a slow service holds the in-flight request for longer, and the predicted share of a step that falls inside the snapshot window grows from @@win_D1_L0@@ percent at $L=0$ to @@win_D1_L200@@ percent at $L=200$\,ms.

@@holdout_par@@

\fig{\begin{tikzpicture}
\begin{axis}[width=7.2cm,height=7.2cm,xlabel={predicted rate},ylabel={observed rate},xmin=0,xmax=1.02,ymin=0,ymax=1.02,
 axis lines=left,tick align=outside,legend style={at={(1.08,0.5)},anchor=west,draw=none,font=\footnotesize},legend cell align=left,
 xtick={0,.5,1},ytick={0,.5,1},tick label style={font=\footnotesize},label style={font=\small}]
\addplot[ghost,domain=0:1] {x};
@@fig_window@@
\legend{identity,D1 duplicate,D2a duplicate,D2b lost,held out at $L=60$}
\end{axis}
\end{tikzpicture}}{Observed against predicted rate for the three exposed designs at $L=0$, $20$ and $200$\,ms. Bars are Wilson 95 percent intervals on the observed rate; the diagonal is exact agreement. The open circles are the three predictions made before the kills at $L=60$\,ms.\label{fig:window}}
"""

S5 = r"""
Every design that identifies a call by its content depends on one assumption: that the restarted runtime regenerates the same call.
We test it on Qwen2.5-0.5B-Instruct with greedy decoding on CPU, in llama.cpp with 8-bit weights and in transformers with 32-bit floating point, on two tasks.
The first is the tool-call task of Section~\ref{sec:system}, in which a grammar forces the output into the form of a JSON call.
The second is an open task in which the model writes a one-sentence note for each request in its own words, with no grammar and up to 40 tokens, so that its output is free text and a regenerated note can differ at any word.
The prompts of one sequence share their history, so the 150 prompts per condition come from @@o_r0_sl@@ sequences and every interval below treats prompts as independent unless we say otherwise.

A reference run executes @@n_slices@@ sequences of nine steps in normal operation, where each step reuses the cache of the earlier steps and evaluates only the new tokens, about 40 per step.
From it we take the prompts of steps five to eight, record the output, and regenerate each prompt after a restart under the conditions of Table~\ref{tab:e3}.
The reference output is the one that a crashed runtime had already committed, so a difference between it and the regenerated output is exactly the case that breaks a content-hash key.
In the tool task, no restart condition that kept the weights and sampler fixed changed the call, as the upper part of Table~\ref{tab:e3} shows.
Cold caches, a fresh process, other thread counts, a smaller batch and a rebuilt warm cache all reproduced the call in every prompt on llama.cpp. The upper bounds are near @@r0_cp@@ percent per condition of 150 prompts, or about @@r0_cp38@@ percent when the @@n_slices@@ sequences that the prompts come from are counted as the units.
The first-token logits matched bit for bit except in one prompt of 150 on the 1.5-billion-parameter model with a smaller batch, and on transformers the logits differed only at the level of rounding, up to @@hf_maxabs@@, with no changed call.

{\small
\begin{longtable}{@{}l>{\raggedright\arraybackslash}p{4.4cm}rrrr@{}}
\caption{Regeneration after a restart against the reference output, tool-call task. Upper bounds are the upper ends of exact two-sided 95 percent (Clopper--Pearson) intervals, in percent. The last column counts prompts whose first-token logits were not bitwise equal to the reference.}\label{tab:e3}\\
\toprule
 & Restart condition & Prompts & Outputs changed & 95\% upper bound & Logits not equal\\
\midrule
\endfirsthead
\toprule
 & Restart condition & Prompts & Outputs changed & 95\% upper bound & Logits not equal\\
\midrule
\endhead
@@table_e3@@
\bottomrule
\end{longtable}}

The open task behaves differently, and the cause is not any of the conditions that Table~\ref{tab:e3} varies.
Figure~\ref{fig:open} gives the same restart conditions for free-text notes, with the count of changed notes beside each condition, and in every condition except the last the first-token logits differed from the reference in all of the prompts.
A cold restart changed the note in @@o_r0_k@@ of @@o_r0_n@@ prompts (@@o_r0_rate@@ percent), and the count was the same, @@o_r1_k@@, with two threads instead of three and with a batch of 32 instead of 512, and in a fresh process.
These three conditions changed the same notes, so they show that the regeneration is deterministic and are one measurement, not three; resampling whole sequences gives an interval of @@o_r0_clo@@ to @@o_r0_chi@@ percent for the cold restart, and notes changed in @@o_r0_slc@@ of the @@o_r0_sl@@ sequences.
Restarting on 4-bit weights changed @@o_q4_k@@ of @@o_q4_n@@ notes, which is the effect of changing the weights and not of restarting, and regenerating in transformers without a grammar changed @@o_x1_k@@ of @@o_x1_n@@, which compares two different engines and not a restart.
The notes that changed differed from the reference at a median of @@o_med_first@@ characters into the text, so the divergence is a flip of one token that the rest of the sentence then follows.
The result is not specific to the smaller model: with Qwen2.5-1.5B-Instruct a cold restart changed @@a15_kt@@ of @@a15_n@@ notes (@@a15_pct@@ percent; resampling sequences gives @@a15_clo@@ to @@a15_chi@@ percent), and the reference that evaluates generated tokens as a batch changed @@a15rp_kt@@ of @@a15rp_n@@.

\fig{\begin{tikzpicture}
\begin{axis}[width=9.2cm,height=6.2cm,xlabel={outputs changed after a restart (percent)},axis lines=left,tick align=outside,tick label style={font=\footnotesize},label style={font=\small},
 ytick={@@open_yt@@},yticklabels={@@open_yl@@},y tick label style={font=\footnotesize},xmin=0,xmax=100,ymin=0.4,ymax=@@open_ymax@@]
\addplot+[only marks,mark=*,mark size=2pt,color=NavyBlue,mark options={fill=NavyBlue},error bars/.cd,x dir=both,x explicit] coordinates {@@open_tool@@};
\addplot+[only marks,mark=*,mark size=2pt,color=BurntOrange,mark options={fill=BurntOrange},error bars/.cd,x dir=both,x explicit] coordinates {@@open_open@@};
\end{axis}
\end{tikzpicture}}{Share of regenerated outputs that differ from the reference, with Wilson 95 percent intervals. Blue is the tool-call task and orange the open task, and the counts are outputs changed out of prompts tested; the last row uses a reference that evaluates every generated token again as part of the next prompt. Changing threads, batch or process leaves the open-task rate at about a quarter; changing the weights raises it, and evaluating generated tokens as a batch in the reference removes it.\label{fig:open}}


The difference between the two tasks has a mechanism that we could test directly.
In llama.cpp the running process builds the cache for a generated token by evaluating that token alone, and a restarted process builds the cache for the whole prompt in one batch.
On 40 prompts per task, the last-token logits of the same prompt differed at their largest entry over the vocabulary by a median of @@dvp_tool_med@@ (largest @@dvp_tool_max@@) in the tool task and @@dvp_open_med@@ (largest @@dvp_open_max@@) in the open task when its last 40 prompt tokens were evaluated one at a time instead of in the batch. The best token changed in @@dvp_flips@@ of the single next-token choices, and the measurement has no control that repeats the same operation, and it uses prompt tokens as a stand-in for generated ones.
A gap of a few tenths of a logit is far above the rounding of the 32-bit path, so a single choice rarely flips. A note of 40 tokens makes 40 such choices, which is consistent with a quarter of the notes changing though we did not count flips per position.
In the tool task the next prompt evaluates the whole call again as a batch, so the running process and the restarted process agree.
We first suspected the grammar, and removing it left the result unchanged: @@ng_kc@@ of @@ng_n@@ calls changed and the median number of new tokens per step stayed at @@pf_ng@@, against @@pf_tool@@ with the grammar.
The prompt of the tool task ends with a label followed by a space, so that the first token of a call does not continue the prompt as the tokenizer would split it. Removing only that space with the grammar kept also changed nothing (@@gns_kc@@ of @@gns_n@@ calls, median @@pf_gns@@ new tokens).
Only when we removed the grammar and the space together did the call tokens get reused from the cache, with a median of @@pf_ngns@@ new tokens per step. Then @@ngns_kt@@ of @@ngns_n@@ texts changed after a cold restart (@@ngns_kc@@ as parsed calls) with the first-token logits unequal in @@ngns_mm@@ of them.
Either the grammar or the space is therefore enough to force the batch evaluation that protects the tool task, so its null is a property of that prompt and grammar and does not extend to tool calls in general.
The median number of new tokens evaluated per step shows the same thing, @@pf_tool@@ in the tool task, which is the request and the call, against @@pf_open@@ in the open task.
In the open task the generated tokens are the standard ones, the cache keeps them, and the running process carries one-token numerics forward that a restart does not reproduce.

The last row of Figure~\ref{fig:open} tests this explanation by changing only how the reference was built.
We capture the reference again, now discarding the generated tokens from the cache after each step so that they are evaluated as a batch inside the next prompt, and regenerate cold.
Then @@o_rp0_k@@ of @@o_rp0_n@@ notes changed, and the median number of new tokens per step rose to @@pf_rp@@, which shows that the generated tokens were evaluated again.
Making the running process behave like the restarted one removes the divergence. In this setup the change goes away when the generated tokens are evaluated as a batch, which is what the evaluation schedule would predict, but we ran no control that repeats the same operation on matched histories, and the prompt format at the join of two steps could also break the cache, so we do not claim that the schedule is the only cause.
The new reference has its own generated texts, so this is a comparison of two sets of prompts and not of one set under two cache paths.

On transformers in 32-bit floating point, the corresponding gap was of the order of $10^{-5}$ and the smallest margin between the two best tokens in a call was @@margin_min@@ logits (Figure~\ref{fig:margin}), so the effect needs the larger gap of the 8-bit path.

\fig{\begin{tikzpicture}
\begin{axis}[width=8.4cm,height=6cm,xmode=log,ymode=log,xlabel={largest first-token logit difference after restart},ylabel={smallest top-two gap in the call},
 axis lines=left,tick align=outside,tick label style={font=\footnotesize},label style={font=\small},xmin=3e-6,xmax=1e-3,ymin=1e-6,ymax=100]
\addplot[only marks,mark=*,mark size=1.2pt,real] coordinates {@@fig_margin@@};
\addplot[ghost,domain=3e-6:1e-3] {x};
\end{axis}
\end{tikzpicture}}{Noise against margin for transformers regenerations on CPU in the tool task, one point per prompt. The diagonal marks a first-token noise equal to the smallest margin anywhere in the call; it is descriptive and not a bound, since a change of at most $\varepsilon$ in each logit can close a gap of up to $2\varepsilon$ and noise at later tokens was not measured.\label{fig:margin}}

Two further changes to the restart also changed tool calls.
Restarting on 4-bit weights changed the call in @@q4_k@@ of @@q4_n@@ prompts (@@q4_rate@@ percent), and decoding with sampling at temperature 0.7 under a new seed changed it in @@s0_k@@ of @@s0_n@@ (@@s0_rate@@ percent).
"""

S6 = r"""
We now place the model in the runtime and kill it at the worst point, immediately after the service commits the effect and before the runtime learns of it.
Each trial replays the reference outputs up to the in-flight step, so that the original decision is the reference output, and then restarts the runtime cold so that the in-flight step is decided again by the model; only the restarted process runs the model.
The outcome of a content-hash trial is therefore the same event as a changed note in Table~\ref{tab:e3} and Figure~\ref{fig:open} passed through the key logic of each design. The trials add the consequence for each design and not independent evidence about regeneration, and the rows reuse the same prompts for every design.
Table~\ref{tab:e4} gives the outcome for four designs in four settings: the greedy tool-call policy, the same task with sampling at temperature 0.7 on restart, the open task with greedy decoding, and the open task with the reference that evaluates generated tokens as a batch.

\begin{table}[H]\centering\small
\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}Xrrrrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{Tool, greedy} & \multicolumn{2}{c}{Tool, sampling} & \multicolumn{2}{c}{Open, greedy} & \multicolumn{2}{c}{Open, batch cache}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
 & Design & Dup. & Div. & Dup. & Div. & Dup. & Div. & Dup. & Div.\\
\midrule
@@table_e4@@
\bottomrule
\end{tabularx}
\caption{Kill at the committed-but-unacknowledged point with the model deciding the in-flight step again. Cells are percent of killed trials (@@e4_ns@@ per design in the four settings, with fewer for the content-hash key in the open settings, @@e4_nh_o@@ and @@e4_nh_r@@, because trials with a key collision received no kill). Remaining trials were exact except for the key collisions described in the text. Dup. is duplicate and Div. is divergent.}\label{tab:e4}
\end{table}

With the tool-call policy and greedy decoding the result matches the scripted arm: the snapshot duplicates in every trial and the keyed and journaled designs are exact.
With sampling, and with free-text notes under greedy decoding, the content-hash key duplicates the effect in @@e4s_d3h_dup@@ and @@e4o_d3h_dup@@ percent of trials, which is close to the rate at which the regenerated output differs from the original in Table~\ref{tab:e3} and Figure~\ref{fig:open}.
The step-scoped key never duplicates, since the service answers the new request with the stored result. It leaves the runtime believing it executed the new call while the ledger holds the old one, and this happened in @@e4s_d3s_div@@ and @@e4o_d3s_div@@ percent of trials in the same two settings.
The journal was exact in all four settings because it does not ask the model again, and the content-hash key and the step-scoped key were exact among killed trials in the last setting because the restarted process then agrees with the reference.

Content-hash keys have a second weakness that does not need a crash and appears even when decoding is deterministic.
In @@e4o_coll@@ of the @@e4o_nh@@ content-hash trials on the open task, and in @@e4r_coll@@ of @@e4r_nh@@ with the batch-cache reference, the model wrote the same note at two different steps.
The two calls had the same key, the service stored one row for both, and the second effect was silently lost with no kill taking place. The open-task cases come from @@e4o_coll_sl@@ sequences, since the trials of a sequence share their history, and only a model that repeats itself can trigger them.
The step-scoped key and the journal use the step number and so cannot collide.
As a consistency check, 20 uniform kills per design with the llama.cpp policy at $L=200$\,ms landed inside a run in @@e5_landed@@ of 60 cases. A step in the captured runs takes about @@llm_step@@ seconds, the model predicts that @@e5_window@@ percent of it is exposed, and we saw @@e5_d1@@ for the snapshot and @@e5_other@@ for the keyed designs and the journal.
"""

S7 = r"""
Table~\ref{tab:cost} prices each design from uninterrupted steps at $L=0$ and from forty kills per design after step ten.
The persistence cost of a step is the time between receiving the reply and finishing the save, and it is a few milliseconds for every design and negligible against a model step of about @@llm_step@@ seconds on this machine.
The journal adds a file append and an fsync before the effect, which takes a median of @@dec_d4@@\,ms per step against @@dec_d1@@\,ms for the snapshot designs and is outside the save time in Table~\ref{tab:cost}, which starts at the service reply. At the end of a run its log holds about @@bytes_d4@@ bytes per step, against @@bytes_d1@@ for the final snapshot, which is rewritten whole at every step.
Recovery was equally cheap: the median time from the start of a restarted process, after its imports, to the first send attempt was at most @@rec_med@@ milliseconds for every design.

\begin{table}[H]\centering\small
\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}p{3.6cm}>{\raggedleft\arraybackslash}p{1.8cm}>{\raggedleft\arraybackslash}p{1.6cm}>{\raggedleft\arraybackslash}p{1.6cm}>{\raggedleft\arraybackslash}p{2.4cm}@{}}
\toprule
 & Design & Save median (ms) & Save p99 (ms) & End-of-run bytes per step & Restart to first send (ms)\\
\midrule
@@table_cost@@
\bottomrule
\end{tabularx}
\caption{Cost of each design at $L=0$ with a scripted policy. Save is the time from the service reply to the end of the persistence step.}\label{tab:cost}
\end{table}
"""

S8 = r"""
Durable execution engines make the same split between code that must replay and code that has effects: Temporal requires workflow code to be deterministic so that it can be replayed from a recorded history \cite{temporalwf}, and recommends that activities, which carry the side effects, be idempotent \cite{temporalact}.
In that setting the advice to make tool calls idempotent is the second half of a pair whose first half, recording what a nondeterministic step returned, is what our journal design does inside one process.
Faults injected at the service boundary measure how often hosted models duplicate effects while the runtime stays alive \cite{limbo}, and a conformance study of five agent frameworks reports that two of them re-execute recorded work after a real SIGKILL \cite{khan2026}.
A fault-injection study with an oracle kept at the target separates duplicate suppression from recovery, and it replays captured model responses, as our model-in-the-loop trials do \cite{xu2026}.
The semantic rollback argument, that a restored agent writes a different request, was shown with one proof of concept \cite{acrfence}, and a benchmark of settlement reliability makes the same point, that a re-run agent regenerates a fresh tool call so that ordinary idempotency defenses miss the duplicate \cite{rubicon2026}; here the argument becomes a rate with an interval under each restart condition.
The shared-log proposal writes every action before it runs and logs inference output so that replay is deterministic \cite{logact}, which is the idea of our journal design, and we measure what that choice buys against simpler designs.
Work on nondeterminism in inference studies numerical precision, batch composition and prefix reuse on accelerators \cite{yuan2025,he2025,fu2026}. A formal specification treats prefill, decode and cache reuse as sources of variation that should not change outputs \cite{vosti2026}. Our finding is an instance of that problem on a CPU path, and the consequence for crash recovery is what we add.
Greedy llama.cpp serving has been shown to diverge from its own earlier outputs when the server cache differs, on a multi-turn tool-use workload with Qwen2.5-7B in several quantization formats \cite{patodiya2026}, and our contribution is the consequence of that effect for crash recovery. A study of agent infrastructure injects a crash after an external effect and before the journal commit and isolates the effect of resource-side deduplication \cite{nexus2026}, and a counterfactual analysis of recorded agent runs finds that content-derived keys would also have matched required writes \cite{trofimov2026}.
The crash-point method follows file-system testing \cite{alice}.
"""

S9 = r"""
The uninterrupted timings were measured with four concurrent workers, fewer than the kill campaign used, so the windows at $L=0$ may be shorter than those the kills met and the predictions biased low. All timings come from one machine that was shared with other jobs, which inflates scheduler delay at the shortest latency and may widen the windows at $L=0$.
The study uses one family of instruction models, 0.5 and 1.5 billion parameters, on CPU, with a single reference capture per model. The decode-versus-batch gap we found is a property of one 8-bit kernel path in llama.cpp, so other engines, kernels and accelerators need their own measurement; batch-dependent kernels are known to change outputs there \cite{he2025,yuan2025}.
The effect service is local and single-writer, with a controlled latency, and the runtime has no concurrency, so none of the coordination failures of a distributed deployment appear here.
The decision margins in Figure~\ref{fig:margin} come from the tool task, whose outputs mostly copy the request; the open task has smaller margins and was not measured on transformers, and both models belong to one family, so another model family and another engine are untested.
The model-in-the-loop trials replay recorded outputs in the first process, so they do not run a live model through a kill. The exclusion of trials with a kill before any state existed is defined by the ledger at the moment of death, which differs slightly between designs.
The crash-point tests cover six ordering points, at the first, a middle and the last step in the unit test and at random steps of a 20-step run in the campaign, with a scripted policy, so it cannot show that a SIGKILL tolerates a missing fsync (the operating system keeps the written data), that the journal is needed (a deterministic policy lets the step key alone give the same result), or that a snapshot write is atomic. The model-in-the-loop trials are the only place where the journal matters, and the atomicity of the rename is argued and not tested.
The open-task kill trials use the first 25 of the 38 sequences of the capture, which is 100 of the 150 prompts, so their change rate is not the rate over all prompts.
The step-scoped key diverges here because the client discards the payload that the service returns for a repeated key; a client that adopted the committed payload would not diverge, and we did not test that variant.
The sampled-policy trials use a single temperature and one family of seeds, so the sampling rates in Section~\ref{sec:llm} describe that setting and not sampling in general.
"""

S10 = r"""
A runtime that saves state after each step is exposed from the moment a request is sent until the state is saved, and the exposed share of a step can be read off a timeline of that step.
Keys derived from content are safe only while the model repeats itself, which a greedy model on llama.cpp did for constrained tool calls and did not for free text, where the change disappeared once the generated tokens were evaluated as a batch.
A journal of the model's output removed both failures at a cost of a few milliseconds per step, including about @@dec_d4@@\,ms for the append and fsync before the effect. It is the only design in this study that combines replay of the logged call with a step key and so did not depend on the model repeating itself, although it still relies on the service to honor the step key.
"""

BIB = r"""
\bibitem{temporalwf} Temporal Technologies. Workflow Definition. docs.temporal.io/workflow-definition, accessed 16 December 2026.
\bibitem{temporalact} Temporal Technologies. Activity Definition. docs.temporal.io/activity-definition, accessed 16 December 2026.
\bibitem{acrfence} Y.~Zheng, Y.~Yang, W.~Zhang, A.~Quinn. ACRFence: Preventing Semantic Rollback Attacks in Agent Checkpoint-Restore. arXiv:2603.20625, 2026.
\bibitem{limbo} J.~Li. Where Does Exactly-Once Live? Model, Harness, and Tool-Contract Effects on Duplicate Side Effects in LLM Agents. arXiv:2609.29095, 2026.
\bibitem{logact} M.~Balakrishnan et al. LogAct: Enabling Agentic Reliability via Shared Logs. arXiv:2604.07988, 2026.
\bibitem{yuan2025} J.~Yuan et al. Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference. arXiv:2506.09501, 2025.
\bibitem{he2025} H.~He and Thinking Machines Lab. Defeating Nondeterminism in LLM Inference. Blog post, 10 September 2025, thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference.
\bibitem{fu2026} T.~Fu et al. Beyond Reproducibility: Token Probabilities Expose Large Language Model Nondeterminism. arXiv:2601.06118, 2026.
\bibitem{khan2026} S.~Khan. Resume Means Resume: A Machine-Checked Conformance Contract for Checkpoint, Interrupt, and Resume Semantics in Workflow Persistence Layers. arXiv:2608.03836, 2026.
\bibitem{xu2026} S.~Xu. Idempotency Is Not Recovery: A Fault-Injection Study of Language-Model Agent Tool Actions. arXiv:2611.23353, 2026.
\bibitem{vosti2026} J.~Qin, A.~Du, D.~Zhang, M.~Lentz, D.~Zhuo. Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference. arXiv:2609.38981, 2026.
\bibitem{rubicon2026} B.~Mohammadi, L.~H. Klein, A.~Arora, L.~Bindschaedler. When to Cross the Rubicon: Settlement Reliability for LLM Agent Tool Use. Zenodo, doi:10.5281/zenodo.23362959, 2026.
\bibitem{patodiya2026} A.~Patodiya. Same Request, Different Answer: Quantization Amplifies Cache-Induced Divergence in LLM Serving. arXiv:2609.04748, 2026.
\bibitem{nexus2026} C.~Chang, J.~Zhou. Nexus: An Execution Fabric for AI Agents Across Cloud, Edge, and Devices. arXiv:2610.05709, 2026.
\bibitem{trofimov2026} A.~Trofimov, B.~Novikov. Agent Recovery Gone Wrong: Measuring Harm Beyond Duplicate Calls. arXiv:2611.31554, 2026.
\bibitem{alice} T.~S. Pillai et al. All File Systems Are Not Created Equal: On the Complexity of Crafting Crash-Consistent Applications. OSDI, 2014.
"""
