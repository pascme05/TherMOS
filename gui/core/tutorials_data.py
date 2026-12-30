#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        GUI
# File:         tutorials_data.py
# Date:         07.11.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Tutorials of the GUI (Help › Tutorials): at least one per operating mode, the board designer → PO workflow, the
studies (grid search, optimisation, feature selection) and the Foster/Cauer extensions (log-spaced data, training-only
fits, negative Rth, Zth matrix, flow-dependent Rth, flow and coolant temperature, RC coupling between the chips;
data from setup/tutorial/genFosterData.py). The numbers under 'look' come from runs of exactly these configurations
(07.11.2026, Foster/Cauer: 01.12.2026, two variables and RC coupling: 02.12.2026, Python version,
corrected numerics unless stated). Extra keys: 'page' (page the tutorial
opens: 'study' or a tool url), 'runMode' (operating mode of the config if 'mode' is not one), 'preset' (widget values
of that page).
"""

#######################################################################################################################
# Tutorials
#######################################################################################################################
TUTORIALS = [
    # ------------------------------------------
    # RC
    # ------------------------------------------
    dict(id='rc_basics', mode='RC', level='Beginner', minutes=10, base='tutorial_RC',
         title="Foster network of a transformer winding",
         story="A transformer winding (FE simulation) is heated with a loss step. You fit a Foster network with three "
               "RC pairs on operating point OP1 and test it on OP2.",
         goals=["read R_th and τ of a fitted Foster network", "see why an RC model is only valid at the operating "
                "point it was fitted on"],
         changes={},
         steps=["Load the tutorial and open *Theory*: the explorer shows how K pairs fit a known heat path.",
                "Open *Inputs*: training sheet OP1, test sheet OP2, input P_Sec, output T_Sec.",
                "*Run* the mode and open *Results*.",
                "Compare measured and predicted T_Sec and read the Foster table."],
         look="- Fitted network: R_th = 0.356 / 1.602 / 2.403 K/W, τ = 8.6 / 96 / 314 s (ΣR_th ≈ 4.36 K/W).\n"
              "- Test on OP2 (20 W): MAE **17.3 K**, MAX 22.7 K, FIT −63 %. The shape of the heating curve is "
              "right, but the predicted rise is 87 K instead of the measured 64 K.\n"
              "- Reason: the thermal resistance at OP2 is lower (≈ 3.2 K/W) than at OP1 — the RC model has no "
              "dependence on the operating point. With K = 1 the error is the same (MAE 17.4 K): the problem is "
              "the operating point, not the order.",
         exercise=["Set Setup › Data › Sheets › Training to OP2 and run again — how small does the error get?",
                   "Train on OP1 and OP2 together: which compromise does the fit find?"]),

    # ------------------------------------------
    # SS
    # ------------------------------------------
    dict(id='ss_order', mode='SS', level='Beginner', minutes=10, base='tutorial_SS',
         title="State-space model with three heat sources",
         story="The same transformer with three loss inputs (primary, secondary, core) and three temperatures. One "
               "MIMO state-space model describes self- and cross-heating.",
         goals=["choose the model order n", "read poles as time constants"],
         changes={},
         steps=["Open *Theory*: identify the 3-node chain and watch the singular-value gap.",
                "*Run* with the default order n = 2, then with n = 1 and n = 4 (Parameters: *Order of the model*)."],
         look="| n | MAE T_Pri / T_Sec / T_Cor (K) | FIT (%) | poles |z| |\n|---|---|---|---|\n"
              "| 1 | 9.88 / 9.36 / 0.74 | 35 / 16 / 79 | 0.9945 |\n"
              "| 2 | 1.86 / 0.92 / 2.87 | 87 / 86 / 32 | 0.9929, 0.9983 |\n"
              "| 4 | 0.60 / 0.55 / 3.68 | 96 / 95 / 9 | 0.927 … 0.9985 |\n\n"
              "One state cannot describe three temperatures; n = 4 fits the windings best, the core temperature "
              "(small, slow rise) is the hardest output. All poles lie just below 1: slow thermal modes "
              "(τ = −T_s/ln|z| ≈ 140–670 s).",
         exercise=["Run the grid search tutorial (study_grid) to see the error over n = 1 … 6.",
                   "Set *Fit method* to *Direct* under Parameters: what changes?"]),

    # ------------------------------------------
    # SF
    # ------------------------------------------
    dict(id='sf_nodes', mode='SF', level='Intermediate', minutes=10, base='startRth',
         title="Coupled heat sources and the R_th matrix",
         story="Four heat sources in a 2 × 2 arrangement on a common substrate (like the four switches of a full "
               "bridge), every source heated alone once (one profile per source). The SF mode fits a coupled "
               "Cauer network: one RC ladder per source plus coupling resistances between the sources.",
         goals=["interpret self- and cross-heating resistances", "see why a coupled network beats single-input "
                                                                 "models here"],
         changes={'Run.selSF': 2, 'Mdl.rc.K': 3},
         steps=["Open *Theory*: look at the full-bridge sketch and fit the explorer with single-chip steps and with "
                "full-bridge operation.", "*Run* the mode (fit ≈ 5 s).",
                "Open *Results*: R_th matrix, fitted ladders and couplings."],
         look="- R_th matrix: diagonal ≈ **6.10 K/W** (self-heating), neighbours **1.82 K/W**, diagonal partner "
              "**1.62 K/W** — a symmetric 2 × 2 arrangement.\n"
              "- Error on the test profile: **MAE ≈ 0.77 K**, MAX ≈ 1.7 K, FIT ≈ 89 % (K = 3 stages; K = 2: "
              "MAE 0.80 K).\n"
              "- For comparison on the same data: the nodal Foster method of the MATLAB version (sub-mode 1) "
              "MAE 4.93 K, MAX 40 K; the RC mode (one input) 23 K.",
         exercise=["Which source heats source 1 most, and by how much at 10 W?",
                   "Switch the sub-mode to *Nodal Foster* and compare the transient error (Trans column).",
                   "Reduce *Range of the fit* to 10: which parameters stop at their bounds (warning in the log)?"]),

    # ------------------------------------------
    # RC / SF: Foster and Cauer extensions
    # ------------------------------------------
    dict(id='rc_logtime', mode='RC', level='Intermediate', minutes=10, base='tutorial_RC_log',
         title="Zth over nine decades: log-spaced data and training-only fits",
         story="A transient thermal impedance measurement (like a T3ster curve) is sampled logarithmically from 1 µs "
               "to 1000 s: 20 points per decade, 182 samples in total. There is only this one curve — no "
               "validation or test profile. The synthetic data come from a known Foster network "
               "(R = 0.05 / 0.2 / 0.4 / 0.8 K/W, τ = 10 µs / 1 ms / 0.1 s / 100 s, see sheet 'truth').",
         goals=["fit data on its native (log-spaced) time grid instead of resampling it",
                "run with training data only (the result is a training fit)",
                "read the time-constant warnings of the robust Foster fit"],
         changes={},
         steps=["Open *Setup*: training sheet Zth_log, the testing and validation sheets are empty (shown as "
                "'(none)'), *Time grid* is *As measured* and *Number of RC pairs* is 4.",
                "*Run* the mode (≈ 3 s) and open *Results*: the time axis is logarithmic, the title says "
                "'training fit, no testing data'.",
                "Compare the fitted R and τ (Foster table) with the true values in the sheet 'truth'.",
                "Set *Time grid* to *Equal steps* and *Time step* to 0.01 s. Run again and compare."],
         look="| Time grid | samples | fitted τ (s) | fitted R (K/W) | RMSE (K) | time |\n|---|---|---|---|---|---|\n"
              "| native (2) | 182 | 1.0e-5, 1.0e-3, 0.100, 100.2 | 0.0501, 0.200, 0.400, 0.800 | 0.012 | 2.4 s |\n"
              "| resampled, Ts = 0.01 s | 100 001 | 1.7e-3, 0.100, 99.6, 6.7e5 | 0.251, 0.399, 0.797, 3.94 | 0.017 "
              "| 16 s |\n\n"
              "- On the native grid all four pairs are recovered to better than 0.2 % (noise 0.2 %).\n"
              "- Resampled to 10 ms, the two fast pairs (10 µs, 1 ms) are below the time step: they merge into one "
              "pair with R = 0.251 K/W (= 0.05 + 0.2) and the fit warns that τ = 1.7 ms is not resolved. The "
              "free 4th pair goes to τ = 6.7·10⁵ s (warning: longer than 3x the profile) — a sign that K = 3 "
              "is enough for this data.\n"
              "- The log-time weight (*Weight of the samples*) gives the same result on the native "
              "grid, because a log-spaced grid already has the same number of samples per decade.",
         runs=[dict(label="resampled to Ts = 0.01 s", changes={'Exp.gen.grid': 1, 'Exp.gen.Ts': 0.01})],
         exercise=["Set K = 3 on the native grid: which pair disappears, and how much does the RMSE grow?",
                   "Set Residual Weight = 0 (uniform) with the resampled data: does the fit of the ms range change?"]),
    dict(id='rc_negative', mode='RC', level='Advanced', minutes=10, base='tutorial_RC_neg',
         title="Negative Rth for cross-coupling impedances",
         story="Two chips share a substrate (coupled Cauer network). Only chip 1 is heated, and the temperature of "
               "chip 2 rises with a delay: Zth_21 starts flat and has an S-shape. A Foster network with positive "
               "resistances can only produce curves that rise immediately, while a pair (R, −R) with neighbouring "
               "time constants produces exactly such a delay.",
         goals=["fit a cross-coupling impedance with negative resistances", "know when negative Rth is allowed "
                "(fit of Zth) and when not (physical network, Cauer conversion)"],
         changes={},
         steps=["Open *Setup*: input Pv1, output T2 (the unheated chip), training sheet Zth_cross (log-spaced, "
                "training only).",
                "*Run* with *Negative resistances: Allowed* and 3 RC pairs, then with *Not allowed*.",
                "Open *Results* › model figure: the Foster table marks negative resistances."],
         look="| Negative Rth | fitted R (K/W) | fitted τ (s) | RMSE (K) | MAX (K) | FIT (%) |\n"
              "|---|---|---|---|---|---|\n"
              "| 0 (R ≥ 0) | 0, 0.158, 0.256 | 5.7e-4, 24.9, 234 | 0.053 | 0.12 | 96.6 |\n"
              "| 1 (signed) | **−0.667**, 0.800, 0.280 | 7.6, 9.2, 212 | **0.005** | 0.02 | 99.7 |\n\n"
              "- With R ≥ 0 the third pair is useless (R = 0, warning) — positive pairs cannot describe the delay.\n"
              "- With signed R the pair −0.667 / +0.800 K/W at 7.6 s / 9.2 s forms the delayed rise and the error "
              "drops by a factor of 10. Their sum (0.133 K/W) is the share of the coupling that arrives in the "
              "first minute.\n"
              "- The fit keeps the time constants at least a factor 1.2 apart, so two pairs cannot cancel each other "
              "(R, −R with almost equal τ) — the warning 'minimum spacing' tells you that the pair is used as a "
              "delay. The network is a pure fit: Cth = τ/R is not a capacitance.",
         runs=[dict(label="R ≥ 0", changes={'Mdl.rc.neg': 0})],
         exercise=["Fit the self-heating T1 instead (output T1, reference Tc1): does the fit still use negative R?",
                   "Use K = 2 with negative R: is a delay still possible?"]),
    dict(id='rc_matrix', mode='RC', level='Intermediate', minutes=10, base='tutorial_RC_mat',
         title="Zth matrix of three coupled heat sources",
         story="Three heat sources on a common heat sink are heated one at a time (sheets Mat-1 … Mat-3, 10 W each). "
               "The model is tested on a drive-cycle-like profile with all three sources active (Mat-mix). The "
               "data come from a coupled Cauer network whose steady-state Rth matrix is known: diagonal "
               "1.007 / 0.864 / 1.095 K/W, coupling 0.22 … 0.28 K/W.",
         goals=["model several losses and temperatures with Foster networks", "compare pairs (Pv_i → T_i) with the "
                "full matrix T_j = Σ_i Zth_ji * Pv_i"],
         changes={},
         steps=["Open *Setup*: inputs Pv1–Pv3, outputs T1–T3, references Tc1–Tc3.",
                "*Run* with *Assignment of losses: All to all*, then with *One to one*.",
                "Open *Results* › model figure: Zth_ji over log time and (pairs > 16) the steady-state Rth matrix."],
         look="| Channels | parameters | test MAE (K) | MAX (K) | FIT (%) | fit time |\n|---|---|---|---|---|---|\n"
              "| 1 (pairs) | 18 | 3.16 | 7.42 | 13.2 | 4 s |\n| 2 (matrix) | 54 | **0.10** | 0.50 | 96.6 | 47 s |\n\n"
              "- Pairs only see the self-heating: on the single-source sheets T1 rises in Mat-2 although Pv1 = 0, "
              "so the training RMSE is ≈ 2 K and the test error 3 K.\n"
              "- The matrix fit recovers the steady-state Rth matrix: T1 ← Pv1 = 1.005 K/W (true 1.007), "
              "T1 ← Pv2 = 0.265 (0.266), T1 ← Pv3 = 0.221 (0.220).\n"
              "- Cross-heating needs only two pairs (the fast pair gets R = 0, warning 'smaller K is sufficient'); "
              "its time constants (80 … 300 s) are much slower than those of the self-heating (0.3 … 120 s).",
         runs=[dict(label="pairs", changes={'Mdl.rc.mimo': 1})],
         exercise=["Compare with the coupled Cauer network (mode SF, sub-mode 2) on the same data.",
                   "Fit the matrix with K = 2: how much does the test error grow?"]),
    dict(id='rc_flow', mode='RC', level='Advanced', minutes=10, base='tutorial_RC_flow',
         title="Heat sink resistance that depends on the coolant flow",
         story="A power module is cooled by a liquid cold plate. The convective resistance between the heat sink and "
               "the coolant falls with the volume flow (forced convection, R ∝ V̇^-0.8), while the chip and the "
               "solder layers do not change. The training profiles are measured at 2, 4 and 8 l/min, and the test "
               "is at 6 l/min (an operating point that was not measured). True values: R = 0.1 / 0.3 / 0.2 K/W, "
               "τ = 2 / 30 / 300 s at 4 l/min, exponent b = −0.8 for pair 3.",
         goals=["let only one Rth of the network depend on an operating parameter",
                "read the fitted law R(x) = R0·(x/x0)^b"],
         changes={},
         steps=["Open *Setup*: dependence variable = Vdot (column of the data), sheets Flow-2/4/8 (training) and "
                "Flow-6 (test).",
                "Parameters: *Resistance depends on operation: On*, *Pairs that change*: 3 (the slowest pair), *Law of "
                "the change*: 2 (power).",
                "*Run*, then run again with *Resistance depends on operation: Off*.",
                "Open *Results* › model figure: R3 over the flow, grey = training range."],
         look="| Resistance | fitted law | test MAE (K) | MAX (K) | FIT (%) | training RMSE (K) |\n"
              "|---|---|---|---|---|---|\n"
              "| 0 (constant) | – | 0.75 | 1.59 | 77.0 | 1.05 |\n"
              "| 1 (pair 3, power) | R3 = 0.177·(V/4.67)^**−0.796** | **0.02** | 0.42 | 99.3 | 0.024 |\n\n"
              "- x0 = 4.67 l/min is the mean flow of the training data; at 4 l/min the law gives R3 = 0.200 K/W "
              "(true 0.2), and the exponent is −0.796 (true −0.8).\n"
              "- The capacitance of pair 3 stays constant (1506 Ws/K), so its time constant follows the flow too: "
              "τ3 = 267 s at 4.67 l/min, 300 s at 4 l/min.\n"
              "- A constant network averages the three flows and is wrong at every operating point (MAE 0.75 K).",
         runs=[dict(label="constant Rth", changes={'Mdl.rc.dep': 0})],
         exercise=["Set *Law of the change* to 1 (linear): how well does it extrapolate to 1.5 l/min?",
                   "Let pairs 2 and 3 depend on the flow (*Pairs that change*: 2;3): what exponent does pair 2 get?"]),
    dict(id='sf_flow', mode='SF', level='Advanced', minutes=10, base='tutorial_SF_flow',
         title="Coupled Cauer network with a time-varying coolant flow",
         story="Two chips on a common heat sink; the pump changes the volume flow every 5 minutes between 2 and "
               "8 l/min while the losses follow a load profile. In the coupled Cauer network only stage 3 of every "
               "source (heat sink to coolant) depends on the flow, R = R0·(V̇/x0)^b (true b = −0.8). The network "
               "is simulated exactly in every segment of constant flow.",
         goals=["use a dependent resistance in the Cauer network", "see the effect of an operating parameter that "
                "changes within a profile"],
         changes={},
         steps=["Open *Setup*: dependence variable Vdot, sheets FlowVar-1/2 (training) and FlowVar-3 (test).",
                "Parameters: *Resistance depends on operation: On*, *Stages that change*: last, *Law of the change*: 2.",
                "*Run* (≈ 15 s), then run again with *Resistance depends on operation: Off*.",
                "Open *Results* › model figure: Rth matrix at x0 and the stage-3 resistances over the flow."],
         look="| Resistance | b (source 1 / 2) | test MAE (K) | MAX (K) | FIT (%) |\n|---|---|---|---|---|\n"
              "| 0 (constant) | – | 1.01 | 4.15 | 71.0 |\n"
              "| 1 (stage 3, power) | **−0.812 / −0.786** | **0.02** | 0.11 | 99.5 |\n\n"
              "- The fitted exponents match the true −0.8; the stage-3 resistance is 0.30 K/W at 4 l/min "
              "(true 0.3) and drops to 0.17 K/W at 8 l/min.\n"
              "- Without the dependence the network cannot follow the flow steps: the error is largest in the "
              "transients (MAX 4.2 K).\n"
              "- The fit first finds the constant network and then the law (three start values of b); this makes it "
              "robust against a poor start.",
         runs=[dict(label="constant Rth", changes={'Mdl.sf.dep': 0})],
         exercise=["Set *Stages that change* to 2;3: is the dependence of stage 2 close to zero?",
                   "Train only on FlowVar-1 — does b stay at −0.8?"]),
    dict(id='sf_flowtc', mode='SF', level='Advanced', minutes=10, base='tutorial_SF_flowTc',
         title="Two operating parameters: coolant flow and coolant temperature",
         story="The same two chips on a liquid-cooled heat sink, but now the pump changes the flow every 5 minutes "
               "(2 … 8 l/min) and the chiller changes the coolant temperature every 7 minutes (25 / 40 / 55 °C), "
               "independently of each other. The heat-sink resistance (stage 3) follows both: the flow through the "
               "Reynolds number and the temperature through the coolant properties (warmer coolant = lower "
               "viscosity = better heat transfer). True law: R = R0·(V̇/4)^−0.8·(1 − 0.006·(T_c − 40)).",
         goals=["let one resistance depend on two measured operating parameters with one law each",
                "see why the two variables must change independently in the training data",
                "use the coolant temperature as reference and as dependence variable at the same time"],
         changes={},
         steps=["Open *Setup*: Dependence variables = Vdot and Tc1 (both are data columns), sheets FlowTc-1/2/3 "
                "(training) and FlowTc-4 (test). The references Tc1, Tc2 are the coolant temperature.",
                "Parameters: *Resistance depends on operation: On*, *Stages that change*: last, *Law of the change*: "
                "2;1 (power law of the flow, linear law of the temperature). *Start value: Reference channel* "
                "subtracts the coolant temperature, so the network models the rise above the coolant.",
                "*Run* (≈ 40 s), then the runs 'flow only' and 'constant Rth'.",
                "Open *Results* › model view: the stage-3 resistance over the flow, one curve per coolant "
                "temperature (dashed: 25 °C, solid: x0, dotted: 55 °C)."],
         look="| Dependence | fitted law (source 1 / 2) | test MAE (K) | MAX (K) | FIT (%) |\n"
              "|---|---|---|---|---|\n"
              "| none (constant) | – | 0.60 | 3.29 | 93.1 |\n"
              "| flow only (Vdot, law 2) | b = −0.814 / −0.817 | 0.12 | 0.40 | 98.7 |\n"
              "| flow and coolant temperature (Vdot;Tc1, law 2;1) | b₁ = **−0.800 / −0.802**, b₂ = **−0.0062 / "
              "−0.0062 1/K** | **0.02** | 0.13 | 99.8 |\n\n"
              "- The law is written around x0 = mean of the training data (4.78 l/min, 44.75 °C). The true "
              "−0.006 1/K around 40 °C is −0.006/(1 − 0.006·4.75) = −0.0062 1/K around 44.75 °C — the fit "
              "recovers both exponents.\n"
              "- With the flow alone the fit cannot explain the temperature steps: the error (0.12 K) is six "
              "times larger and appears at every coolant step.\n"
              "- The two variables were changed on different schedules (300 s and 420 s). If they always changed "
              "together, the fit could not separate b₁ and b₂ and would warn (correlated variables).\n"
              "- The temperature of the chip itself is not allowed as x: R(T) would need an iteration inside the "
              "fit. Measured coolant or reference temperatures need none, so the fit stays fast.",
         runs=[dict(label="flow only", changes={'Run.dep': 'Vdot', 'Mdl.sf.depLaw': '2'}),
               dict(label="constant Rth", changes={'Mdl.sf.dep': 0})],
         exercise=["Set *Law of the change* to 2;3 (quadratic in the temperature): is b₂ of the square term close to 0?",
                   "Train only on FlowTc-1: are the operating points still independent enough (look at the "
                   "warnings)?"]),
    dict(id='sf_rccpl', mode='SF', level='Advanced', minutes=10, base='tutorial_SF_cpl',
         title="Coupling through a mass: an RC chain between the chips",
         story="Two chips are connected through a thick copper bar that has a large heat capacity. Heat from chip 1 "
               "first warms up the bar and only then reaches chip 2, so the cross-heating starts late and rises "
               "slowly (S-shaped, time constant ≈ 2000 s). A plain coupling resistance cannot store heat: it "
               "passes every change on at the speed of the ladders. The RC section (*Connection of the parts: With delay*) "
               "puts a node with its own capacitance between the chips.",
         goals=["see when the coupling needs a capacitance", "compare resistance coupling, shared node and RC "
                "section", "read the fitted coupling: steady-state R_ij and capacitance C"],
         changes={},
         steps=["Open *Theory* › SF: the sketch of the three coupling types and the explorer of the cross-heating "
                "with and without the coupling mass.",
                "Open *Setup*: training sheets CplRC-1 (only chip 1 heated, 20 W for 1500 s, then off) and CplRC-2 "
                "(only chip 2), test CplRC-mix (both chips with load profiles).",
                "Parameters: *Connection of the parts: With delay*. *Run* (≈ 5 s): the fit starts from the network "
                "with resistance coupling and adds the coupling capacitances.",
                "Run 'resistance coupling' (type 0) and 'shared node' (type 1) and compare T1 in *Results*."],
         look="| Coupling type | Rth₁₂ (K/W, true 0.116) | test MAE T1 (K) | MAX T1 (K) | FIT T1 (%) |\n"
              "|---|---|---|---|---|\n"
              "| 0 resistance | 0.109 | 0.23 | 2.97 | 91.0 |\n"
              "| 1 shared node | 0.116 | **0.02** | 0.19 | 99.4 |\n"
              "| 2 RC section | 0.116 | **0.02** | 0.19 | 99.4 |\n\n"
              "- Only the cross-heating needs the mass: T2 is equally good with all types (MAE 0.02 K), T1 — "
              "heated by chip 2 through the bar — is wrong by up to 3 K with the resistance coupling when the load "
              "of chip 2 changes.\n"
              "- With two chips the shared node and the RC section are the same network (one node with C between "
              "the two), so types 1 and 2 give the same result. With three or more chips the shared node has M "
              "connections per stage, the RC section one node per pair.\n"
              "- The fitted R and C are not the true ones (stage 2: true 2 + 2 K/W and 2000 Ws/K): several "
              "networks give the same junction temperatures. Compare Rth and the curves, not single elements.\n"
              "- The data start from a steady state at the coolant temperature, so *Start value: Reference channel* "
              "(subtract the coolant) is used; subtracting the first noisy sample (= 2) would shift the whole "
              "profile by the noise of one sample.",
         runs=[dict(label="resistance coupling", changes={'Mdl.sf.cplTyp': 0}),
               dict(label="shared node", changes={'Mdl.sf.cplTyp': 1})],
         exercise=["Set *Start value of the temperature* to *Start of each record*: how much worse does the RC section get, and why?",
                   "Train only on CplRC-1 (chip 1 heated): can the coupling from chip 2 still be identified?"]),

    # ------------------------------------------
    # PO
    # ------------------------------------------
    dict(id='po_fem', mode='PO', level='Intermediate', minutes=10, base='tutorial_PO',
         title="POD-Galerkin model of a 2D field",
         story="2D temperature fields of a plate with three heat sources (MATLAB PDE). The POD modes are learnt from "
               "the snapshots and the heat equation is projected onto them.",
         goals=["relate the number of modes K to the error", "compare the pure Galerkin projection with the "
                "data-calibrated protocol"],
         changes={},
         steps=["Open *Theory*: energy, modes and the effect of the cooling term on a board.",
                "*Run* with K = 3 (protocol 5), then K = 8, then K = 3 with *Calculation of the reduced model: Projection*.",
                "Open *Results* and move the time slider of the field view."],
         look="| K | protocol | mean MAE over the nodes (K) | MAX (K) |\n|---|---|---|---|\n"
              "| 3 | 5 (calibrated) | 0.197 | 1.38 |\n| 8 | 5 | 0.025 | 0.73 |\n"
              "| 3 | 2 (pure Galerkin) | 0.895 | 2.45 |\n\n"
              "Three modes already capture 99.9999 % of the snapshot energy. Calibrating the reduced matrices with "
              "the data (protocol 5) reduces the error of the pure projection by a factor of 4.5. The training and "
              "the test data come from the same file (exp11) in this tutorial.",
         exercise=["Find the smallest K with MAE < 0.05 K.", "Which nodes have the largest error, and why?"]),
    dict(id='po_board', mode='PO', page='tools-board', level='Advanced', minutes=15, base='tutorial_PO',
         title="Design a board and train the PO model on it",
         story="You design a DBC board with an IGBT, a diode and a SiC MOSFET, simulate it, export the data and "
               "train the PO mode on the exported fields.",
         goals=["use the board designer", "export a data set and train a TherMOS model on it"],
         changes={},
         preset={'tl|board|name': 'tutorial'},
         steps=["The tutorial opens the board designer with the default layout (DBC Al₂O₃, liquid cold plate).",
                "Press *Simulate* (top view) and read the junction temperatures.",
                "Under *Export to TherMOS* keep the name 'tutorial', press *Export*, then *Load config "
                "'board_tutorial' in the GUI*.",
                "Open *PO* › *Run*, then *Results*."],
         look="- Board: T_j,max 64.9 °C, board steady-state maximum 63.4 °C at 104 W total loss; the board's own "
              "POD model (5 modes) reproduces the field with 0.07 K maximum error.\n"
              "- PO mode on the exported data: protocol 2 MAE **0.22 K**, FIT 84.9 %; protocol 5 MAE 0.15 K, FIT "
              "90.2 %.\n"
              "- KR mode on the same files (*Model of the config: Krylov reduction*, q = 4): MAE **0.09 K** with 12 states.\n"
              "- The PO pipeline is less accurate than the discrete projection of the board model (regridding, "
              "mean-centred modes, finite-difference gradients).",
         exercise=["Switch on vias under the chips on an FR4 6-layer board: how much lower is T_j?",
                   "Export the cross-section view and train PO on it."]),

    # ------------------------------------------
    # PS
    # ------------------------------------------
    dict(id='ps_3d', mode='PS', level='Advanced', minutes=10, base='start3D',
         title="3D POD state space of an FR4 board",
         story="3D FEM fields of an FR4 board: the model is trained at 5 W and tested at 10 W. PS identifies the "
               "dynamics of the POD coordinates from data.",
         goals=["train a 3D PS model", "check the extrapolation to a higher load"],
         changes={},
         steps=["Open *Theory*: identified modal dynamics vs. Galerkin on a board.",
                "*Run* (about 75 s) and open *Results*; choose z-slices in the field view."],
         look="- Captured energy 99.986 % with K = 3 modes.\n"
              "- Test at 10 W: mean MAE over the nodes **0.11 K** (worst node 0.55 K), MAX 2.65 K, FIT 96.9 % — the "
              "linear model scales to twice the training load.",
         exercise=["Increase the number of states (*Order of the model*): does the error drop?"]),

    # ------------------------------------------
    # KR
    # ------------------------------------------
    dict(id='kr_board', mode='KR', level='Intermediate', minutes=5, base='tutorial_KR',
         title="Krylov model of a board on a heat sink",
         story="A circuit board (60 mm × 40 mm) with three chips lies on a gap filler and an aluminium heat sink. The board designer "
               "wrote its thermal matrices into the data file. You reduce 1302 equations to 12 without any training temperature.",
         goals=["relate the number of moment blocks to the error", "see what the reduction needs: the matrices of the board"],
         changes={},
         runs=[dict(label="q = 1 (steady state only)", changes={'Mdl.kr.q': 1}), dict(label="q = 2", changes={'Mdl.kr.q': 2}),
               dict(label="q = 4 (tutorial)", changes={}), dict(label="q = 4, linear load", changes={'Mdl.kr.hold': 1})],
         steps=["Open *Theory*: move the chip and see the error over the number of blocks.",
                "*Run* the tutorial configuration, then load the other rows of the table.",
                "Open *Results*: temperature field, size and time constants of the model.",
                "Make your own board: Model designer › Bare chips on a layered board, then *Export* for the KR mode."],
         look="| run | states | typical error RMSE (K) | MAE (K) | MAX (K) |\n|---|---|---|---|---|\n"
              "| q = 1 | 3 | 1.69 | 1.25 | 10.6 |\n| q = 2 | 6 | 0.97 | 0.73 | 5.5 |\n"
              "| **q = 4** | 12 | **0.055** | 0.038 | 0.75 |\n| q = 4, linear load | 12 | 0.22 | 0.13 | 3.8 |\n\n"
              "The slowest time constant is 47 s; with q = 1 the model finds only 28 s. *Linear* is worse here, because the losses of "
              "the board designer jump between two samples. On the same data the PO and PS models with 3 patterns reach 2.1 K and "
              "1.8 K.",
         exercise=["How many blocks do you need for a largest error below 2 K?",
                   "Export the board with another cooling and use it only as test data. What does the log say?"]),

    # ------------------------------------------
    # ML
    # ------------------------------------------
    dict(id='ml_features', mode='ML', level='Beginner', minutes=10, base='tutorial_ML',
         title="Machine learning with rolled features",
         story="Electric motor measurements (Kaggle): predict the stator winding temperature from ambient, coolant, "
               "voltage and current. A static regression needs the history of the inputs as features.",
         goals=["see why static regression fails on thermal data", "use EWMA/EWMS features"],
         changes={'Run.featRoll': 1, 'Run.EWMA': [60, 600, 3000], 'Run.EWMS': [600]},
         steps=["Open *Theory*: linear regression with and without EWMA features.",
                "*Run* the regression tree (variant 2) with rolled features (EWMA 60/600/3000, EWMS 600 samples).",
                "Switch off Setup › Rolling features and run again; then choose Linear regression (variant 1)."],
         look="| model | features | MAE (K) | MAX (K) | FIT (%) |\n|---|---|---|---|---|\n"
              "| regression tree | raw | 9.76 | 48.6 | 48.8 |\n| regression tree | rolled | 6.21 | 19.6 | 66.7 |\n"
              "| linear regression | rolled | **5.67** | 15.0 | 71.2 |\n\n"
              "The rolled features carry the thermal history; with them a linear model beats the tree "
              "(test profile ID 62).",
         exercise=["Which span matters most? Remove one EWMA span at a time.",
                   "Run the feature selection tutorial (study_feat)."]),

    # ------------------------------------------
    # DL
    # ------------------------------------------
    dict(id='dl_window', mode='DL', level='Intermediate', minutes=25, base='tutorial_DL',
         title="CNN + LSTM on motor data (short training)",
         story="Four motor temperatures from a window of 600 samples of four inputs. The training is cut to "
               "3 epochs so that it runs in minutes on a CPU.",
         goals=["read the network architecture", "compare CNN and CNN + LSTM"],
         changes={'Mdl.dl.epoch': 3},
         steps=["Open *Theory*: the architecture diagram shows every layer with its output shape and parameters.",
                "*Run* the CNN + LSTM (variant 3), then the CNN (variant 1).",
                "Open *Results*: training history and the architecture of the trained network."],
         look="| network | MAE T_sw / T_st / T_so / T_rm (K) | FIT T_sw (%) | time |\n|---|---|---|---|\n"
              "| CNN (1) | 18.0 / 12.3 / 12.1 / 10.9 | 20 | 79 s |\n"
              "| CNN + LSTM (3) | 60.0 / 52.6 / 47.7 / 47.6 | −159 | 254 s |\n\n"
              "After 3 epochs the CNN is already usable, the CNN + LSTM is not: the LSTM needs many more epochs to "
              "learn the slow dynamics (test profile ID 60). Three epochs only show the workflow — the published "
              "results use 100 epochs (hours on a CPU).",
         exercise=["Increase the number of epochs to 20: how much does the error drop, and when does early stopping "
                   "end the training?", "Halve the window W: what happens to the slow temperatures?"]),

    # ------------------------------------------
    # PI
    # ------------------------------------------
    dict(id='pi_physics', mode='PI', level='Advanced', minutes=20, base='tutorial_PI',
         title="Physics-informed training: data loss and physics loss",
         story="An LSTM predicts the stator winding temperature T_sw of the motor data. The physics is a two-term "
               "Foster network fitted on the training sessions with the RC mode (R = 0.029, 0.009 K/W, τ = 187, "
               "1251 s), heated by the copper losses P = 3·R_s·I_s² (view *Physics*, loss source 3*Rs*x4**2 with "
               "the constant Rs = 0.0141 Ω) on top of the coolant temperature. The loss is α·L_data + β·L_phys; both "
               "parts are relative to ΔT, so β is dimensionless. 30 epochs with an adaptive learning rate (about "
               "1 min on a GPU, 10 min on a CPU).",
         goals=["understand the PINN loss and where α, β enter", "see why the physics must be fitted to the data",
                "balance the data and the physics loss with β"],
         changes={'Run.selPI': 2,
                  'Run.physPI': {'type': 'foster', 'src': ['3*Rs*x4**2'],
                                 'foster': [{'out': 1, 'src': 1, 'R': [0.028626181657719574, 0.00918259051226378],
                                             'tau': [187.22138958971937, 1250.6272288997054]}],
                                 'origin': 'RC mode fit (K = 2) on the training sessions'},
                  'Mdl.gen.dev': 1,
                  'Mdl.dl.epoch': 30,
                  'Mdl.dl.W': 1800,
                  'Mdl.dl.stride': 120,
                  'Mdl.dl.batch': 32,
                  'Mdl.dl.initLr': 0.002,
                  'Mdl.dl.lrAdapt': 1,
                  'Mdl.dl.lrDropPr': 3,
                  'Mdl.dl.lrDropFa': 0.5,
                  'Mdl.dl.valPat': 8,
                  'Mdl.dl.gradTh': 1,
                  'Mdl.dl.shu': 3,
                  'Mdl.pinn.phys': 1,
                  'Mdl.pinn.alpha': 1,
                  'Mdl.pinn.beta': 0.01,
                  'Mdl.pinn.gamma': 0,
                  'Mdl.pinn.warm': 0,
                  'Mdl.pinn.x0': 1,
                  'Mdl.pinn.pred': 1,
                  'Mdl.pinn.col': 0,
                  'Mdl.pinn.TrefSrc': 2,
                  'Mdl.pinn.Tref': 25,
                  'Mdl.pinn.node': 1,
                  'Mdl.pinn.const': 'Rs = 0.0141 [Ohm] stator resistance per phase'},
         runs=[dict(label="no physics weight (β = 0)", changes={'Mdl.pinn.beta': 0}),
               dict(label="fitted Foster, β = 0.01 (tutorial configuration)", changes={}),
               dict(label="fitted Foster, β = 0.1", changes={'Mdl.pinn.beta': 0.1}),
               dict(label="default single Foster term, β = 0.1", changes={'Mdl.pinn.beta': 0.1, 'Run.physPI': None})],
         steps=["Open *Physics*: the panel *How the parameters enter the PINN* shows the equations and the current "
                "value of every parameter; section 2 holds α, β, γ, the initial state and the prediction, section 3 "
                "the constant Rs.",
                "Physics › section 5 and 7: the Foster terms and their step response; section 8 simulates the "
                "physics alone on the training data (≈ 12 K RMSE — a usable but rough prior).",
                "*Run* the tutorial configuration (β = 0.01). *Settings of the tutorial* › *Load this run* loads "
                "the other rows of the table.",
                "Open *Results*: the convergence chart shows the losses and the learning rate, the chart *Data and "
                "physics loss* both loss terms per epoch."],
         look="| run | MAE T_sw (K) | RMSE (K) | MAX (K) | FIT (%) |\n|---|---|---|---|---|\n"
              "| β = 0 | 2.00 | 2.58 | 14.7 | 89.7 |\n"
              "| **fitted Foster, β = 0.01** | **1.66** | **2.32** | 16.4 | **90.7** |\n"
              "| fitted Foster, β = 0.1 | 2.55 | 3.61 | 25.9 | 85.6 |\n"
              "| default single Foster term, β = 0.1 | 6.78 | 8.61 | 29.7 | 65.6 |\n\n"
              "A small weight of a fitted physics lowers the mean error by 17 % and the RMSE by 10 %: the physics "
              "keeps the prediction plausible between the load situations of the training sessions. The largest "
              "single deviation stays at 15 … 16 K (a fast transient the two-term network cannot follow). A larger "
              "β pulls the prediction towards the rough two-term network (12 K RMSE on its own) and the gain is "
              "lost. A wrong physics — the default term of the workbook (R = 0.0265 K/W, τ = 551 s) heated by "
              "feature x1, the ambient temperature instead of a loss — makes the PINN more than three times worse "
              "than the network alone. The test profile is predicted in one pass from its measured initial "
              "temperature (in one pass, start temperature as input); the validation is computed the same way (best 3.5 K RMSE). The "
              "learning rate halves three times (0.002 → 0.00025) when the validation error stalls for 3 epochs. "
              "GPU runs differ by a few hundredths of a kelvin.",
         exercise=["Try β = 0.003 and 0.03: where is the best compromise?",
                   "Physics › section 6: fit the Foster network with K = 3 and run again.",
                   "Theory › *Example: variation of α, β, γ*: run the β sweep with 0 % and 50 % physics mismatch.",
                   "Add the constant k = 0.00393 [1/K] in section 3 and use the temperature-dependent copper "
                   "resistance: source 3*Rs*(1+k*(T-20))*x4**2."]),
    dict(id='pi_board', mode='PI', level='Advanced', minutes=15, base='tutorial_PI_board',
         title="Multi-output PINN with a Cauer network from the board designer",
         story="Three chips (IGBT T1, diode D1, SiC MOSFET M1) on an IMS board: the board designer simulated their "
               "junction temperatures (finite-volume model) for four random training profiles, one validation "
               "and one test profile (setup/tutorial/genBoardPINN.py, or *Export for the PI mode* in the board "
               "designer). The physics is the coupled Cauer network of the chips fitted to their step responses: "
               "6 nodes (two per chip), the junctions are measured, the second stages are hidden and only enter "
               "the physics loss. LSTM, 60 epochs, adaptive learning rate; about 25 s on a GPU.",
         goals=["train one PINN for several outputs", "use a Cauer network with hidden nodes as physics",
                "move a network between the board designer, SF/RC modes and the PI mode"],
         changes={'Run.selPI': 2,
                  'Mdl.gen.dev': 1,
                  'Mdl.dl.epoch': 60,
                  'Mdl.dl.W': 50,
                  'Mdl.dl.stride': 5,
                  'Mdl.dl.batch': 32,
                  'Mdl.dl.initLr': 0.002,
                  'Mdl.dl.lrAdapt': 1,
                  'Mdl.dl.lrDropPr': 4,
                  'Mdl.dl.lrDropFa': 0.5,
                  'Mdl.dl.valPat': 12,
                  'Mdl.dl.gradTh': 1,
                  'Mdl.dl.shu': 3,
                  'Mdl.pinn.phys': 2,
                  'Mdl.pinn.alpha': 1,
                  'Mdl.pinn.beta': 1,
                  'Mdl.pinn.gamma': 0,
                  'Mdl.pinn.warm': 2,
                  'Mdl.pinn.x0': 1,
                  'Mdl.pinn.pred': 1,
                  'Mdl.pinn.col': 3,
                  'Mdl.pinn.TrefSrc': 4,
                  'Mdl.pinn.Tref': 25,
                  'Mdl.pinn.node': 1,
                  'Mdl.pinn.const': ''},
         runs=[dict(label="β = 0 (data only)", changes={'Mdl.pinn.beta': 0, 'Mdl.pinn.col': 0}),
               dict(label="β = 0.1", changes={'Mdl.pinn.beta': 0.1, 'Mdl.pinn.col': 0}),
               dict(label="β = 1", changes={'Mdl.pinn.beta': 1, 'Mdl.pinn.col': 0}),
               dict(label="β = 1, col = 3 (tutorial configuration)", changes={})],
         steps=["Open *Physics*: settings (section 2), node and resistance tables, network diagram and step "
                "responses Z_th(t) (solid: self-heating, dotted: coupling between the chips).",
                "Section 6 › Convert Foster ↔ Cauer: convert to Foster and compare the step responses, then back.",
                "*Run* the tutorial configuration (β = 1, col = 3). *Settings of the tutorial* › *Load this run* "
                "loads the other rows of the table (col = 0, β = 0, β = 0.1).",
                "Open *Results*: convergence with the learning rate, junction temperatures of all three chips (a "
                "click on a legend entry hides the temperature and the error of that chip)."],
         look="| run | MAE T1 / D1 / M1 (K) | FIT T1 / D1 / M1 (%) | mean MAE (K) |\n|---|---|---|---|\n"
              "| β = 0 | 1.66 / 1.38 / 1.37 | 84.4 / 78.0 / 74.7 | 1.47 |\n"
              "| β = 0.1 | 1.13 / 0.90 / 1.28 | 89.2 / 84.4 / 76.2 | 1.10 |\n"
              "| β = 1 | 0.97 / 1.08 / 1.27 | 91.0 / 82.9 / 76.2 | 1.11 |\n"
              "| **β = 1, col = 3** | **0.65 / 0.92 / 0.88** | **93.2 / 85.1 / 82.9** | **0.82** |\n\n"
              "With only four 40-s training profiles the physics lowers the mean error by 25 % (β = 0.1 or 1): the "
              "Cauer network describes the simulated board well. The two coupled chips T1 and D1 gain most (their "
              "heating of each other is in the network); M1 sits apart and changes little. Evaluating the physics "
              "also on the inputs of the validation and test profiles (col = 3, their temperatures are not used) "
              "lowers the mean error by another quarter, to 44 % below the data-only network. The validation "
              "error printed in the log is computed like the test (best 0.91 K RMSE for the tutorial "
              "configuration); with the measured temperature at every window start it would be 0.44 K — the "
              "difference is the error that builds up over a profile. The learning rate drops from 0.002 to 0.001 "
              "after the validation error stalls for 4 epochs. GPU runs differ by a few hundredths of a kelvin.",
         exercise=["Reduce the training profiles to one sheet (Setup › trSheet = train1): how much does the physics "
                   "help now?", "Set the output of the hidden node of T1 to 1 in the node table: what changes?",
                   "Set lrAdapt = 0 (fixed steps every 4 epochs): compare the convergence chart."]),

    # ------------------------------------------
    # Model designer
    # ------------------------------------------
    dict(id='design_system', mode='Design', runMode='SF', page='designer', level='Beginner', minutes=10,
         base='tutorial_heatsink', design=('system', {}), title="A device in a housing without a measurement",
         story="A small aluminium box holds a board with one warm chip and two smaller ones. You calculate the temperatures, repair the "
               "design, and make data for a small model.",
         goals=["build a 3D model from a few values", "find the layer that stops the heat", "make training and test data"],
         changes={},
         steps=["The tutorial opens the Model designer with *Device in a housing*.",
                "Open the results. The chip U1 is above its limit of 105 °C.",
                "Look at the heat path. The board and the air inside stop most of the heat.",
                "Go back to the inputs and join the warm parts and the lid with gap filler.",
                "Open *Reference data*, make the curves, and open a model with them."],
         look="| design | U1 (°C) | U2 (°C) | U3 (°C) |\n|---|---|---|---|\n"
              "| first design | 109.3 | 109.2 | 102.3 |\n| gap filler to the lid | 93.3 | 96.2 | 91.2 |\n| h = 25 W/m²K around the housing | 97.1 | 97.0 | 90.1 |\n\n"
              "The limit is 105 °C. On the way from U1 to the air, 24 K arise in the board, 21 K at the housing surface and 18 K in the air "
              "inside. Gap filler opens a second way through the lid.",
         exercise=["Use a plastic housing instead of aluminium. How much warmer does U1 get?",
                   "Raise the heat transfer coefficient around the housing from 8 to 25 W/m²K, as with a weak fan. Does it help more than gap filler?",
                   "Choose *Constant temperature* with 50 °C around the housing. How much does the housing surface matter?"]),
    dict(id='design_study', mode='Design', runMode='SF', page='study', level='Beginner', minutes=5, base='tutorial_heatsink',
         title="How detailed must a model of a heat sink be?",
         story="The data come from the Model designer: a heat sink with two devices of 12 W and 8 W and a sensor noise of 0.2 K. The study finds "
               "the smallest coupled network that is good enough.",
         goals=["read the error over the detail of a model", "see where more detail only follows the noise"], changes={},
         preset={'study|q': 'detail', 'st|mode': 'SF', 'st|kind': 'grid', 'st|metric': 'MAE', 'st|val': True, 'st|gk': ['Mdl.rc.K'],
                 'st|gv|Mdl.rc.K': '1:4'},
         steps=["Load the tutorial. The page has the data and the model already.", "Start the study (about half a minute).",
                "Read the smallest value below the accepted error of 3 %."],
         look="Average error on the validation data:\n\n| RC pairs | 1 | 2 | 3 | 4 |\n|---|---|---|---|---|\n"
              "| error (K) | 1.01 | **0.26** | 0.25 | 0.25 |\n\n"
              "Two RC pairs are enough. The rest of the error is the noise of the sensor, which no model can follow.",
         exercise=["Simple view: ask *How large may the time step be?* A step of 10 s is still good enough.",
                   "Simple view: ask *How long must I measure?* 10 % of the record are enough here."]),

    # ------------------------------------------
    # Studies
    # ------------------------------------------
    dict(id='study_grid', mode='Study', runMode='SS', page='study', level='Intermediate', minutes=10,
         base='tutorial_SS', title="Grid search: the order of the state-space model",
         story="Instead of trying orders by hand, the Study page runs the SS mode for n = 1 … 6 and plots the error "
               "on the validation sheet.",
         goals=["run a grid search", "pick the order from the error curve"],
         changes={},
         preset={'st|mode': 'SS', 'st|kind': 'grid', 'st|metric': 'MAE', 'st|val': True, 'st|gk': ['Mdl.ss.K'],
                 'st|gv|Mdl.ss.K': '1:6'},
         steps=["The tutorial opens the Study page with SS, grid search and *Order of the model* 1:6.",
                "Press *Start study* (about 1.5 min).", "Read the chart and press *Load best into the config*."],
         look="MAE on the validation sheet OP2 (mean of the three outputs):\n\n"
              "| n | 1 | 2 | 3 | 4 | 5 | 6 |\n|---|---|---|---|---|---|---|\n"
              "| MAE (K) | 6.66 | 1.88 | 1.22 | 1.61 | 1.32 | **1.05** |\n"
              "| time (s) | 1.6 | 1.6 | 3.1 | 16 | 13 | 44 |\n\n"
              "The big step is from n = 1 to 3; beyond that the error scatters (the identification is not monotone "
              "in n) while the time grows. n = 3 is a good compromise. Note: in this config the validation sheet "
              "is also the test sheet.",
         exercise=["Add *Fit method* (1, 2) as a second setting. The chart becomes a heat map."]),
    dict(id='study_opti', mode='Study', runMode='ML', page='study', level='Intermediate', minutes=10,
         base='tutorial_ML', title="Optimisation of a regression tree",
         story="The minimum leaf size and the minimum split size of the regression tree are tuned with the built-in "
               "optimiser (random search, then local search) on the validation profiles.",
         goals=["define a search space with bounds and log scale", "use the validation data as objective"],
         changes={},
         preset={'st|mode': 'ML', 'st|kind': 'opti', 'st|metric': 'MAE', 'st|val': True, 'st|meth': 'built-in',
                 'st|budget': 12, 'st|ok': ['Mdl.dt.leaf', 'Mdl.dt.split'],
                 'st|lo|Mdl.dt.leaf': 1.0, 'st|hi|Mdl.dt.leaf': 200.0, 'st|log|Mdl.dt.leaf': True,
                 'st|lo|Mdl.dt.split': 2.0, 'st|hi|Mdl.dt.split': 400.0, 'st|log|Mdl.dt.split': True},
         steps=["The tutorial opens the Study page with ML, optimisation, leaf 1–200 and split 2–400 (log), budget 12.",
                "Press *Start study*.", "Compare the best setting with the default (leaf 10, split 50)."],
         look="Objective MAE on the validation profiles (IDs 10, 48, 63):\n\n"
              "- Default (leaf 10, split 50): 12.43 K.\n"
              "- Best of 12 runs: **leaf 200, split 80 → 11.71 K** (found in the local-search phase, run 8; "
              "the random phase was best at leaf 95, split 80 with 11.91 K).\n"
              "- Loaded into the config and run on the test profile (ID 62): MAE 8.15 K, FIT 52.8 % "
              "vs. 9.76 K, 48.8 % with the default.\n\n"
              "Large leaves smooth the tree; the optimum lies at the upper bound — widen the bound to 1000.",
         exercise=["Install Optuna and repeat with the TPE method.", "Optimise with rolled features switched on."]),
    dict(id='study_feat', mode='Study', runMode='ML', page='study', level='Beginner', minutes=5,
         base='tutorial_ML', title="Forward feature selection",
         story="Which of the four motor signals does the regression tree need? The forward selection adds one "
               "channel at a time (as setup/opti/opti_DL_Feat does by hand).",
         goals=["run a feature selection", "interpret the selected channels"],
         changes={},
         preset={'st|mode': 'ML', 'st|kind': 'feat', 'st|metric': 'MAE', 'st|val': True, 'st|fbudget': 10},
         steps=["The tutorial opens the Study page with ML and feature selection over Ta, Tc, Us, Is.",
                "Press *Start study* (about 30 s)."],
         look="MAE on the validation profiles (IDs 10, 48, 63), regression tree:\n\n"
              "- Round 1: Ta 17.2 K, Tc 17.8 K, Is 20.8 K, Us 21.0 K → **Ta**.\n"
              "- Round 2: Ta + Is **14.97 K**, Ta + Tc 16.99 K, Ta + Us 17.79 K → **Ta, Is**.\n\n"
              "Ambient temperature and current (copper losses ∝ I²) carry most of the information; the voltage "
              "adds little.",
         exercise=["Repeat with rolled features switched on — do the selected channels change?"]),
]
