#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         terms.py
# Date:         29.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Word list of the GUI in Simplified Technical English (STE). One place holds every name and every explanation:

    PARAMS      'Section.category.variable' -> (name, explanation, {value: (word, meaning)})
    TERMS       label of an input or key figure on the tools, theory and study pages -> explanation
    UNITS       units of the config workbook -> units of the GUI

Rules for the texts (src/tests/test_terms.py checks them):
    - one idea per sentence, at most 20 words, active voice, one word for one thing
    - say what it is, the usual range, and what a larger value does
    - options are words; the number of the setup file stands only in the question mark
"""

#######################################################################################################################
# Units
#######################################################################################################################
UNITS = {'sec': 's', 'Ohm': 'Ω'}

#######################################################################################################################
# Parameters of the config workbook
#######################################################################################################################
_OLD = " **Not used by the Python version.** Only the MATLAB version reads it."
_LAW = {1: ("linear", "R = R₀·(1 + b·(x − x₀))"), 2: ("power", "R = R₀·(x/x₀)^b, for example for a flow"),
        3: ("quadratic", "R = R₀·(1 + b₁·(x − x₀) + b₂·(x − x₀)²)")}
_LAWS = "\n\n" + "  \n".join(f"- {k}: {a}, {b}" for k, (a, b) in _LAW.items())
_NORM = {1: ("Off", "keeps the physical units"), 2: ("0 to 1", "divides by the largest value"),
         3: ("Min to max", "maps the smallest value to 0 and the largest to 1"),
         4: ("Mean and spread", "subtracts the mean and divides by the standard deviation")}
PARAMS = {
    # ==================================================================================================================
    # Exp: experiment
    # ==================================================================================================================
    'Exp.gen.init': (
        "Start value of the temperature",
        "Temperature that the toolkit subtracts before the training. It adds the same value again after the prediction. "
        "Use *Start of each record* for heating curves from one start temperature. Use *Reference channel* if the coolant "
        "temperature changes.",
        {1: ("Keep", "the model learns the absolute temperature"),
         2: ("Start of each record", "the model learns the temperature rise"),
         3: ("Reference channel", "the model learns the rise above the coolant (Setup › References)")}),
    'Exp.gen.samp': (
        "Resampling method",
        "How the toolkit finds values between two samples. Use *Hold* for losses that change in steps. Use *Linear* for "
        "measured temperatures.",
        {1: ("Hold", "keeps the last value until the next sample"), 2: ("Linear", "draws a straight line"),
         3: ("Spline", "draws a smooth curve")}),
    'Exp.gen.Ts': (
        "Time step",
        "Time between two samples in the calculation. The toolkit resamples all records to this step. Usual: 0.1 to 1 s for "
        "power modules, 1 to 10 s for heat sinks and motors. A larger step is faster, but it hides fast changes of the chip.",
        {}),
    'Exp.gen.dx': ("Grid step x", "Distance of two grid points in x." + _OLD, {}),
    'Exp.gen.dy': ("Grid step y", "Distance of two grid points in y." + _OLD, {}),
    'Exp.gen.dz': ("Grid step z", "Distance of two grid points in z." + _OLD, {}),
    'Exp.gen.pad': (
        "Samples before the start",
        "Number of samples that the toolkit adds before each record. The losses are zero there. The temperatures keep their "
        "first value. Usual: 0 (off). More samples give the model a steady start.", {}),
    'Exp.gen.grid': (
        "Time grid",
        "Time points for the calculation. Use *As measured* for step responses with log-spaced times. Only the RC and SF "
        "models can use the measured time points.",
        {1: ("Equal steps", "resamples the data to the time step"), 2: ("As measured", "keeps the time points of the file")}),
    # ==================================================================================================================
    # Dat: data
    # ==================================================================================================================
    'Dat.gen.dOut': (
        "Dimension of the model",
        "Part of the data that the model uses. The PO, PS and KR models need the full field. All other models need signals over "
        "time. The toolkit cannot cut a plane out of a 3D field.",
        {1: ("1D signal", "one point of the field, or the measured channels"), 2: ("2D field", "all points of a plane"),
         3: ("3D field", "all points of a body")}),
    'Dat.gen.cut': ("Cut axis", "Axis of the cut from 3D to 2D." + _OLD,
                    {1: ("x", "plane y-z"), 2: ("y", "plane x-z"), 3: ("z", "plane x-y")}),
    'Dat.gen.cutVal': ("Cut position", "Position of the cut from 3D to 2D." + _OLD, {}),
    'Dat.gen.inpX': (
        "Heat source x",
        "x position of the point where the toolkit reads the heat source. It starts at the left edge of the part. The field "
        "plots mark this point.", {}),
    'Dat.gen.inpY': ("Heat source y", "y position of the point where the toolkit reads the heat source.", {}),
    'Dat.gen.inpZ': ("Heat source z", "z position of the point where the toolkit reads the heat source. The field plots show "
                                      "the layer at this height.", {}),
    'Dat.gen.outX': ("Probe x", "x position of the point where the toolkit reads the temperature. It uses the nearest grid "
                                "point.", {}),
    'Dat.gen.outY': ("Probe y", "y position of the point where the toolkit reads the temperature.", {}),
    'Dat.gen.outZ': ("Probe z", "z position of the point where the toolkit reads the temperature.", {}),
    # ==================================================================================================================
    # Mdl: general
    # ==================================================================================================================
    'Mdl.gen.err': (
        "Limit of the loss iteration",
        "The toolkit repeats the prediction with corrected losses. It stops when the mean change is below this value in K. "
        "Usual: 0.001 K. A larger value is faster and less accurate.", {}),
    'Mdl.gen.eps': (
        "Tolerance of the fit",
        "Smallest change that the fit still follows. Usual: 1e-12. A larger value stops the fit earlier.", {}),
    'Mdl.gen.sol': (
        "Solver of the equations", "Method for the differential equations. The Python version uses the exact solution." + _OLD,
        {1: ("ode45", "for smooth problems"), 2: ("ode15", "for stiff problems"), 3: ("Runge-Kutta 6", "fixed step"),
         4: ("Euler forward", "explicit"), 5: ("Euler backward", "implicit"), 6: ("Trapezoidal rule", "implicit")}),
    'Mdl.gen.iterMax': (
        "Largest number of fit steps",
        "The fit stops after this number of steps. Usual: 100 to 10000. A larger value helps only if the log says that the "
        "fit did not converge.", {}),
    'Mdl.gen.nSub': (
        "Largest number of loss iterations",
        "The toolkit corrects the losses with the new temperature this many times at most. Usual: 20.", {}),
    'Mdl.gen.opt': (
        "Search for the best settings",
        "RC and SS try all orders up to *Largest order*. They keep the order with the smallest validation error. The ML "
        "models try random settings. The search takes longer than one fit.",
        {0: ("Off", "uses the settings on this page"), 1: ("On", "searches")}),
    'Mdl.gen.Kmax': ("Largest order", "Upper limit for the order of the model or the number of patterns. Usual: 5 to 10. A "
                                      "larger value makes the search longer.", {}),
    'Mdl.gen.Emax': (
        "Captured energy",
        "Share of the temperature pattern that the model must keep. The toolkit adds patterns until it reaches this value. "
        "Usual: 99.9 %, which needs 3 to 8 patterns. A larger value adds patterns that mostly describe noise.", {}),
    'Mdl.gen.dev': (
        "Calculate on",
        "Processor that trains the neural networks (DL, PI). The graphics card needs PyTorch with CUDA. Without it the "
        "toolkit uses the processor and prints a warning.",
        {0: ("Processor", "works on every computer"), 1: ("Graphics card", "much faster for large networks")}),
    # ==================================================================================================================
    # Mdl: RC
    # ==================================================================================================================
    'Mdl.rc.K': (
        "Number of RC pairs",
        "Steps of the heat path from the part to the coolant. One pair is one resistance and one time constant. Usual: 3 to 5 "
        "for chip, solder, substrate and heat sink. More pairs follow fast changes better, but they also follow noise.", {}),
    'Mdl.rc.bc': ("Smallest R and C", "Lower limit of the resistances and capacitances. Only the MATLAB numerics use it.", {}),
    'Mdl.rc.mimo': (
        "Assignment of losses",
        "Which loss heats which temperature. Use *All to all* if the parts heat each other.",
        {1: ("One to one", "loss 1 heats temperature 1, loss 2 heats temperature 2"),
         2: ("All to all", "each loss heats each temperature")}),
    'Mdl.rc.neg': (
        "Negative resistances",
        "Allows negative resistances in the network. They describe the delayed heating by a neighbour with fewer pairs. Such "
        "a network has no physical meaning. You cannot change it into a Cauer network.",
        {0: ("Not allowed", "each pair is physical"), 1: ("Allowed", "better fit for heating by a neighbour")}),
    'Mdl.rc.wLog': (
        "Weight of the samples",
        "Decides how much each sample counts in the fit. *Equal per decade* fits short and long time constants equally well.",
        {0: ("Equal", "each sample counts the same"), 1: ("Equal per decade", "each decade of time counts the same"),
         2: ("Automatic", "per decade for log-spaced times and steps, else equal")}),
    'Mdl.rc.nStart': (
        "Number of start values",
        "The fit starts from this many different points. The toolkit keeps the result with the smallest validation error. "
        "Usual: 5. More starts take longer and find the best fit more safely.", {}),
    'Mdl.rc.dep': (
        "Resistance depends on operation",
        "Some resistances change with one or two measured values, for example the volume flow. Choose the columns under "
        "Setup › Dependence variables.",
        {0: ("Off", "all resistances are constant"), 1: ("On", "the chosen pairs follow a law")}),
    'Mdl.rc.depIdx': (
        "Pairs that change",
        "Pairs whose resistance depends on operation. The pairs count from fast (1) to slow. Write `last` for the slowest "
        "pair, usually heat sink to coolant. Separate several pairs with a semicolon, for example `2;3`.", {}),
    'Mdl.rc.depLaw': (
        "Law of the change",
        "How the resistance R depends on the value x. x₀ is the mean of x in the training data. Write one number for all "
        "variables, or one per variable, for example `2;1`." + _LAWS, {}),
    # ==================================================================================================================
    # Mdl: SS
    # ==================================================================================================================
    'Mdl.ss.K': (
        "Order of the model",
        "Number of states, which are the memory cells of the model. Start with the number of temperatures plus one. A higher "
        "order follows faster changes, but it can become unstable.", {}),
    'Mdl.ss.dis': (
        "Fit method",
        "How the toolkit finds the matrices of the model.",
        {1: ("Direct", "one calculation step, fast"), 2: ("Direct, then refined", "slower, usually a smaller error")}),
    'Mdl.ss.noise': ("Noise model", "Adds a model of the noise." + _OLD, {1: ("Off", "no noise model"), 2: ("On", "with noise model")}),
    'Mdl.ss.sol': (
        "Start of the test",
        "Start state for the prediction of the test data.",
        {1: ("From the model", "uses the start state of the training"),
         2: ("From the test data", "estimates the start state, as MATLAB `compare` does")}),
    'Mdl.ss.init': (
        "Start state",
        "State of the model at the first sample. Use *Estimated* if a record does not start in a steady state.",
        {1: ("Zero", "the part starts at the reference temperature"), 2: ("Estimated", "the toolkit finds it from the data")}),
    'Mdl.ss.sta': (
        "Stable model",
        "A stable model always returns to a steady temperature. Use *Enforced* for long predictions.",
        {1: ("Not enforced", "smallest error on the training data"), 2: ("Enforced", "the prediction cannot grow without limit")}),
    # ==================================================================================================================
    # Mdl: POD
    # ==================================================================================================================
    'Mdl.pod.K': (
        "Number of patterns",
        "The model describes the temperature field as a sum of this many patterns (POD modes). Usual: 3 to 8. Too few "
        "patterns miss local hot spots. Too many patterns make the fit unstable.", {}),
    'Mdl.kr.q': (
        "Number of moment blocks",
        "Size of the Krylov model. Every block adds one state for each heat source. The first block holds the steady state, the "
        "next ones hold faster changes. Usual: 2 to 6. More blocks reduce the error at load steps.", {}),
    'Mdl.kr.hold': (
        "Load between two samples",
        "How the load changes between two samples. Use *Constant* for data of the board designer.",
        {0: ("Constant", "the value of a sample acts during the step before it"), 1: ("Linear", "the load follows a straight line")}),
    'Mdl.pod.sel': (
        "Choice of the patterns",
        "How the toolkit chooses the number of patterns.",
        {1: ("Fixed number", "uses *Number of patterns*"),
         2: ("By energy", "smallest number that reaches *Captured energy*"),
         3: ("Fixed number (MATLAB: optimal)", "the Python version treats it as a fixed number")}),
    'Mdl.pod.protocol': (
        "Calculation of the reduced model",
        "How the toolkit finds the matrices C and G of the reduced model. *Fitted* is the most accurate choice for "
        "simulation or measurement data. The pure projection needs each heat sink in the data.",
        {1: ("Plain sum (MATLAB only)", "no weights, only for comparison with old results"),
         2: ("Projection", "from the heat equation and the material data"),
         3: ("Projection (MATLAB: with element size)", "as Projection in the Python version"),
         4: ("Projection with load correction", "corrects the steady state with a factor α"),
         5: ("Fitted", "C and G come from the training data, with α"),
         6: ("Fitted, close to projection", "safer with little training data")}),
    # ==================================================================================================================
    # Mdl: ML
    # ==================================================================================================================
    'Mdl.knn.K': ("Number of neighbours", "Neighbours for the nearest-neighbour model." + _OLD, {}),
    'Mdl.knn.ns': ("Search method", "Search method of the nearest-neighbour model." + _OLD,
                   {1: ("Exhaustive", "checks all points"), 2: ("Tree", "checks near points only")}),
    'Mdl.knn.dist': ("Distance", "Distance between two samples in the nearest-neighbour model." + _OLD,
                     {1: ("City block", "sum of the differences"), 2: ("Chebyshev", "largest difference"),
                      3: ("Euclidean", "straight line"), 4: ("Minkowski", "general form")}),
    'Mdl.dt.leaf': ("Smallest leaf", "Smallest number of samples in one end group of the tree. A larger value gives a smoother "
                                     "prediction.", {}),
    'Mdl.dt.split': ("Largest number of splits", "Limits the size of the tree. A larger value follows more detail, but it can "
                                                 "also learn noise.", {}),
    'Mdl.dt.parent': ("Smallest group to split", "The tree splits a group only if it has at least this many samples. A larger "
                                                 "value gives a smaller tree.", {}),
    'Mdl.svm.kernel': (
        "Shape of the relation", "Kind of curve between the inputs and the temperature.",
        {1: ("Linear", "straight lines"), 2: ("Polynomial", "bent curves"), 3: ("Radial (RBF)", "any smooth curve")}),
    'Mdl.svm.C': ("Penalty of errors", "Weight of the training error (box constraint C). A larger value follows the training "
                                       "data more closely. It can also learn noise.", {}),
    'Mdl.svm.eps': ("Accepted error", "The training ignores errors below this value (ε). A larger value gives a simpler model.", {}),
    'Mdl.gpr.basis': ("Base curve", "Mean curve of the Gaussian process." + _OLD,
                      {1: ("Constant", "one value"), 2: ("Linear", "straight line"), 3: ("Quadratic", "parabola")}),
    'Mdl.gpr.kernel': (
        "Smoothness", "How smooth the predicted curve is.",
        {1: ("Rough", "exponential kernel"), 2: ("Smooth", "squared exponential kernel")}),
    'Mdl.gpr.iterMax': ("Largest number of fit steps", "Steps of the optimiser." + _OLD, {}),
    'Mdl.en.method': (
        "Combination of the trees", "How the model combines many small trees.",
        {1: ("Boosting", "each tree corrects the error of the trees before it"), 2: ("Bagging", "mean of independent trees")}),
    'Mdl.en.cycle': ("Number of trees", "Usual: 50 to 300. More trees take longer and give a smoother prediction.", {}),
    'Mdl.en.split': ("Largest number of splits", "Limits the size of each tree. A larger value follows more detail.", {}),
    'Mdl.nn.iterMax': ("Largest number of training steps", "The training stops after this number of steps. A larger value takes "
                                                           "longer.", {}),
    'Mdl.nn.layer': ("Hidden layers", "Number of layers between input and output. Usual: 1 to 3. More layers describe more "
                                      "complex relations.", {}),
    'Mdl.nn.nodes': ("Neurons per layer", "Usual: 10 to 100. More neurons need more training data.", {}),
    'Mdl.nn.act': ("Activation", "Function in each neuron that bends the line.",
                   {1: ("ReLU", "zero for negative values, fast"), 2: ("tanh", "smooth, from −1 to 1"),
                    3: ("Sigmoid", "smooth, from 0 to 1")}),
    # ==================================================================================================================
    # Mdl: DL
    # ==================================================================================================================
    'Mdl.dl.epoch': (
        "Training rounds",
        "How often the network sees all training data (epochs). Usual: 50 to 500. The training stops earlier if the "
        "validation error no longer falls. Twice the rounds take twice the time.", {}),
    'Mdl.dl.loss': (
        "Error measure", "Error that the training makes small.",
        {1: ("Squared error", "large errors count most (MSE)"), 2: ("Absolute error", "all errors count the same (MAE)"),
         3: ("Huber", "squared for small errors, absolute for large ones"),
         4: ("Absolute error (MATLAB: custom)", "the Python version uses the absolute error")}),
    'Mdl.dl.gradTh': ("Limit of one step", "Largest size of one training step (gradient clipping). Usual: 1. The value 0 "
                                           "switches the limit off. A limit keeps LSTM networks stable.", {}),
    'Mdl.dl.initLr': ("Learning rate", "Size of the training steps at the start. Usual: 0.001 to 0.005. A larger value learns "
                                       "faster, but the error can jump.", {}),
    'Mdl.dl.lrDropPr': (
        "Rounds before the rate falls",
        "Training rounds between two reductions of the learning rate. Keep it below *Patience*. Otherwise the training stops "
        "before the rate falls.", {}),
    'Mdl.dl.lrDropFa': ("Reduction of the rate", "The learning rate is multiplied by this factor. Usual: 0.2 to 0.5. A smaller "
                                                 "factor reduces the rate more.", {}),
    'Mdl.dl.lrAdapt': (
        "Learning rate schedule", "When the training reduces the learning rate.",
        {0: ("Fixed steps", "after a fixed number of rounds"),
         1: ("If no progress", "only if the validation error stops falling")}),
    'Mdl.dl.valFreq': ("Steps between two checks", "The training checks the validation error after this many steps. A larger "
                                                   "value is faster, but the training stops later.", {}),
    'Mdl.dl.batch': ("Windows per step", "Number of windows in one training step (batch size). Usual: 32 to 256. A larger value "
                                         "needs more memory and gives smoother steps.", {}),
    'Mdl.dl.shu': ("Mix the windows", "Order of the windows in the training. A new order in each round usually learns best.",
                   {1: ("Never", "keeps the order of the file"), 2: ("Once", "mixes before the first round"),
                    3: ("Each round", "mixes before each round")}),
    'Mdl.dl.W': (
        "Window length",
        "Number of past samples that the network sees. Multiply it by the time step to get the time. The window must cover "
        "the slowest heating of the part. A longer window needs more memory.", {}),
    'Mdl.dl.stride': ("Step between windows", "Samples between the starts of two windows. A larger step gives fewer windows and "
                                              "a faster training.", {}),
    'Mdl.dl.seq': (
        "Predicted sample",
        "Sample of the window that the network predicts. The value 0 predicts the full window. The window length predicts the "
        "last sample from past values only.", {}),
    'Mdl.dl.valPat': ("Patience", "The training stops after this many checks without a smaller validation error. Usual: 5 to 20. "
                                  "A larger value trains longer.", {}),
    # ==================================================================================================================
    # Mdl: PINN
    # ==================================================================================================================
    'Mdl.pinn.Rth': ("Thermal resistance", "Resistance of the simple heat path. The network uses it if the view *Physics* has no "
                                           "structure.", {}),
    'Mdl.pinn.Cth': ("Thermal capacitance", "Heat capacity of the simple heat path. The time constant is resistance times "
                                            "capacitance.", {}),
    'Mdl.pinn.Rs': ("Winding resistance", "Resistance of the stator winding. The loss equations can use it as the constant `Rs`.", {}),
    'Mdl.pinn.alpha': ("Weight of the data α", "How much the measured temperatures count. Usual: 1. The toolkit divides the error "
                                               "by the temperature range, so the weight has no unit.", {}),
    'Mdl.pinn.beta': (
        "Weight of the physics β",
        "How much the heat balance counts. Usual: 0.01 to 1. The value 0 uses the data only. If the value is too large, the "
        "network follows the simple physics and not the data.", {}),
    'Mdl.pinn.gamma': (
        "Weight of the start γ",
        "How strongly the prediction must start at the measured temperature. The value 0 switches it off. Use it for records "
        "that start in a steady state.", {}),
    'Mdl.pinn.phys': (
        "Physics of the network",
        "Thermal model that the training compares with the prediction. You edit the structure in the view *Physics*. Without a "
        "structure the toolkit uses one RC pair.",
        {0: ("None", "the network learns from the data only"), 1: ("Foster pairs", "one chain of RC pairs for each temperature"),
         2: ("Cauer network", "nodes with heat capacities, also between the measured points")}),
    'Mdl.pinn.node': ("Output with physics", "Number of the temperature that follows the simple RC pair. The first output is 1.", {}),
    'Mdl.pinn.warm': (
        "Warm-up samples",
        "Samples at the start of each window that do not count in the training. The network needs them to find the thermal "
        "state. Usual: 5 to 10 % of the window length.", {}),
    'Mdl.pinn.pred': (
        "Prediction of the test data", "How the network calculates a test record.",
        {1: ("In one pass", "keeps its memory from start to end, recommended"),
         2: ("Window by window", "starts each window without memory, as in the DL mode")}),
    'Mdl.pinn.x0': (
        "Start temperature as input",
        "Gives the network the temperature at the start of a window. In the test it uses only the first measured value of "
        "each record.",
        {0: ("Off", "the network must guess the start state"), 1: ("On", "the network knows the start state")}),
    'Mdl.pinn.col': (
        "Extra load profiles",
        "Load profiles that train only the physics. The toolkit reads their losses, but never their temperatures. This helps "
        "most if you have few measured records.",
        {0: ("None", "training data only"), 1: ("Validation loads", "losses of the validation data"),
         2: ("Test loads", "losses of the test data"), 3: ("Both", "losses of validation and test data")}),
    'Mdl.pinn.PvSrc': ("Source of the loss", "Where the simple RC pair gets its loss. The value 0 uses the loss equation. A "
                                             "number k uses input column k in W.", {}),
    'Mdl.pinn.PvEq': (
        "Loss equation",
        "Equation for the loss in W. Use `x1`, `x2`, … for the input columns and `T` for the predicted temperature. Example "
        "for copper loss: `3*Rs*x4**2`. Allowed functions: abs, sqrt, exp, log, sin, cos, tanh, minimum, maximum.", {}),
    'Mdl.pinn.const': ("Constants", "Constants for the loss equations. Write `name = value [unit] meaning` and separate them with a "
                                    "semicolon. Example: `k = 0.00393 [1/K] temperature coefficient`.", {}),
    'Mdl.pinn.TrefSrc': (
        "Source of the reference temperature",
        "Temperature to which the heat flows. The value 0 uses the constant value. A number k uses input column k in °C. The "
        "value −1 uses the reference channel of each output.", {}),
    'Mdl.pinn.Tref': ("Reference temperature", "Constant temperature of the ambient or the coolant.", {}),
    # ==================================================================================================================
    # Mdl: SF
    # ==================================================================================================================
    'Mdl.sf.bnd': (
        "Range of the fit",
        "Each resistance and capacitance can change by this factor from its start value. The log warns you if a value "
        "reaches its limit. Then use a larger factor.", {}),
    'Mdl.sf.Nmax': ("Samples for the fit", "The fit uses this many samples at most. More samples describe fast changes better and "
                                           "take longer.", {}),
    'Mdl.sf.cplTyp': (
        "Connection of the parts",
        "Element that connects two heat sources in the network. Use *With delay* only if you heated the parts separately.",
        {0: ("Resistance", "the neighbour warms without extra delay"),
         1: ("Shared node", "all parts stand on one common plate"),
         2: ("With delay", "material between two parts stores heat")}),
    'Mdl.sf.dep': (
        "Resistance depends on operation",
        "Some resistances change with one or two measured values, for example the volume flow. Choose the columns under "
        "Setup › Dependence variables.",
        {0: ("Off", "all resistances are constant"), 1: ("On", "the chosen stages follow a law")}),
    'Mdl.sf.depIdx': (
        "Stages that change",
        "Stages whose resistance depends on operation. The stages count from the chip (1) to the coolant. Write `last` for "
        "the stage to the coolant. Separate several stages with a semicolon.", {}),
    'Mdl.sf.depLaw': (
        "Law of the change",
        "How the resistance R depends on the value x. x₀ is the mean of x in the training data. Write one number for all "
        "variables, or one per variable, for example `2;1`." + _LAWS, {}),
    # ==================================================================================================================
    # Par: pre-processing
    # ==================================================================================================================
    'Par.gen.inter': ("Interpolation", "Method for values between two samples." + _OLD,
                      {1: ("Nearest", "nearest sample"), 2: ("Linear", "straight line"), 3: ("Spline", "smooth curve"),
                       4: ("Makima", "smooth curve without overshoot")}),
    'Par.gen.normX': (
        "Scaling of the inputs",
        "Brings all inputs to a similar size. ML, DL and PI models learn better with it. Keep *Off* for RC, SS, SF, PO, PS and KR.",
        _NORM),
    'Par.gen.normY': (
        "Scaling of the temperatures",
        "Brings all temperatures to a similar size. The toolkit removes the scaling after the prediction. Keep *Off* for RC, "
        "SS, SF, PO, PS and KR.", _NORM),
    'Par.gen.err': (
        "Limit of the loss iteration (SS)",
        "The SS model repeats the prediction with corrected losses. It stops when the mean change is below this value in K.", {}),
    'Par.gen.eps': ("Smallest number", "Protects the loss correction against a division by zero. Usual: 1e-12.", {}),
    'Par.gen.th': (
        "Limit between changing and steady",
        "The toolkit reports the error for changing and for steady times. A sample is changing if its slope is above this "
        "share of the largest slope.", {}),
    'Par.loss.Rslope': ("Rise of the resistance per K", "Relative change of the resistance for 1 K. Copper: 0.393 %. A larger "
                                                        "value makes the losses grow faster with temperature.", {}),
    'Par.loss.Rcon': ("Constant resistance", "Part of the resistance that does not change with temperature, for example a "
                                             "contact.", {}),
    'Par.loss.Rohm': ("Resistance that changes", "Part of the resistance that changes with temperature, at the reference "
                                                 "temperature. The value 0 gives constant losses.", {}),
    'Par.loss.Tref': ("Temperature of the loss data", "Temperature at which the losses in the file are valid.", {}),
    'Par.loss.fw': ("Correct the training losses", "Corrects the losses in the training with the measured temperature.",
                    {0: ("No", "uses the losses as they are"), 1: ("Yes", "corrects them")}),
    'Par.loss.bw': ("Correct the test losses", "Corrects the losses in the test with the predicted temperature.",
                    {0: ("No", "uses the losses as they are"), 1: ("Yes", "corrects them and repeats the prediction")}),
}

#######################################################################################################################
# Inputs and key figures of the pages: 'label' or 'place:label' if one label has two meanings
#######################################################################################################################
_REPEAT = "Number of times that the load sequence runs one after the other. More repeats show the slow heating of the cooler."
_CSV = "Text file with one row per step of the load. The template in data/board/mission shows the columns."
TERMS = {
    # ==================================================================================================================
    # Files, runs and pages
    # ==================================================================================================================
    "Saved configs": "Settings that you saved before. *Load* replaces the present settings.",
    "Save as": "Name of the file for the present settings. The GUI stores it in config/gui.",
    "Import config (.json or .xlsx)": "Reads settings from a JSON file or from a config workbook. They replace the present "
                                      "settings.",
    "For": "Setting that uses the new file.",
    "Project": "Folder in results/. Each simulation name has its own folder.",
    "Run": "Settings of the tutorial. Each entry is one calculation.",
    "Mode": "Shows only the tutorials for this model.",
    "Tutorial": "Each tutorial has a ready example, the steps and an exercise.",
    "Search": "Shows the parameters that contain this text. It searches names, variables and explanations.",
    "Table": "Result table that the page shows.",
    "Figure": "Figure that the page shows at full width.",
    "gallery:View": "*Grid* shows all figures side by side. *Single* shows one figure at full width.",
    "Columns": "Columns of the table that the chart shows.",
    "Outputs": "Temperatures that the chart shows. Remove some of them if the curves lie on top of each other.",
    "Sub-mode": "Variant of the model that the chart explains. It does not change your settings.",
    # ==================================================================================================================
    # Data
    # ==================================================================================================================
    "Probes": "Point whose temperature the chart shows over time. Hot spot: the hottest point of the whole run. Coolest "
              "node: the coldest one. Point: a position that you enter.",
    "Data set": "File in the folder data/. The words in brackets show if the model uses it for training or for the test.",
    "Sheet": "Sheet of the workbook. The words in brackets show if the model uses it for training or for the test.",
    "Profile ID": "Number of the record in the column `id`. One file can hold many records.",
    "Time step": "Moment that the field plot shows. Move it to see how the heat spreads.",
    "Time step of the profiles": "Moment that the line plots show.",
    "x₀": "x position of the vertical line. The chart shows the temperature along this line.",
    "y₀": "Position of the horizontal line. The chart shows the temperature along this line.",
    "probe:x (mm)": "x position of the point whose temperature the chart shows over time.",
    "probe:y (mm)": "y position of the point whose temperature the chart shows over time.",
    # ==================================================================================================================
    # Study
    # ==================================================================================================================
    "Objective": "Error that the study makes small. MAE: mean error in K. MAX: largest error in K. FIT: agreement in %, "
                 "larger is better.",
    "Use validation data": "On: the study compares the settings with the validation data. Your test data then stay "
                           "unknown to the model. Recommended.",
    "Method": "Built-in: random search first, then a search near the best point. Optuna: learns from each run and needs "
              "the package `optuna`.",
    "min": "Smallest value that the search tries.",
    "max": "Largest value that the search tries.",
    "log": "On: the search uses equal steps in decades. Use it for values such as the learning rate.",
    "Operating mode": "Model that the study trains again and again with other settings.",
    "Study": "*Grid search* tries all combinations. *Optimisation* searches for the best settings. *Feature selection* finds "
             "the inputs that help.",
    "Parameters (1–3)": "Settings that the study changes. The number of runs is the product of all value counts.",
    "Parameters (1–4)": "Settings that the study changes. Each more setting needs more runs.",
    "Budget (runs)": "Number of calculations that the search may use. Usual: 20 to 50. More runs find better settings and take "
                     "longer.",
    "Candidate input channels": "Input columns that the study tests. It adds the most useful one in each round.",
    # ==================================================================================================================
    # Networks and learned models
    # ==================================================================================================================
    "+ time since start t": "Gives the network a clock that starts at zero when the load starts.",
    "+ start temperature θ₀": "Gives the network the measured temperature at the start of the run.",
    "+ last temperature θ(t−h)": "Gives the network the temperature of the step before. In the test it uses its own "
                                 "prediction.",
    "Different start temperatures θ₀ in the data": "Number of start temperatures in the training data. The value 1 "
                                                   "means that each run starts cold.",
    "Segment length (s)": "Time that the load stays on one level. Random steps use shorter times too.",
    "Window W (shown)": "Window length in the diagram. It starts with your setting and does not change it.",
    "Physics of the residual": "Thermal model that the training compares with the prediction. Foster terms: RC pairs "
                               "for each output. Cauer: nodes with heat capacities and resistances between them.",
    "α (data)": "Weight of the measured temperatures in the training. Usual: 1.",
    "β (physics)": "Weight of the heat balance in the training. The value 0 uses the data only.",
    "γ (initial)": "Weight of the start temperature in the training. The value 0 switches it off.",
    "pinn:Noise σ (K)": "Measurement error of the training temperatures. The test data have no noise.",
    "Simulate the physics on the training data": "Calculates the temperatures with the physics only. Compare them with "
                                                 "the data before you train.",
    "Physics mismatch (%)": "Error of the resistance in the physics. The value 0 % means exact physics. It shows what a "
                            "wrong model does.",
    "Training profiles (20 min each)": "Number of measured records for the training. The physics helps most if you have "
                                       "few records.",
    "Unlabelled profiles": "Load profiles without temperatures. They train only the heat balance.",
    "Order K / stages": "Number of RC pairs for each output, or of stages for each heat source.",
    "Model": "Trained model whose network the physics uses. RC gives one chain of RC pairs. SF gives a coupled network.",
    "Start from a preset": "Ready network that fills the table. You can edit it below. A star ★ marks your own "
                           "networks.",
    "Head: hidden dense units": "Neurons of the last layers before the output. Write numbers with commas. Empty: one "
                                "linear output layer.",
    "Pooling (seq2point)": "How the network reduces the window to one value. Automatic: the last sample after an LSTM "
                           "layer, else the mean.",
    "Name": "Name of your own network. The GUI shows it in the results.",
    "Network": "Kind of network that the diagram shows.",
    "Exported network": "Thermal network that the board designer wrote to data/board. The physics of the PINN uses it.",
    "Network CSV of the board designer (board_cauer_network.csv)": "Upload the network file if it is not in data/board.",
    "warm-up w": "Samples at the start of each window that do not count in the training. The network needs them to find the "
                 "thermal state.",
    "Initial state input x0": "On: the network gets the temperature at the start of each window. Off: it must guess the start.",
    "Epochs": "How often the network sees all training data. More rounds take longer and usually fit better.",
    "EWMA spans (samples)": "Lengths of the moving averages of the inputs. Write numbers with commas. Long averages give the "
                            "model a memory of slow heating.",
    "Hidden ReLU neurons N": "Number of neurons in the hidden layer. Each neuron adds one bend to the curve.",
    "Activation shown": "Function in each neuron that bends the line. The chart shows its shape.",
    "Window W for the size estimate": "Number of past samples that the network sees. The number of weights grows with it.",
    "Kernel k (samples)": "Number of neighbouring samples that one filter combines. Usual: 3 to 7.",
    "Layers L": "Number of filter layers. Each layer lets the network look further back.",
    "Dilation 1, 2, 4, …": "On: each layer skips twice as many samples as the layer before. The network then looks back much "
                           "further with the same number of weights.",
    "Forget gate f (constant)": "Share of the memory that the cell keeps in each step. A value near 1 gives a long memory.",
    "Score slope → memory τ_a (s)": "Time constant of the attention weights. A larger value gives old samples more weight.",
    "Window W (samples)": "Number of past samples that the network sees. It must cover the slow time constant.",
    "Physics weight log₁₀ α": "Weight of the heat balance as a power of ten. The value 0 means a weight of 1. A larger value "
                              "follows the physics more closely.",
    "Measurements (first 150 s)": "Number of measured points for the training. All of them lie in the first 150 s.",
    "nn:Noise σ (K)": "Standard deviation of the measurement error. A larger value makes the measured points scatter more.",
    "Constant load P₀ (W)": "Loss that stays constant in the example. The end temperature is proportional to it.",
    "Training profile": "Shape of the load in the training data. Random steps teach the network the most.",
    "Max. training load (W)": "Largest loss in the training data. The network is not reliable above this load.",
    "Learning rate log₁₀ η": "Step size of the training as a power of ten. The value −2 means 0.01. Too large a value makes the "
                             "error grow.",
    "Iterations": "Number of training steps in the example.",
    "Fast time constant τ₁ (s)": "Time in which the fast part of the heating reaches 63 %. It stands for the chip.",
    "Slow time constant τ₂ (s)": "Time in which the slow part of the heating reaches 63 %. It stands for the heat sink.",
    # ==================================================================================================================
    # RC, SS, SF and POD models
    # ==================================================================================================================
    "Loss profile": "Load in the example. A step shows the full heating. Pulses show the fast changes.",
    "RC pairs K": "Number of RC pairs in the fit. More pairs follow fast changes better, but they can follow noise.",
    "Uniform Ts of the resampled grid (s)": "Time step after resampling. The fit loses all changes that are faster than this step.",
    "Native samples per decade": "Number of samples between two powers of ten in time. Usual: 10 to 20.",
    "Pairs K": "Number of RC pairs in the fit. Compare the networks with and without negative resistances.",
    "Law": "How the resistance depends on the operating value. A power law describes cooling by a flow.",
    "Model order n": "Number of states of the model. A higher order follows faster changes.",
    "Coupling capacitance C_m (Ws/K)": "Heat capacity of the material between the two parts. A larger value delays the heating "
                                       "of the neighbour.",
    "Training profiles": "Load for the fit. Single steps heat one chip at a time. Operation heats all chips together.",
    "Fitted stages K": "RC stages for each chip. More stages describe the fast heating better.",
    "Position of chip T1 [mm]": "Distance of the chip from the left edge of the board. A new position is a new board.",
    "Cooling h [W/m²K]": "Heat transfer from the board to the coolant. Air: 10 to 100. Water: 1000 to 10,000.",
    "Pattern": "Number of the pattern in the picture. The first patterns are the steady maps of the heat sources.",
    "Temperature map": "*One layer:* one temperature for each place of the board, small files. *All layers:* every layer of the board "
                       "has its own map, large files.",
    "Model of the config": "Model that the new settings use. You can change it later.",
    "Model to open": "Shows the curves, the parameters and the export of this model on its own page.",
    "Moment blocks q": "Size of the Krylov model. Every block adds one state for each heat source. Usual: 2 to 6.",
    "Modes K": "Number of patterns in the model. More patterns give a smaller error until the noise starts.",
    "States K_s": "Number of memory cells of the linear model. Start with the number of patterns.",
    "Mode shape φₖ": "Number of the pattern in the chart. The first pattern holds the most energy.",
    "Modes shown": "Number of patterns that the chart shows.",
    "K": "Number of patterns in the reduced model. Compare its error with the full model.",
    "Training load": "Load that creates the patterns. The model knows only what this load shows.",
    "Test load": "Load for the check. A load that differs from the training load is the harder test.",
    # ==================================================================================================================
    # Numerics
    # ==================================================================================================================
    "Time step h / h_crit (explicit Euler)": "Time step divided by the largest stable step. Above 1 the explicit method "
                                             "becomes unstable.",
    "Material": "Material of the part. It sets conductivity, density and heat capacity.",
    "rod:Length L (mm)": "Length of the rod in the direction of the heat flow. The slowest time constant grows with its square.",
    "rod:h at x = L (W/m²K)": "Heat transfer to the coolant at the end of the rod. Usual: 10 for still air, 5000 for liquid.",
    "rod:Power P (W)": "Heat that enters the rod at its start.",
    "Nodes N": "Number of points along the rod. More points are more accurate and take longer.",
    "h_crit = 2/λ_max": "Largest time step for which the explicit Euler method stays stable.",
    "Steps to steady state": "Number of largest stable steps until the slowest part of the heating ends.",
    "quad:Length L (mm)": "Length of the part along the axis of the integral.",
    "Points n per axis": "Number of points for the integral. More points are more accurate.",
    "Mode shape": "Shape of the pattern in the integral. A local hot spot needs more points than a smooth pattern.",
    "Integral": "Entry of the reduced matrices C or G that the chart checks.",
    "FE nodes": "Number of random grid points in the example.",
    "Refinement at the chip (×)": "How much denser the grid points are near the chip. The value 1 gives an even grid.",
    "Threshold th": "The calculation sets relative element sizes near 1 to exactly 1. This value is the half width of that range.",
    "Quadrature points per axis": "Number of points for the integral along each axis.",
    "Excitation": "Load for the fit. Random steps contain more information than one step.",
    "Noise σ (% of a)": "Standard deviation of the noise, relative to the signal. More noise makes the fit less reliable.",
    "Error of C₀, G₀ (%)": "Error of the start matrices. It shows how well each method corrects a wrong start.",
    "rcond (protocol 5)": "The fit ignores information that is weaker than this share. A larger value ignores more and is safer.",
    "λ (protocol 6)": "Weight that holds the matrices near the start values. A larger value changes them less.",
    # ==================================================================================================================
    # Model designer
    # ==================================================================================================================
    "Kind of model": "Body that you want to calculate. The last entry opens the Board designer with its own reduced models.",
    "Name of the design": "Name of the file in data/design. A design with the same name is replaced.",
    "Saved designs": "Designs in the folder data/design. *Open* replaces the present design.",
    "What to write": "Curves: losses and the hottest temperature of every part, small files. Map: the temperature of every cell, for models "
                     "that predict the whole body.",
    "Largest load [%]": "Largest loss in the data, relative to the losses of the design. A model is reliable only up to this load.",
    "Name of the data set": "Name of the files in data/parts and of the settings. The name gets *part_* in front.",
    "Cells of the map": "Mesh for the temperature map. Normal has more points, and its files are several times larger.",
    "Use them for": "Opens a model that can learn from these data, with all settings filled in.",
    "Look inside": "On: the picture leaves out the parts that hide the inside.",
    "Hidden regions": "Regions that the picture leaves out. Use it to see the layers below.",
    "Region": "Part of the model with one material. A click on the picture selects it too.",
    "design:Material": "Material of the region. The list holds the materials of the library.",
    "Switch": "Switch from the library with loss data. Its values describe a typical part.",
    "Input voltage [V]": "Voltage at the input of the circuit. The start value is half of the rated voltage.",
    "Output voltage [V]": "Voltage at the output. It must be smaller than the input voltage.",
    "Output current [A]": "Average current of the coil.",
    "Peak current [A]": "Largest value of the sine current at the output.",
    "Switching frequency [kHz]": "Number of switching cycles in a second. The switching losses are proportional to it.",
    "Inductance [µH]": "Inductance of the coil. A larger value gives a smaller current ripple.",
    "Mesh": "Size of the cells. Coarse is good for a first look. Use fine for the final values.",
    "Loss of each die [W]": "Heat of one die. Try a value and see the temperature change.",
    # ==================================================================================================================
    # Study in the Simple view
    # ==================================================================================================================
    "study:Model": "Model that the study trains with every value. The list holds the models that fit your data.",
    "Largest value to try": "The study starts with 1 and ends with this value. More values take longer.",
    "Accepted error [% of the heating]": "Average error that you allow. 3 % of a heating of 60 K are 1.8 K.",
    # ==================================================================================================================
    # Board designer
    # ==================================================================================================================
    "Board technology": "Ready layer structure. It fills the table below, and you can edit it. Your own "
                        "structures stand at the end of the list.",
    "Cooling of the bottom side": "Kind of cooling below the board. It fills the heat transfer value beside it.",
    "h top (W/m²K)": "Heat transfer from the top of the board to the air. Usual: 5 to 15 for still air.",
    "Grid spacing dx (mm)": "Distance of two grid points. Each chip needs at least 3 points across. A smaller distance "
                            "is more accurate and slower.",
    "Duration t_end (s)": "Length of the calculation. A mission profile sets it automatically.",
    "Sub-steps per T_s": "Calculation steps between two results. More steps follow fast changes better and take longer.",
    "Re-run on changes": "On: the page calculates again after each change of an input.",
    "Electro-thermal coupling": "On: the losses follow the chip temperature. The page repeats the calculation until "
                                "both agree. Off: the losses stay constant.",
    "Layer of the top view": "Layer that the top view shows. The layers count from the chips at the top to the cooler.",
    "Mission profile": "Load sequence from the folder data/board/mission. You can make one in section 2 under *Load*.",
    "board:Training profiles": "Number of random load records for the training. More records make the model more "
                               "reliable.",
    "Preset": "Ready structure of the layers below the board. You can edit the table. None: the coolant touches the "
              "board.",
    "Pitch (mm)": "Distance between the centres of two vias. A smaller distance gives more vias and a better heat path.",
    "Fill": "Material in the holes. Empty holes conduct heat only through the copper on the wall.",
    "Margin (mm)": "How far the area with vias extends beyond the chip on each side.",
    "Add a chip": "Technology of the new chip. It sets the thickness and the material.",
    "3d:View": "Direction of view. Top view: one layer. Side view: a cut through all layers.",
    "Junction temperature": "Die average: mean of the chip, as in datasheets. Hottest cell: the hottest point of the "
                            "chip. The networks fit the average better.",
    "Stages per chip": "RC stages in the network for each chip. More stages follow fast changes better. Usual: 3.",
    "Training snapshots": "Load that creates the temperature patterns. Step responses: steps of 1 W on each chip, then "
                          "a test with your load. This run: training and test with the same load.",
    "Vias": "Where the board has thermal vias. Under the chips: the chip area and the margin. Whole board: all of the "
            "area.",
    "Load": "Chip profiles: each chip has its own profile in the chip table. Mission profile: one load sequence for all "
            "chips.",
    "Board name": "Name of the exported files. The data go to data/board/, the settings go to config/gui/.",
    "Data name": "Name of the exported files. The data go to data/board/, the settings go to config/gui/.",
    "Width W (mm)": "Size of the board in x.",
    "Length L (mm)": "Size of the board in y.",
    "Ambient / coolant T_a (°C)": "Temperature of the air or the coolant. All temperatures of the board start here.",
    "Thickness t_b": "Sum of all layers of the board, without the layers below it.",
    "Name of the stack-up": "Name of the entry in your library. An entry with the same name is replaced.",
    "Drill d (mm)": "Diameter of the drilled hole before the copper plating. Usual: 0.2 to 0.5 mm.",
    "Plating (µm)": "Thickness of the copper on the wall of the hole. Usual: 20 to 35 µm. Thicker copper conducts more heat.",
    "Cut of the cross-section y (mm)": "y position of the side view. The dashed line in the top view shows it.",
    "x (mm)": "x position of the centre of the chip. It starts at the left edge of the board.",
    "y (mm)": "y position of the centre of the chip. It starts at the lower edge of the board.",
    "P (W)": "Loss of the chip. The loss profile scales this value over time.",
    "Sequence file": "Load sequence in the folder data/board/mission.",
    "or upload a CSV": _CSV,
    "Repeat": _REPEAT,
    "Save the sequence as": "Name of the file in data/board/mission.",
    "Sampling time T_s (s)": "Time between two results. The sub-steps make the calculation finer than this time.",
    "T_s (s)": "Time between two results of the prediction.",
    "Models": "Reduced models that predict the temperatures. Select both to compare them.",
    "Captured energy E_K": "Share of the temperature patterns that the model keeps. Good models reach more than 99.9 %.",
    "Max. error": "Largest difference between the reduced and the full model, for all points and times.",
    "Unknowns": "Values that the model calculates in each step. The small line shows how much faster the reduced model is.",
    "pattern:Mode": "Number of the pattern in the chart. The first pattern holds the most energy.",
    "Training duration (s)": "Length of the training record. It must be longer than the slowest heating.",
    "Modes K of the config": "Number of patterns that the new configuration uses. You can change it later.",
    "Duration per profile (s)": "Length of each training record. It must be longer than the slowest heating.",
    # ==================================================================================================================
    # Power losses
    # ==================================================================================================================
    "Topology": "Circuit around the transistor. *General* needs no circuit. You enter the currents and the voltage "
                "yourself.",
    "Switched voltage V_sw [V]": "Voltage at the transistor when it is off. The switching losses grow with it.",
    "Current at turn-on I_on [A]": "Current at the moment when the transistor switches on. The value 0 means soft "
                                   "switching.",
    "Diode current before recovery I_rec [A]": "Current of the diode before the other transistor switches on. The value "
                                               "0 means no recovery loss.",
    "Reverse current in the channel": "On: the current flows back through the open transistor. Off: it flows through "
                                      "the diode, with more loss.",
    "R_th,jh from": "Source of the thermal resistance from the chip to the heat sink. With the *thermal stack "
                    "designer*, T_hs is the coolant temperature.",
    "Forward current I_F [A]": "Current through the transistor while it is on.",
    "Forward duty D_F": "Share of the period in which the transistor conducts forward.",
    "Reverse current I_R [A]": "Current in the reverse direction, through the diode or the open transistor.",
    "Phase current amplitude Î [A]": "Peak value of the sinusoidal phase current. The RMS value is 0.71 times this "
                                     "value.",
    "Modulation index M": "Peak phase voltage divided by half the DC-link voltage. Usual: 0 to 1.15.",
    "Power factor cos φ": "Phase shift between voltage and current. A motor has 0.8 to 0.95. With a negative value the "
                          "diodes conduct more.",
    "Compute the loss table P(I, V_dc)": "Table with the largest loss for many currents (rows) and DC voltages "
                                         "(columns).",
    "Inductor current I [A]": "Mean current of the choke. Buck: the output current. Boost: the input current.",
    "Synchronous rectifier": "On: the second transistor carries the current with little loss. Off: its diode carries "
                             "the current.",
    "Device": "Transistor with typical datasheet values. You can change each value below.",
    "Devices": "Transistors that the chart compares at the same operating point.",
    "DC-link voltage V_dc [V]": "Voltage of the DC link. The switching losses grow with it.",
    "V_dc [V]": "Voltage of the DC link. The switching losses grow with it.",
    "Î [A]": "Peak value of the sinusoidal phase current.",
    "M": "Modulation index: peak phase voltage divided by half the DC-link voltage. Usual: 0 to 1.15.",
    "cos φ": "Power factor of the load. A motor has 0.8 to 0.95. A negative value means braking.",
    "Switching frequency f_s [kHz]": "Number of switching cycles in a second. The switching losses are proportional to it.",
    "f_s [kHz]": "Number of switching cycles in a second. The switching losses are proportional to it.",
    "Input voltage V_in [V]": "Voltage at the input of the converter. A buck converter needs more than the output voltage.",
    "Output voltage V_out [V]": "Voltage at the output of the converter. A boost converter gives more than the input voltage.",
    "Inductance L [µH]": "Inductance of the choke. A larger value gives a smaller current ripple.",
    "Current given as": "How you describe the current of the transistor. Use the waveform if you have a measurement.",
    "Reverse duty D_R": "Share of the period in which the current flows backwards.",
    "I_avg forward [A]": "Mean forward current over one period. It sets the loss of the threshold voltage.",
    "I_rms forward [A]": "RMS value of the forward current. It sets the loss of the on-resistance.",
    "I_avg reverse [A]": "Mean current in the reverse direction over one period.",
    "I_rms reverse [A]": "RMS value of the current in the reverse direction.",
    "i(t) over one period": "One value in A on each line, with equal time steps. You can also write pairs `t, i`.",
    "Current at turn-off I_off [A]": "Current at the moment when the transistor switches off. It sets the turn-off energy.",
    "Heat sink / case temperature T_hs [°C]": "Temperature at the outside of the device. The chip is warmer than this.",
    "T_hs [°C]": "Temperature at the outside of the device. The chip is warmer than this.",
    "R_th,jh [K/W]": "Thermal resistance from the chip to the heat sink. The chip heats up by this value for each watt.",
    "R_th,jh (device)": "Thermal resistance from the chip to the heat sink, from the data of the device.",
    # ==================================================================================================================
    # Thermal stack
    # ==================================================================================================================
    "Inside model": "Path from the chip to the case. Use the datasheet network if you have one. Else build the path "
                    "from its layers.",
    "Given cooler R_th": "On: you enter the thermal resistance of the cooler from its datasheet. Off: the page uses the "
                         "heat transfer h.",
    "Double-side cooling": "On: a second cooler takes heat from the top of the chip.",
    "Path through the plastic housing": "On: heat also flows through the housing to the air. This helps only for small "
                                        "packages.",
    "Path through the pins / board": "On: heat also flows through the pins into the board.",
    "Chip material": "Semiconductor of the chip. It sets the heat conduction and the heat capacity.",
    "Active chip area A_chip [mm²]": "Area of the chip that produces the heat. A larger area gives a smaller "
                                     "resistance.",
    "Power loss P [W]": "Loss of the chip. The page *Power losses* calculates it.",
    "Coolant / ambient [°C]": "Temperature to which the heat flows. All temperatures on this page start here.",
    "Heat spreading in the layers": "How the heat widens in each layer. Fixed angle: you enter it in the table, usually "
                                    "45°. Conductivity ratio: the page calculates the angle.",
    "Lee spreading in the cooled plate": "On: an equation for the full plate describes how the heat spreads in the last "
                                         "layer.",
    "Die edge a [mm]": "Edge length of a square chip. A 200 A IGBT has about 10 mm.",
    "Die thickness t_d [µm]": "Thickness of the chip. IGBT and diode: 70 to 150. SiC MOSFET: 180 to 350.",
    "Die conductivity k_d [W/(m K)]": "Heat conduction of the chip. Silicon: 130 to 150. Silicon carbide: 300 to 370. "
                                      "Hot chips conduct less.",
    "Attach material": "Material that joins the chip to the substrate. It fills the thickness and the heat conduction.",
    "Attach thickness t [µm]": "Thickness of the joint. Solder: 50 to 100. Sintered silver: 20 to 50.",
    "Largest void diameter d_max [mm]": "Diameter of the largest hole in the joint, from the X-ray picture.",
    "Spread of the void sizes (CV)": "Standard deviation of the hole diameters divided by the mean. Small: holes of "
                                     "similar size. Large: a few big and many small holes.",
    "Cooling area of the case A_case [mm²]": "Area through which the heat leaves the package. The layers below start "
                                             "with this area.",
    "Foster terms": "Number of RC pairs in the exported network. More pairs fit the curve better.",
    "Total void fraction φ [%]": "Share of the chip area without solder, from the X-ray picture. Usual: below 10 %.",
    "X-ray limit total [%]": "Largest share of holes that you accept. Usual for power chips: 5 to 15 %.",
    "X-ray limit single void [% of die]": "Largest single hole that you accept, as a share of the chip area. Usual: 1 "
                                          "to 5 %.",
    "R_th,j-top [K/W]": "Thermal resistance from the chip to the top of the housing, from the datasheet. The first "
                        "value is an estimate.",
    "h top [W/m²K]": "Heat transfer from the housing to the air. Still air: 5 to 25. Fan: 25 to 250.",
    "R_th,j-pins [K/W]": "Thermal resistance from the chip to the solder point of the pins. The first value is an "
                         "estimate.",
    "R_th pins → ambient [K/W]": "Thermal resistance from the solder points through the board to the air.",
    "Chip thickness [mm]": "Thickness of the chip. Usual: 0.1 to 0.35 mm. A thicker chip stores more heat for short pulses.",
    "R_th,sa [K/W]": "Thermal resistance from the surface of the cooler to the coolant, from its datasheet.",
    "h [W/m²K]": "Heat transfer to the coolant. Usual: 10 for still air, 50 to 250 for a fan, 5000 for liquid.",
    "Package / module": "Ready layer structure of a common package. You can change each layer below.",
    "Top area [mm²]": "Area of the package top that gives heat to the air.",
    "Power profile": "Shape of the loss over time. Your own file needs the columns time and power.",
    "Power in the pulse [W]": "Loss of the chip during the pulse.",
    "On-time t_on [s]": "Length of one pulse.",
    "Period [s]": "Time from the start of one pulse to the start of the next.",
    "CSV": "Text file with two columns: time in s and power in W.",
    "Power per die P [W]": "Loss of one chip.",
    "Attach conductivity k [W/(m K)]": "Heat conduction of the solder or sinter layer. Solder: 35 to 60. Sintered silver: 150 to "
                                       "250.",
    # ==================================================================================================================
    # Thermal networks
    # ==================================================================================================================
    "Source": "Start values of the network. Use the table for datasheet values. Use the tool for your own layer structure.",
    "Pulse power P (W)": "Loss during the pulse.",
    "Period (s)": "Time from the start of one pulse to the start of the next.",
    "Duty cycle": "Share of the period in which the loss is on. The value 0.5 means half of the time.",
    # ==================================================================================================================
    # Hand calculator
    # ==================================================================================================================
    "Far side": "What limits the last layer. Coolant: heat transfer to a fluid. Fixed temperature: a surface with a "
                "known temperature.",
    "Heat flux area w × l (mm²)": "Area through which the heat flows. Example: a base plate of 30 mm × 30 mm has 900 "
                                  "mm².",
    "stack:h (W/m²K)": "Heat transfer from the last layer to the coolant. Still air: 5 to 15. Fan: 25 to 250. Liquid: 1000 to 10000.",
    "stack:Power P (W)": "Heat that flows through all layers.",
    "T_ref (°C)": "Temperature of the coolant or of the surface at the far side.",
    "Surface 1": "Material of the first part, for example the base plate.",
    "Surface 2": "Material of the second part, for example the heat sink.",
    "Finish 1": "Surface roughness of the first part. A rougher surface leaves more gaps and conducts less.",
    "Contact pressure p (MPa)": "Clamping force divided by the area. Screwed modules: 0.1 to 1. Spring clips: 0.05 to "
                                "0.3. A larger value conducts better.",
    "Gap medium": "Material in the small gaps between the two surfaces. Grease conducts much better than air.",
    "Source w (mm)": "Width of the chip or of the heat source.",
    "Plate W (mm)": "Width of the plate below the heat source.",
    "h on the back (W/m²K)": "Heat transfer at the back of the plate. You can also enter the total value of all layers "
                             "below.",
    "Surface 1 (hot)": "Finish of the hot surface. It sets the emissivity. Choose *Manual* to enter your own value.",
    "ε₁": "Emissivity of the hot surface, from 0 to 1. Bare metal: 0.03 to 0.1. Painted or anodised: 0.8 to 0.95.",
    "ε₂": "Emissivity of the cold surface, from 0 to 1. Bare metal: 0.03 to 0.1. Painted or anodised: 0.8 to 0.95.",
    "T₂ surroundings (°C)": "Temperature of the walls that the surface sees, for example the housing.",
    "h_conv to add (W/m²K)": "Heat transfer to the air at the same surface. Usual: 5 for still air.",
    "Base width W (mm)": "Size of the heat sink across the fins.",
    "Base length L (mm)": "Size of the heat sink along the fins.",
    "fins:h (W/m²K)": "Heat transfer from the fins to the air. Still air: 5 to 10. Fan: 20 to 100.",
    "Source area (mm²)": "Area of the module on the heat sink. A small area makes the hot spot hotter.",
    "Filled vias": "On: a material fills the holes. Enter its heat conduction beside this switch.",
    "Pulse power (kW)": "Loss during the pulse. Short circuit example: 600 V × 400 A = 240 kW.",
    "R to ambient (K/W)": "Thermal resistance from the mass to the air. The step *Heat sink fins* calculates it.",
    "Period T (ms)": "Time from the start of one pulse to the start of the next. It must be longer than the pulse.",
    "Current I_rms (A)": "RMS value of the alternating current at this frequency. Calculate a direct current part "
                         "separately.",
    "h on the surface (W/m²K)": "Cooling of the conductor. Still air: 8 to 15. Fan: 30 to 80. On a heat sink: 100 to "
                                "500.",
    "Layers m (proximity)": "Layers of conductors that carry the same current. More layers cause extra losses. The "
                            "value 1 means one conductor alone.",
    "AC current I_rms (A)": "RMS value of the alternating current at this frequency, for example the ripple of a "
                            "converter.",
    "Dielectric k (W/mK)": "Heat conduction of the insulation. FR4: 0.3. IMS: 1 to 3. Al₂O₃: 24. AlN: 170.",
    "Return current": "Path of the current back to the source. A path close to the trace reduces the losses in the "
                      "metal below.",
    "Bond line BLT (µm)": "Thickness of the thermal interface material. Grease: 25 to 100. Pads: 100 to 3000.",
    "R''_boundary per side (K·mm²/W)": "Extra resistance between the interface material and each surface. Usual: 1 to "
                                       "10.",
    "Air velocity u (m/s)": "Speed of the air along the plate. Usual for fans: 1 to 6.",
    "Copper thickness (µm)": "Thickness of the copper trace. 35 µm is 1 oz, 70 µm is 2 oz. Ceramic boards have 300 µm.",
    "Dielectric thickness h (mm)": "Thickness of the insulation between the trace and the metal. IMS: 0.05 to 0.15. "
                                   "Ceramic boards: 0.32 to 0.63.",
    "H_c (GPa)": "Hardness of the softer surface. A softer surface makes better contact.",
    "M (µm)": "Correction for gas in very small gaps. Air: 0.26. Helium: 1.6. Liquids: 0.",
    "Height / A·perimeter⁻¹ (mm)": "Size of the surface for the equation. Vertical plate: the height. Horizontal plate: "
                                   "area divided by perimeter.",
    "Emissivity ε": "How well the surface radiates heat, from 0 to 1. Bare aluminium: 0.05 to 0.1. Painted or FR4: 0.8 "
                    "to 0.95.",
    "Coolant temperature (°C)": "Temperature of the liquid at the inlet. Cars: 65. Industry: 25 to 40.",
    "Cooled base area (cm²)": "Area of the cold plate below the module. The result h refers to this area.",
    "View factor F₁₂": "Share of the radiation from surface 1 that reaches surface 2. The value 1 means that it sees "
                       "nothing else.",
    "Area ratio A₁/A₂": "Area of surface 1 divided by the area of surface 2. The value 0 means a large room around it.",
    "Pitch of the conductors (mm)": "Distance between the centres of two conductors in one layer.",
    "Value": "Number that you want to convert.",
    "Unit": "Unit of the number that you want to convert.",
    "Finish 2": "Surface roughness of the second part. A rougher surface leaves more gaps and conducts less.",
    "Contact area (mm²)": "Area where the two parts touch. The resistance is inversely proportional to it.",
    "Power through the joint (W)": "Heat that flows through the contact.",
    "σ₁ rms (µm)": "Roughness of the first surface as an RMS value.",
    "σ₂ rms (µm)": "Roughness of the second surface as an RMS value.",
    "k_gap (W/mK)": "Heat conduction of the material in the gaps. Air: 0.026.",
    "k_TIM (W/mK)": "Heat conduction of the thermal interface material. Usual: 1 to 8.",
    "Source l (mm)": "Length of the heat source.",
    "Plate L (mm)": "Length of the plate below the heat source.",
    "Thickness t (mm)": "Thickness of the plate. A thicker plate spreads the heat better, but the heat must pass through more "
                        "material.",
    "Power P (W)": "Heat that the part must give away.",
    "Case": "Kind of cooling: a fan, still air, or a liquid in channels.",
    "Plate length in flow L (mm)": "Length of the plate in the direction of the air flow.",
    "Air temperature (°C)": "Temperature of the air far away from the part.",
    "Surface area (cm²)": "Area that gives heat to the air.",
    "Surface − air ΔT (K)": "How much warmer the surface is than the air. A larger difference moves more air.",
    "Orientation": "Position of the plate. A vertical plate and a plate with the hot side up cool best.",
    "Coolant": "Liquid in the channels. Water cools better than a mixture with glycol.",
    "Flow rate (L/min)": "Volume of coolant in a minute, for all channels together.",
    "Flow rate (m³/h)": "Volume of air in an hour.",
    "Parallel channels n": "Number of equal channels that share the flow.",
    "Channel width (mm)": "Inner width of one channel. A narrow channel cools better, but it needs more pressure.",
    "Channel height (mm)": "Inner height of one channel.",
    "Channel length (mm)": "Length of one channel in the direction of the flow.",
    "Geometry": "Position of the two surfaces. It sets how much radiation reaches the other surface.",
    "T₁ hot surface (°C)": "Temperature of the hot surface. The radiation grows with the fourth power of the absolute "
                           "temperature.",
    "Surface 2 (cold)": "Finish of the cold surface. A dark surface takes up more radiation than a bright metal.",
    "Base thickness (mm)": "Thickness of the plate that carries the fins.",
    "Number of fins N": "More fins give more area, but the air must fit between them.",
    "Fin thickness (mm)": "Thickness of one fin. A thicker fin carries the heat further up.",
    "Fin height (mm)": "Height of the fins above the base. Very high fins are cold at the tip and help little.",
    "Drill diameter (mm)": "Diameter of the drilled hole before the copper plating. Usual: 0.2 to 0.5 mm.",
    "Board thickness (mm)": "Length of the vias through the board. Usual: 1.6 mm.",
    "Pad w (mm)": "Width of the area with vias.",
    "Pad l (mm)": "Length of the area with vias.",
    "k_fill (W/mK)": "Heat conduction of the material in the holes. Epoxy: 0.3. Copper paste: 15.",
    "Fluid": "Liquid or gas that carries the heat away.",
    "Inlet temperature (°C)": "Temperature of the coolant before it takes up the heat.",
    "Losses P (W)": "Heat that the coolant must carry away.",
    "Given": "Value that you know. The calculator finds the other one.",
    "Allowed temperature rise ΔT (K)": "How much warmer the coolant may leave than it enters. Usual: 5 to 10 K.",
    "Active area (mm²)": "Area of the chip that produces the heat.",
    "Chip thickness (µm)": "Thickness of the chip. It limits how long the simple equation is valid.",
    "Pulse length (µs)": "Duration of the pulse. The temperature grows with its square root.",
    "Mass (kg)": "Mass that takes up the heat.",
    "Pulse length t_p (ms)": "Duration of one pulse. It must be shorter than the period.",
    "Conductor": "Shape of the conductor. It sets how the current spreads at high frequency.",
    "conductor:Material": "Material of the conductor. It sets the electrical resistance.",
    "Diameter d (mm)": "Diameter of the round wire.",
    "Width w (mm)": "Width of the conductor.",
    "conductor:Thickness t (mm)": "Thickness of the conductor. Above twice the skin depth more copper helps little.",
    "Ambient T (°C)": "Temperature of the air around the conductor.",
    "Frequency f (kHz)": "Frequency of the alternating current. A higher value pushes the current to the surface.",
    "Trace width w (mm)": "Width of the copper trace.",
    "Base metal": "Metal plate below the trace. Currents in this plate cause extra losses.",
    "Base thickness t (mm)": "Thickness of the metal plate below the trace.",
    "Centre distance s (mm)": "Distance between the centres of the two traces. A small distance reduces the extra losses.",
    "Trace length (mm)": "Length of the trace. The losses are proportional to it.",
    "Copper temperature (°C)": "Temperature of the copper. Its resistance rises by 0.39 % for each K.",
    # ==================================================================================================================
    # Smaller model
    # ==================================================================================================================
    "Permitted error [K]": "Largest error (RMSE) that the smaller model may have on the validation data. A larger value permits a "
                           "smaller model.",
    "Epochs for each small network": "How often each smaller network sees the training data again. More epochs give a smaller error "
                                     "and take longer. Usual: 5 to 20.",
    # ==================================================================================================================
    # Library of parts
    # ==================================================================================================================
    "Kind of part": "The library has seven kinds. A ready model exists for switches, packages and transformers.",
    "Group": "Shows only the parts of one group, for example one semiconductor.",
    "Search": "Shows only the parts with this text in the name, the maker or the description.",
    "Part": "Part that the boxes below use.",
    "Parts to compare": "The charts and the table show these parts side by side. Six parts at most.",
    "Cooling of the part": "Kind of cooling. A better cooling gives a lower temperature for the same loss.",
    "Case to coolant [K/W]": "Resistance from the case to the coolant: grease, heat sink and coolant together. The data sheet of the "
                             "switch does not contain it. Typical: 0.05 to 0.5 for a cold plate, 1 to 5 for a small heat sink.",
    "Coolant temperature [°C]": "Temperature of the coolant or of the air. The data use it as the reference temperature.",
    "Largest load [%]": "At 100 % the hottest place reaches the permitted temperature in steady operation. The losses follow from this "
                        "value.",
    "Time step [s]": "Time between two samples. The start value gives 40 samples in the longest time constant.",
    "Load for the training": "Shape of the losses in the training and validation files. *Random levels* excite slow and fast "
                             "heating, so most models learn well from them.",
    "Load for the test": "Shape of the losses in the test file. Choose another shape than for the training. The test then shows how "
                         "well the model works for new loads.",
    "Samples in each file": "Length of each file. Neural networks need 3000 samples or more. Small networks need fewer.",
    "Noise of the sensor [K]": "Standard deviation of a random error on the temperatures. Real sensors have about 0.1 to 1 K. Use 0 for "
                               "perfect data.",
    "Name of the data set": "Name of the files, of the settings and of the model. An older data set with this name is replaced.",
    "Model to train": "Model that learns from the new data. State space is a good start.",
    "Name of the part": "Name of your own part. An own part with the same name is replaced.",
    "Description": "One line that explains the part.",
    # ==================================================================================================================
    # Simple view: small experiments
    # ==================================================================================================================
    "Loss of the part [W]": "Electrical power that turns into heat in the part. Twice the loss gives twice the heating.",
    "Heat path to the coolant [K/W]": "How many degrees the part heats up for each watt. A better cooler has a smaller value.",
    "Loss of chip 1 [W]": "Electrical power that turns into heat in chip 1. Chip 2 has no loss of its own.",
    "Heating of a neighbour, share of the own heating [%]": "How much a neighbour heats up, compared with the heated chip. Chips "
                                                            "that stand closer have a larger value.",
    "Number of patterns": "The model adds this many typical patterns to get the full map.",
    "Memory of the model [min]": "How far the model looks back at the load.",
}


#######################################################################################################################
# Access
#######################################################################################################################
def tip(label, place=None):
    """Explanation of an input; place selects the meaning if a label has two."""
    return TERMS.get(f"{place}:{label}") or TERMS[label]


def param(key):
    """(name, explanation, {value: (word, meaning)}) of a parameter 'Section.category.variable', None if unknown."""
    return PARAMS.get(key)


def option_lines(options):
    """Options of a parameter for the question mark: word, meaning and the number in the setup file."""
    return "  \n".join(f"- **{w}**: {m}. Setup file: `{k}`" for k, (w, m) in options.items())


def words(options):
    """{value: word} for a selector."""
    return {k: w for k, (w, _) in options.items()}
