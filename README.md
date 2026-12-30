# TherMOS
TherMOS (Thermal Model Order Reduction and Simulation) focuses on the reduction of high-order
thermal models to more manageable lower-order models while preserving essential thermal dynamics. 
Thermal model order reduction is critical in simulations and real-time control applications where 
computational efficiency and accuracy are paramount. This process is typically necessary for systems 
with many thermal nodes, where full-scale modeling would be computationally prohibitive. It is clear, 
that this toolkit cannot be anywhere near the capabilities of commercial software but will hopefully 
provide a better understanding due to the freely available source code. The toolkit is obviously 
not complete; thus, suggestions are always welcome.

## Physical Model
The generalized architecture that should be modelled using the ROMs is displayed below. 
It aims to represent a generalized component in a power electronic system that is dissipating losses, 
while having boundary conditions on system level. The following aspects are considered:

1) Internal heat generation ($q_{ohmicHeatInt}^{*}$)
2) External heating due to nearby sources ($q_{ohmicHeat}^{*}$)
3) Heat flow to the ambient ($T_{amb}$)
4) Heat flow to the coolant ($T_{coolant}$) over the housing ($T_{housing}$)

Therefore, the full order model consists next, to the geometry, of two independent reference temperatures and losses. 

![phyMdl.png](docu%2Ffigures%2FphyMdl.png)

Figure 1: Physical Model describing the generalized architecture that should be modelled using the ROMs.

## Reduced Order Model
The aim of a Reduced Order Model (ROM) is to reduced a complex geometrical physical model
with high computational load using mathematical techniques. For example the temperature dependencies 
could then be modeled according to Fourier theory as a spatial temporal variable with infinite 
number of modes [1]:

$$ T(x, y, t) = \sum_{i=1}^{\infty} \theta_i(t) \, \phi_i(x, y) $$

Here:  
- $T(x, y, t)$ is the temperature distribution over space and time  
- $\phi_i(x, y)$ are the orthonormal spatial basis functions  
- $\theta_i(t)$ are the corresponding time-dependent coefficients (modes)

The model coefficients are determined by minimizing the reconstruction error between the full-order model and the reduced-order approximation:

$$ \min_{\phi_i(x, y)} \left\| T(x, y, t) - \hat{T}(x, y, t) \right\| $$

![romMdl.png](docu%2Ffigures%2FromMdl.png)

Figure 2: Example of ROM using a thermal network.


# Publication

"TherMOS: A Robust Low-Resolution 2D Spatial Thermal Model Order Reduction Approach"

The results presented in the above article can be directly reproduced using the setup files located in "TherMOS\setup\journal" (see [Start Scripts](#start-scripts)). It must be noted that due to the size of the data, the data must first be generated for the results presented in Section IV-C/D, and is only pre-generated using 1 sec sampling resolution (instead of 100 ms)
for Section IV-B (it must be noted that these results are not the same as those presented in the paper due to the different sampling resolution). 

The data for exact reproduction of the results can be regenerated using the scripts stored in "TherMOS\gen\FEM\journal" and should then be placed under "TherMOS\data\journal".


# Dependencies
TherMOS is available in two versions with the same configuration, data and folder structure: a Python version
(`src/py`), which includes the graphical user interface, and the original MATLAB version (`src/mat`).

The Python version needs Python 3.10 or newer. The packages are listed in `requirements.txt` (toolkit) and 
`gui/requirements.txt` (graphical user interface).

The requirements of the MATLAB version are summarized below:
- Matlab R2023b
- identification_toolbox
- optimization_toolbox
- statistics_toolbox
- distrib_computing_toolbox
- image_toolbox
- neural_network_toolbox

## Differences between Python and MATLAB
The Python version corrects numerical problems of the MATLAB version, so the results can differ. `setup['legacy'] = 1`
restores the MATLAB formulas. The most important differences are:
- RC: the network is fitted to the measured losses of any profile instead of a Zth curve
- SF: coupled Cauer network for any profiles; the MATLAB version only offers the structure function
- PO: corrected projection of the Cth and Gth matrices and an exact solution over time
- KR, dependent Rth, smaller models, parameter export and the GUI are only available in Python
- MATLAB "NRMSE" is reported as FIT (%), and figures are saved to `results/<name>/` instead of being opened
- Models are saved as `.pkl` or `.pt` files under `mdl/`; MATLAB `.mat` models cannot be loaded in Python

The complete list, including the IDs used in the code comments (e.g. F-P5), is in the version history of the 
repository (`docu/pythonPort.md`, commit e180ca3).


# Usage
TherMOS can be used in two ways. The graphical user interface (GUI) is the recommended one and covers the complete 
workflow, from the thermal model of a component to the optimised reduced order model. The start scripts run the same 
calculation without the GUI, e.g. for batch runs or for the MATLAB version.

## Graphical User Interface
The GUI runs in the browser on your own computer, no data is uploaded. It is installed and started from the root directory:

```
pip install -r requirements.txt
pip install -r gui/requirements.txt
python start_gui.py
```

It then opens under http://localhost:8501 and is stopped with `Ctrl+C` in the terminal. 

![gui.png](docu%2Ffigures%2Fgui.png)

Figure 3: Start page of the GUI. Every tile opens an example that is ready to run.

The switch *View* in the sidebar selects one of two views, which share the same inputs and the same calculation:
- **Simple:** starts from a question, e.g. "How warm does my part get?". Every page has the tabs *Concept*, *Inputs* and 
  *Results*, and the result is a traffic light with the most important numbers.
- **Expert:** all parameters, charts and theory explorers, with one page per model.

### Workflow
The page names are given for the Simple view, with the name in the Expert view in brackets.

1) **Get data:** *Design a model* (*Model designer*) builds a 3D model of a board, power module, transformer, heat sink 
   or housing and calculates training and test data. *Library* calculates the data of ready parts. Own data is 
   selected in the inputs of each page.
2) **Choose a model:** *Which model fits best?* (*Compare models*) trains all suitable models on the same data and 
   recommends the smallest accurate one. The models can also be opened directly.
3) **Tune it:** *Which setting is best?* (*Study*) varies the settings. The Expert view offers grid search, optimisation 
   and feature selection. The tab *Smaller model* of the results reduces a trained model further.
4) **Use it:** the results show the errors and whether the test load lies inside the trained range. The parameters can 
   be exported as CSV.

### Models
| Mode | Model                                                    | Data  |
|------|----------------------------------------------------------|-------|
| RC   | Foster network, one per heat path                        | 1D    |
| SS   | Identified state space model                             | 1D    |
| SF   | Coupled Cauer network of several heat sources            | 1D    |
| PO   | Proper orthogonal decomposition (POD) with projection    | 2D    |
| PS   | POD with an identified state space model                 | 2D/3D |
| KR   | Krylov reduction of the thermal matrices, no training    | 2D/3D |
| ML   | Regression, trees, support vectors, Gaussian processes   | 1D    |
| DL   | Neural networks (CNN, LSTM, transformer or own layers)   | 1D    |
| PI   | Neural network with a thermal network in the loss        | 1D    |

The theory of all models is derived in `docu/theory/TherMOS_MOR_Theory.pdf`. The Expert view also has calculators under 
*Theory & Tools*, e.g. for power losses, layer stacks, cooling and thermal networks. Guided examples for every model are 
under *Help > Tutorials*, and all parameters are explained under *Help > Documentation*.

### Good to Know
- Inputs are saved as `config/gui/<name>.json`, results under `results/<name>/`. Results of start scripts are listed too.
- Only one simulation runs at a time; a second one waits until the first has ended.
- DL and PI take minutes to hours on the CPU. `Mdl > gen > dev = 1` uses the GPU (needs a CUDA build of PyTorch).
- If port 8501 is in use, change it in `.streamlit/config.toml`.
- After changing the source code, restart the GUI. After adding parameters to `config/default/default.xlsx`, run 
  `python gui/build_schema.py` as well.

## Start Scripts
The start scripts are stored under \setup, each as a Python (`.py`) and a MATLAB (`.m`) file:

| Script     | Example                                                       |
|------------|---------------------------------------------------------------|
| `start`    | 1D data, state space model (SS)                               |
| `startRth` | 1D data, thermal network with several heat sources (SF)       |
| `start2D`  | 2D temperature maps, proper orthogonal decomposition (PO)     |
| `start3D`  | 3D temperature maps, POD state space model (PS)               |

Further setups are available in the subfolders, e.g. \setup\tutorial and \setup\journal. A Python script can be started 
from any folder, a MATLAB script is started from the root directory:

```
python setup/start.py                                   (Python)
addpath(pwd); run('setup/start.m')                      (MATLAB)
```

A simulation requires three inputs, namely the start script with the model setup, the configuration file including 
experimental, data, model, as well as parameter information, and the training and testing data. Detailed information is
provided below:

### Configuration
The configuration file is an .xlsx file that is stored under \config and includes all parameter which are relevant for
the simulation. In detail, these parameters are grouped in four different categories, namely experimental (exp), data (Dat), 
model (Mdl), as well as parameters (Par). Explanation as well as valid inputs for each parameter can be found in the configuration file, 
description of the configuration file can be found below:

1) Name:          Descriptive name of the variable (arbitrary identifier)
2) Category:      Category of the variable (might be empty) 
3) Description:   Detailed description of the variable including valid options
4) Variable:      Variable name used inside the source code
5) Value:         Value of the respective variable
6) Unit:          Unit of the respective variable

From the above column only the 'Value' column should be adapted by the user, the other columns must not be changed as
they are used for reading the value.

### Setup
The following aspects can be defined in the start script. Every option is explained by a comment next to it.

**General**

1) User, Name:      Author and name of the simulation (the name is used for saving outputs)
2) Config:          Configuration .xlsx file stored under \config
3) PlotOut:         Plotting options for displaying results (PlotMdl for the model structure)
4) Save:            Option for saving results to \results
5) Train, Test:     Training of a new model and testing of a new or stored model

**Data**

1) Format, DatDim:  File format ("xlsx", "csv" or "mat") and dimension of the data (1D, 2D or 3D)
2) DatSep:          Selection of the data (file based, sheet based, ID based, ratio based)
3) Tr, Te, Vl:      Training, testing and validation data, e.g. trFile, teFile and vlFile
4) Inp, Out, Ref:   Lists of inputs, e.g. losses, outputs, e.g. temperatures, and reference temperatures

**Model**

1) Sel:             Models to be used, e.g. selRC or selSS (see [Models](#models))


# Datasets
The toolkit utilizes 1D and 2D datasets, as well as a large dataset for machine and deep learning
applications.

1) Tutorial RC (1D Foster Models) based on FE simulation
2) Tutorial SS (1D State-Space Models) based on FE simulation
3) Tutorial PO (2D POD) based on Matlab PDE generation (\gen)
4) Tutorial ML (Machine Learning) based on Electric Motor Temperature [1] (CC BY-SA 4.0): https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature
5) Tutorial DL (Deep Learning) based on Electric Motor Temperature [1] (CC BY-SA 4.0): https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature

If the user wants to utilize their own datasets, data can be provided in '.csv', '.xlsx', and '.mat' formats at the moment.
Data templates can be found under \data\templates.


# Limitations
Since the toolkit is still under development there are several things that need to be 
improved, are not yet implemented or lack verification with numerical models or measurements.
In the following a list of known issues and limitations is provided:
- MATLAB: numerical discrepancies for default implementation for calculating Gth and Cth matrices for 2D POD method
- MATLAB: thermal structure function has convergence issues (should currently not be used)
- MATLAB: deep learning does not support sequence-to-sequence learning
- Library: several values are typical values or estimates; every part file names its source and its quality
- Model designer: radiation and flow are not calculated and must be included in the heat transfer coefficient
- SF: heat sources that are always driven together cannot be separated by the fit


# Tutorials 
In the following chapter a set of reference results is provided using the 1D and 2D data examples.

## Data Descriptions

### 1D Model Order Reduction
The dataset comprises heat-up curves for a transformer with an E-core configuration, where thermal simulations are based 
on input losses for the primary winding, secondary winding, and core. Corresponding temperature responses are provided as 
output for each of these three components. The winding and core exhibit thermal coupling, with the degree of interaction 
varying depending on the specific operating point. To capture this behavior, measurements are included for three distinct 
operating points (OP1–OP3), reflecting different coupling and loss scenarios.

![trafo.png](docu%2Ffigures%2Ftrafo.png)
Figure 4: Example physical model using a transformer.

### 2D Model Order Reduction
The dataset includes thermal measurements from an insulated metal substrate (IMS) board, where heat is generated by 
two power semiconductor switches. A convective boundary condition is applied at the bottom surface, while all other 
edges are assumed adiabatic. Thermal coupling between the switches occurs through the shared copper layer, with the 
dominant heat flux directed toward the cooling boundary, reflecting realistic heat dissipation paths in power 
electronic modules.

![ims.png](docu%2Ffigures%2Fims.png)
Figure 5: Example physical model using a insulated metal substrate board.

## Results

### 1D-Results
State space models outperform traditional 1D RC (Foster) networks in terms of mean absolute error (MAE), mean squared 
error (MSE), and maximum error when modeling transformer thermal behavior. This is due to the inherent thermal coupling
between primary, secondary, and core losses, which mutually influence temperature distributions. While Foster networks 
fail to capture these interdependencies accurately, state space models inherently incorporate thermal coupling resistances 
and internal power distribution through their matrix structure, leading to more precise and robust temperature predictions.

| Model       | MAE (K) | MSE ($K^2$) | MAX (K) | 
|-------------|---------|-------------|---------|
| RC-Foster   | 17.3    | 336.3       | 22.7    |
| State-Space | 2.02    | 4.28        | 3.06    |

![results1D.png](docu%2Ffigures%2Fresults1D.png)
Figure 6: Error comparison for RC and SS models for the secondary winding.

### 2D-Results
The proposed model accurately captures both temperature and gradient distributions, with the largest temperature errors 
occurring at boundary interfaces and the highest gradient errors appearing at locations with sharp gradient transitions. 
These gradient deviations are directly linked to the thermal conductivity variations within the PCB materials. Temperature 
errors tend to increase in the direction of the heat sources, reflecting the complexity of heat propagation in those regions. 
Despite these challenges, the temporal behavior is well represented, with a maximum absolute error of approximately 1.0 K 
and a steady-state error around 0.2 K, demonstrating the model’s robustness and precision.

| Model  | MAE (K) | MSE ($K^2$) | MAX (K) | 
|--------|---------|-------------|---------|
| POD    | 0.86    | 0.82        | 2.15    |
| SS-POD | 0.64    | 0.41        | 1.75    |

![results2D.PNG](docu%2Ffigures%2Fresults2D.PNG)
Figure 7: Error comparison for POD models for the IMS board at the location of the heat source.


# Development
As failure and mistakes are inextricably linked to human nature, the toolkit is obviously not perfect, 
thus suggestions and constructive feedback are always welcome. If you want to contribute to the TherMOS 
toolkit or spotted any mistake, please contact me via: p.schirmer@herts.ac.uk

## Development Team
Dr. Pascal Schirmer, Dr.-Ing. Peter Schreivogel, Marcel Koenigseder 

## Future Work
The following aspects will be improved in future version:
- Export of the models as C code, FMU, PLECS or SPICE
- Interface to Ansys


# License
TherMOS is licensed in two parts (see `LICENSE`):

- **Simulation toolkit** (MATLAB and Python sources, start scripts, configurations): MIT License.
- **Graphical user interface** (`gui/` and `start_gui.py`): PolyForm Noncommercial License 1.0.0 (`gui/LICENSE`).
  It is free for personal use, research, teaching and public or charitable institutions; any commercial use requires
  a separate written licence from the author.


# Version History
1) v.0.0: (01.04.2025) Initial version of TherMOS
2) v.0.1: (09.06.2025) Adding 3D sPOD approach
3) v.1.0: (07.11.2026) Adding Python version and graphical user interface


# References
[1] W. Kirchgässner, O. Wallscheid and J. Böcker, "Estimating Electric Motor Temperatures With Deep 
Residual Machine Learning," in IEEE Transactions on Power Electronics, vol. 36, no. 7, pp. 7480-7488, 
July 2021, doi: 10.1109/TPEL.2020.3045596
[2] Barabadi, Banafsheh, Satish Kumar, and Yogendra K. Joshi. "Transient heat conduction in on-chip interconnects using 
proper orthogonal decomposition method." Journal of Heat Transfer 139.7 (2017): 072101.
