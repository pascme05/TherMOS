#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         adapter.py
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
Connection of the GUI to TherMOS. This is the only file (together with gui/core/help.py) that is specific to the
toolkit: names, config workbook sheets, run settings of start.py, operating modes (one per model family), input
folders and the call of the simulation. All other GUI modules are generic and read their settings from here.

TherMOS specifics:
    - setup is flat (setup['name'], setup['trFile'], setup['selPO'], ...); the GUI keeps it in cfg['Run'].
    - the config workbook (Exp, Dat, Mdl, Par) is read by loadPara inside main → FEED = 'xlsx'.
    - one mode per model: the mode sets its own sel flag (with its sub-mode value) and all others to 0.
    - main saves and closes its figures (saveFigs); during a GUI run the figures are kept open for the gallery.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import contextlib
import copy
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#######################################################################################################################
# Names
#######################################################################################################################
NAME = 'TherMOS'                                                      # short name (page title, JSON meta)
TITLE = 'Thermal Model Order Reduction and Simulation'                # full name (Setup page)
COPYRIGHT = '© 2024–2026 Dr. Pascal A. Schirmer · GUI: PolyForm Noncommercial 1.0.0 · toolkit: MIT'  # page footer
TAGLINE = "Set up the data here, then open a model in the sidebar. Every model order reduction is one mode; the " \
          "Theory & Tools section has the loss and thermal stack calculators, the MOR principles and the board " \
          "designer. Parameters are stored as JSON config (sidebar), the data are read from data/."
SRC_PATHS = ['']                                                      # added to sys.path (relative to ROOT)
LOGO = 'gui/assets/logo.png'                                          # sidebar logo, logo_icon.png = browser tab
DOC = 'README.md'                                                     # user guide shown on the Documentation page

#######################################################################################################################
# Config workbook (Name | Category | Description | Variable | Type | Value | Unit)
#######################################################################################################################
CONFIG_DIR = 'config/gui'                                             # JSON configs of the GUI and _gui_run_<process>.xlsx
CONFIG_WORKBOOK = 'config/default/default.xlsx'                       # source of schema and defaults (= start.py)
SHEETS = {
    'Exp': ('Exp', True),
    'Dat': ('Dat', True),
    'Mdl': ('Mdl', True),
    'Par': ('Par', True),
}
def _ints():
    """Parameters with Type 'integer'/'integer+' in the template workbook (TherMOS workbooks have a Type column)."""
    try:
        import openpyxl
        wb = openpyxl.load_workbook(os.path.join(ROOT, CONFIG_WORKBOOK), read_only=True, data_only=True)
        out = set()
        for sheet, (section, _) in SHEETS.items():
            for r in wb[sheet].iter_rows(min_row=2, values_only=True):
                if len(r) > 4 and r[3] and str(r[4]).startswith('integer'):
                    out.add((section, str(r[1] or section), str(r[3])))
        return out
    except Exception:
        return set()


INTS = _ints()                                                        # {(section, cat, var)} forced integer
STRS = {('Mdl', 'pinn', 'PvEq'), ('Mdl', 'pinn', 'const'),           # {(section, cat, var)} forced text
        ('Mdl', 'rc', 'depLaw'), ('Mdl', 'sf', 'depLaw')}            # one law per variable, e.g. '2;1'
NO_OPTIONS = {('Mdl', 'dl', 'seq')}                                   # descriptions enumerate cases, value continuous
OPTIONAL = set()                                                      # empty value allowed
OPTIONS = {('Dat', 'gen', 'dOut'): {3: '3-dimensional'}}                         # options the code accepts beyond the workbook
LABELS = {}                                                           # {(section, cat, var): name} if Name is empty
PERCENT_AS_FRACTION = True                                            # unit '%': stored 0.05, shown 5 %; False: 5

#######################################################################################################################
# Run settings (formerly start.py)
#######################################################################################################################
RUN_SECTION = 'Run'                                                   # section of the GUI config holding setup
CONFIG_VAR = 'config'                                                 # run setting naming the config workbook
MODE_VAR = 'mode'                                                     # run setting of the operating mode
SEL = {'RC': 'selRC', 'SS': 'selSS', 'SF': 'selSF', 'PO': 'selPO', 'PS': 'selPS', 'KR': 'selKR', 'ML': 'selML',
       'DL': 'selDL', 'PI': 'selPI'}
RUN = {'user': 'Pascal Schirmer', 'name': 'default', 'config': '/default/default', 'mode': 'SS',
       'plotOut': 1, 'plotMdl': 0, 'featRank': 0, 'save': 0, 'train': 1, 'test': 1,
       'format': 'mat', 'datDim': 1, 'datSep': 1,
       'trFile': ['default'], 'teFile': 'default', 'vlFile': ['default'],
       'trSheet': ['train-1', 'train-2', 'train-3'], 'teSheet': 'test', 'vlSheet': ['val'],
       'trID': [], 'teID': [], 'vlID': [], 'rTr': 0.7, 'rVl': 0.2,
       'inp': ['P1', 'P2', 'P3'], 'out': ['T1', 'T2', 'T3'], 'ref': ['R1', 'R2', 'R3'], 'dep': '', 'plotLog': 2,
       'selRC': 1, 'selSS': 1, 'selSF': 2, 'selPO': 1, 'selPS': 1, 'selKR': 1, 'selML': 1, 'selDL': 1, 'selPI': 3,
       'featRoll': 0, 'EWMA': [5, 50], 'EWMS': [5, 50], 'legacy': 0, 'small': 0, 'smallErr': 1.0, 'smallEp': 5, 'export': 0,
       'archDL': None, 'archPI': None, 'physPI': None}
# (var, kind, label, help): kind 'text', 'toggle', 'int', 'select' (words in RUN_OPTIONS), 'expert:<kind>'; the data settings
# (files, sheets, IDs, ratios, channels) have their own form on the Setup page (gui/views/project.py)
RUN_FIELDS = [
    ('name', 'text', "Simulation name", "Name of the run. The toolkit writes the figures to results/<name>/ and the model to "
                                        "mdl/. A second run with the same name replaces the first one."),
    ('user', 'text', "User", "Your name. The toolkit prints it in the log."),
    ('plotOut', 'select', "Figures of the temperatures", "How many figures show the predicted temperatures."),
    ('plotLog', 'select', "Time axis", "Scale of the time axis in the figures."),
    ('legacy', 'select', "Numerics", "Which numerics the toolkit uses. Keep *Corrected* for new work. The README lists the "
                                     "main differences."),
    ('save', 'toggle', "Save the results", "Writes the results to results/<name>/. The page *Results* needs these files."),
    ('plotMdl', 'toggle', "Figures of the model", "Shows the model itself, for example the RC pairs or the patterns."),
    ('export', 'toggle', "Write the parameters as CSV", "Writes the numbers of the model to results/<name>/. The results also "
                                                        "have a button for them."),
    ('train', 'toggle', "Train the model", "On: the toolkit fits a new model. Off: it loads the model of an earlier run with "
                                           "this name."),
    ('test', 'toggle', "Test the model", "Predicts the test data and calculates the error."),
    ('featRank', 'expert:toggle', "Rank the inputs", "Shows which input has the largest effect on the temperature."),
    ('featRoll', 'expert:toggle', "Moving averages as inputs", "Adds moving averages of the inputs. They give ML and DL models "
                                                               "a memory of slow heating."),
]
RUN_OPTIONS = {                                                       # variable -> {value: (word, meaning)}
    'plotOut': {0: ("None", "no figure"), 1: ("One for all", "all temperatures in one figure"),
                2: ("One for each", "one figure for each temperature")},
    'plotLog': {0: ("Linear", "equal distance for equal times"), 1: ("Logarithmic", "equal distance for each decade"),
                2: ("Automatic", "logarithmic for log-spaced times over more than 2 decades")},
    'legacy': {0: ("Corrected", "the Python version without the known errors of the MATLAB version"),
               1: ("As in MATLAB", "gives the same results as the MATLAB version")},
}
FIELD_MODES = ('PO', 'PS', 'KR')                                      # models of complete temperature fields
DATA_FIELDS = ('format', 'datDim', 'datSep', 'trFile', 'teFile', 'vlFile', 'trSheet', 'teSheet', 'vlSheet', 'trID',
               'teID', 'vlID', 'rTr', 'rVl', 'inp', 'out', 'ref', 'dep')

#######################################################################################################################
# Operating modes
#######################################################################################################################
# mode -> title, config section of its parameters, extra sections, icon, what it is, when to use it, model variant (run setting,
# options) 'pick',
# Mdl categories shown in its Parameters view, default setup script (run settings + config of the mode)
MODES = {
    'RC': dict(title='RC network (Foster)', section='Mdl', extra=['Exp', 'Par'], icon=':material/electrical_services:',
               text="One chain of RC pairs for each temperature.",
               use="Good for step responses at one operating point. The fit takes seconds. You can read each resistance "
                   "and each time constant.",
               cats=['gen', 'rc'], script='setup/tutorial/tutorial_RC.py'),
    'SS': dict(title='State space', section='Mdl', extra=['Exp', 'Par'], icon=':material/linear_scale:',
               text="One linear model for all temperatures.",
               use="Good for several parts that heat each other. The fit takes seconds. The numbers of the model have no "
                   "physical meaning.",
               cats=['gen', 'ss'], script='setup/tutorial/tutorial_SS.py'),
    'SF': dict(title='Nodal network (SF)', section='Mdl', extra=['Exp', 'Par'], icon=':material/hub:',
               text="A network with one RC ladder for each heat source.",
               use="Good for chips that heat each other, with any load. You can read all resistances, also those between "
                   "the chips.",
               pick=('selSF', {2: 'Coupled Cauer network', 1: 'Nodal Foster (single-source experiments)'}),
               cats=['gen', 'rc', 'sf'], script='setup/startRth.py'),
    'PO': dict(title='POD-Galerkin (2D)', section='Mdl', extra=['Dat', 'Exp'], icon=':material/grid_on:',
               text="A few typical temperature patterns with the heat equation.",
               use="Good for full 2D temperature maps. The data must contain the material values and all heat sinks.",
               cats=['gen', 'pod'], script='setup/tutorial/tutorial_PO.py'),
    'PS': dict(title='POD state space (2D/3D)', section='Mdl', extra=['Dat', 'Exp'], icon=':material/view_in_ar:',
               text="A few typical temperature patterns with a linear model.",
               use="Good for 2D and 3D temperature maps. It needs no material values.",
               pick=('selPS', {1: '2D field', 2: '3D field'}), cats=['gen', 'pod', 'ss'], script='setup/start3D.py'),
    'KR': dict(title='Krylov reduction (2D/3D)', section='Mdl', extra=['Dat', 'Exp'], icon=':material/compress:',
               text="A small model straight from the thermal matrices of a board.",
               use="Good for boards from the board designer. It needs no temperatures and is ready in less than a second.",
               cats=['kr'], script='setup/tutorial/tutorial_KR.py'),
    'ML': dict(title='Machine learning', section='Mdl', extra=['Exp', 'Par'], icon=':material/scatter_plot:',
               text="A curve from the losses to the temperature.",
               use="Good for a quick comparison. The model has no memory. Switch on *Moving averages as inputs* for slow "
                   "heating.",
               pick=('selML', {1: 'Linear regression', 2: 'Regression tree', 3: 'Support vector regression',
                              4: 'Gaussian process', 5: 'Ensemble', 6: 'Neural network (MLP)'}),
               cats=['gen', 'knn', 'dt', 'svm', 'gpr', 'en', 'nn'], script='setup/tutorial/tutorial_ML.py'),
    'DL': dict(title='Deep learning', section='Mdl', extra=['Exp', 'Par'], icon=':material/neurology:',
               text="A neural network that learns from past samples.",
               use="Good for long records with many operating points. The training takes minutes to hours.",
               pick=('selDL', {1: 'CNN', 2: 'LSTM', 3: 'CNN + LSTM'}), cats=['gen', 'dl'],
               script='setup/tutorial/tutorial_DL.py'),
    'PI': dict(title='Physics-informed DL', section='Mdl', extra=['Exp', 'Par'], icon=':material/science:',
               text="A neural network that also follows the heat balance.",
               use="Good if you have few measured records. The physics helps outside the training data.",
               pick=('selPI', {1: 'CNN', 2: 'LSTM', 3: 'CNN + LSTM'}), cats=['gen', 'dl'],
               script='setup/tutorial/tutorial_PI.py'),
}

#######################################################################################################################
# Theory & Tools (gui/views/tools/<module>.py with page()): url -> (module, title, icon)
#######################################################################################################################
TOOLS = {
    'tools-library': ('library', 'Library', ':material/inventory_2:'),
    'tools-losses': ('losses', 'Power losses', ':material/bolt:'),
    'tools-thermal': ('thermal', 'Thermal stack', ':material/thermostat:'),
    'tools-hand': ('handcalc', 'Hand calculator', ':material/calculate:'),
    'tools-networks': ('networks', 'Thermal networks', ':material/account_tree:'),
    'tools-mor': ('mor', 'MOR & POD', ':material/compress:'),
    'tools-numerics': ('numerics', 'Numerics', ':material/functions:'),
    'tools-nn': ('nn', 'Neural networks', ':material/neurology:'),
    'tools-board': ('board', 'Board designer', ':material/developer_board:'),
}
TEST_PAGES = {u: f"from gui.views.tools import {m}; {m}.page()" for u, (m, _, _) in TOOLS.items()}
TEST_PAGES['compare'] = "from gui.views import compare; compare.page()"
TEST_PAGES['designer'] = "from gui.views import designer; designer.page()"
TEST_PAGES['simple-designer'] = "from gui.simple import design; design.page()"
TEST_PAGES['simple-study'] = "from gui.simple import study; study.page()"
TEST_PAGES['study'] = "from gui.views import study; study.page()"

#######################################################################################################################
# Files
#######################################################################################################################
FOLDERS = {'data': 'data'}                                            # input data (searched recursively)
FILE_EXT = ('.mat', '.xlsx')
FILE_GROUPS = []
GROUP_SELECTOR = None
RESULTS_DIR = 'results'
RESULT_PROJECTS = True                                                # results/<name>/gui_<mode>


def _safe(name):
    return ''.join('_' if c in '<>:"/\\|?*' else c for c in str(name).strip()) or 'default'


def results_root(cfg):
    """Results folder of the simulation (results/<name>, the toolkit stores its figures there)."""
    return os.path.join(ROOT, RESULTS_DIR, _safe(cfg[RUN_SECTION].get('name', 'default')))


def run_folders(cfg, mode):
    """Folder of a GUI run: results/<name>/gui_<mode> (one per model, the latest run is kept)."""
    f = os.path.join(results_root(cfg), 'gui_' + str(mode))
    os.makedirs(f, exist_ok=True)
    return [f]


def data_files():
    """Data sets under data/ as names relative to data/ without extension (as accepted by the DataLoader)."""
    out = []
    base = os.path.join(ROOT, 'data')
    for r, _, fs in os.walk(base):
        for f in fs:
            n, e = os.path.splitext(f)
            if e.lower() in FILE_EXT and not f.startswith('~$'):
                out.append((os.path.relpath(os.path.join(r, n), base).replace(os.sep, '/'), e.lower()[1:]))
    return sorted(out)


#######################################################################################################################
# Ready-made configs from the setup scripts
#######################################################################################################################
def script_setup(script):
    """setup dict of a start/setup script (executed without calling main)."""
    import runpy
    cwd = os.getcwd()
    try:
        os.chdir(ROOT)
        g = runpy.run_path(os.path.join(ROOT, script), run_name='gui')
    finally:
        os.chdir(cwd)
    return copy.deepcopy(g['setup'])


def _scripts():
    out = {}
    for d in ['setup', 'setup/tutorial', 'setup/journal', 'setup/lecture', 'setup/other']:
        folder = os.path.join(ROOT, d)
        for f in sorted(os.listdir(folder)):
            if f.endswith('.py'):
                out[os.path.splitext(f)[0]] = os.path.join(d, f).replace(os.sep, '/')
    return out


SCRIPTS = _scripts()                                                  # name -> setup script


def mode_of(setup):
    """Mode of a setup script: first active model."""
    return next((m for m, s in SEL.items() if setup.get(s, 0)), 'SS')


def run_settings(setup):
    """Run settings of the GUI from a setup dict (sel values kept as sub-mode of the active model)."""
    G = {k: copy.deepcopy(v) for k, v in setup.items() if k in RUN}
    G['mode'] = mode_of(setup)
    for m, s in SEL.items():
        G[s] = setup.get(s) or RUN[s]
    return G


def _extra():
    out = {}
    for name, script in SCRIPTS.items():
        try:
            s = script_setup(script)
        except Exception as e:                                        # scripts with missing data still give a setup
            print(f"WARN: {script} skipped ({e})")
            continue
        wb = 'config/' + str(s['config']).strip('/').replace('\\', '/') + '.xlsx'
        if os.path.isfile(os.path.join(ROOT, wb)):
            out[name] = (wb, run_settings(s))
    return out


class _Lazy(dict):
    """EXTRA_CONFIGS is only evaluated by build_schema (executing all scripts is slow)."""
    def items(self):
        if not dict.__len__(self):
            self.update(_extra())
        return dict.items(self)


EXTRA_CONFIGS = _Lazy()

#######################################################################################################################
# Toolkit
#######################################################################################################################
FEED = 'xlsx'


def init_setup():
    """Empty setup of the toolkit (start.py starts from {})."""
    return {RUN_SECTION: {}}


def paths():
    """Path variable of the toolkit (repo root, initPath uses os.getcwd() without argument)."""
    from src.py.general.initPath import initPath
    return initPath(ROOT)


def cast(setup):
    return setup


def flat_setup(setup, mode):
    """Flat TherMOS setup of a GUI setup: only the model of the mode is active."""
    G = copy.deepcopy(setup[RUN_SECTION])
    for m, s in SEL.items():
        G[s] = (int(G.get(s) or 1) if m == mode else 0)
    if str(G.get('config', '')).strip('/').startswith('_gui_run'):
        G['config'] = '/gui/' + G['config'].strip('/')
    for k in ('mode', 'limT', 'errT'):                                # GUI only: rating of the answer (Simple view)
        G.pop(k, None)
    return G


def run(setup, path, mode):
    """Runs main() with the model of the mode; the figures are kept open for the GUI gallery."""
    import matplotlib.pyplot as plt
    import src.py.main as M
    save = M.saveFigs

    def keep(s, p, dpi=150):
        close = plt.close
        plt.close = lambda *a, **k: None
        try:
            return save(s, p, dpi)
        finally:
            plt.close = close

    M.saveFigs = keep
    try:
        return M.main(flat_setup(setup, mode), path)
    finally:
        M.saveFigs = save


def _thin(a, n=2000):
    a = np.asarray(a)
    if a.ndim == 0 or len(a) <= n:
        return a
    return a[::int(np.ceil(len(a) / n))]


def compact_range(rng):
    """Range of the training and test data without the sample masks."""
    return {k: v for k, v in rng.items() if k not in ('out', 'new', 'high')}


def compact(data, mode):
    """Part of the results stored with a run (gui_run.pkl): metrics, thinned predictions, small model data."""
    if not isinstance(data, dict):
        return data
    out = {'results': copy.deepcopy(data.get('results')), 'pred': {}, 'grt': {}, 'mdls': {}, 'small': data.get('small') or {},
           'export': data.get('export') or {}, 'range': None, 'kB': data.get('kB') or {}}
    for tag, p in (data.get('pred') or {}).items():
        g = data['grt'][tag]
        y = np.asarray(g['y'])
        nodes = y.reshape(len(y), -1).shape[1]
        n = 2000 if nodes <= 50 else max(10, min(200, int(2e7 // (8 * 2 * max(nodes, 1)))))   # fields: ≤ 160 MB
        step = max(1, int(np.ceil(len(y) / n)))
        out['pred'][tag] = {'y': np.asarray(p['y'])[::step], 'Ts': g.get('Ts', 1) * step,
                            'chOut': list(p.get('chOut', [])), 'new': bool(p.get('new', False))}
        if p.get('far') is not None:                                  # samples outside the trained range
            out['pred'][tag]['far'] = np.asarray(p['far'])[::step]
        D = g.get('Data')
        D = {k: v for k, v in D.items() if k in ('geo', 'k', 'rho', 'Cp', 'hc', 'dx', 'dy', 'dz', 'Lx', 'Ly', 'Lz')} \
            if isinstance(D, dict) else None
        tt = np.asarray(g.get('t', []), dtype=float).ravel()
        out['grt'][tag] = {'y': y[::step], 'Ts': g.get('Ts', 1) * step, 'Data': D, 'uni': g.get('uni', True),
                           'src': g.get('src', 'test'), 't': tt[::step] if len(tt) == len(y) else None}
    if data.get('range'):
        out['range'] = compact_range(data['range'])
    for tag, m in (data.get('mdls') or {}).items():
        out['mdls'][tag] = {k: v for k, v in m.items() if isinstance(v, (int, float, str, list, np.ndarray, dict,
                                                                         np.integer, np.floating))}
    return out


@contextlib.contextmanager
def session():
    """Context of a run (warnings off, as in the start scripts)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield
