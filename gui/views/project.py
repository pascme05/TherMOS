#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         project.py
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
Setup page: run settings (formerly start.py, adapter.RUN_FIELDS), input files and the parameters of the run section
shared by all modes.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
from gui import adapter as A
from gui.core import config as conf
from gui.core import dataset, files, forms, present
from gui.views.registry import PAGES
from gui.core.terms import option_lines, tip


import streamlit as st


#######################################################################################################################
# Widgets of the run settings
#######################################################################################################################
def _file(cfg, var, kind, label, help=None):
    opts = files.list_files(kind)
    cur = cfg[A.RUN_SECTION].get(var)
    if cur not in opts:
        opts = [cur] + opts
    cfg[A.RUN_SECTION][var] = st.selectbox(label, opts, index=opts.index(cur), key=forms.wk(f"g|{var}"),
                                           help=help or f"Workbooks in the folder '{A.FOLDERS[kind]}/'.")


def run_field(cfg, var, kind, label, help=None):
    """Widget of one run setting, the value is written into the run section."""
    G = cfg[A.RUN_SECTION]
    if kind.startswith('expert:'):
        if not forms.expert():
            return
        kind = kind[7:]
    if kind == 'text':
        G[var] = st.text_input(label, value=str(G.get(var, '')), key=forms.wk(f"g|{var}"), help=help)
    elif kind == 'toggle':
        v = st.toggle(label, value=bool(G.get(var)), key=forms.wk(f"g|{var}"), help=help)
        G[var] = type(G.get(var, False))(v) if isinstance(G.get(var), (bool, int)) else v
    elif kind == 'int':
        G[var] = int(st.number_input(label, value=int(G.get(var, 0) or 0), step=1, key=forms.wk(f"g|{var}"), help=help))
    elif kind.startswith('file:'):
        _file(cfg, var, kind[5:], label, help)
    elif kind == 'select':
        means = A.RUN_OPTIONS[var]
        opts = list(means)
        cur = G.get(var, opts[0])
        opts = opts if cur in opts else [cur] + opts
        G[var] = st.selectbox(label, opts, index=opts.index(cur), key=forms.wk(f"g|{var}"),
                              format_func=lambda k: means[k][0] if k in means else f"Unknown value ({k})",
                              help=f"{help}\n\n{option_lines(means)}\n\nName in the setup file: `{var}`")


def file_groups(cfg):
    """
    Input files grouped as in adapter.FILE_GROUPS: [(group dict, [RUN_FIELDS entries], active)]; one untitled group
    with all file settings if the adapter defines no groups.
    """
    fields = {f[0]: f for f in A.RUN_FIELDS if f[1].startswith('file:')}
    groups = getattr(A, 'FILE_GROUPS', None)
    if not groups:
        return [({'title': None}, list(fields.values()), True)] if fields else []
    out = []
    for g in groups:
        try:
            active = bool(g['active'](cfg))
        except Exception:
            active = True
        out.append((g, [fields[v] for v in g['fields'] if v in fields], active))
    return out


def active_files(cfg):
    """File settings used with the current configuration (all of them without FILE_GROUPS)."""
    return [f for _, fs, active in file_groups(cfg) if active for f in fs]


def _upload(cfg, fields, key):
    """Upload of a workbook into the folder of one file setting, which then uses it."""
    c1, c2 = st.columns([2, 3])
    with c1:
        var = st.selectbox("For", [f[0] for f in fields], key=f"up|for|{key}",
                           format_func=lambda v: next(f[2] for f in fields if f[0] == v), help=tip("For"))
    kind = next(f[1][5:] for f in fields if f[0] == var)
    with c2:
        up = st.file_uploader("Workbook", type=[e.lstrip('.') for e in A.FILE_EXT], key=f"up|{key}",
                              help=f"The GUI copies the file to {A.FOLDERS[kind]}/ and uses it for this setting.")
    if up is not None and st.session_state.get(f"upd|{key}") != up.file_id:
        st.session_state[f"upd|{key}"] = up.file_id
        cfg[A.RUN_SECTION][var] = files.save_upload(kind, up)
        st.session_state.pop(forms.wk(f"g|{var}"), None)
        st.toast(f"{up.name} stored in {A.FOLDERS[kind]}/", icon=':material/upload:')
        st.rerun()


def _selector():
    """Parameter that selects the active file group (adapter.GROUP_SELECTOR), or None."""
    sel = getattr(A, 'GROUP_SELECTOR', None)
    try:
        return (sel[0], forms.find(*sel)) if sel else None
    except KeyError:
        return None


def files_form(cfg, upload=True):
    """Data form of TherMOS (format, dimension, split, files/sheets/IDs/ratios, channels)."""
    data_form(cfg)


def _lst(v):
    return [] if v is None else (list(v) if isinstance(v, (list, tuple)) else [v])


def _multi(G, var, label, opts, help):
    cur = [c for c in _lst(G.get(var)) if c not in opts]
    G[var] = st.multiselect(label, cur + opts, default=_lst(G.get(var)), key=forms.wk(f"g|{var}"), help=help,
                            accept_new_options=True)


def _single(G, var, label, opts, help, none=None):
    cur = G.get(var)
    cur = '' if cur is None or isinstance(cur, (list, tuple)) else cur
    opts = ([''] if none else []) + opts
    opts = opts if cur in opts else [cur] + opts
    if none:
        help = help + f" Empty: {none}."
    G[var] = st.selectbox(label, opts, index=opts.index(cur), key=forms.wk(f"g|{var}"), help=help, accept_new_options=True,
                          format_func=lambda v: '(none)' if v == '' else str(v))


def _deps(G, cols):
    """Dependence variables (at most two): stored as one name or as a list of two."""
    cur = G.get('dep')
    cur = [v.strip() for v in str(cur or '').replace(',', ';').split(';') if v.strip()] \
        if not isinstance(cur, (list, tuple)) else [str(v) for v in cur]
    opts = [c for c in cur if c not in cols] + list(cols)
    sel = st.multiselect("Dependence variables", opts, default=cur, key=forms.wk("g|dep"), max_selections=2,
                         accept_new_options=True,
                         help="Measured values that change a resistance, for example the volume flow. You can choose two. The "
                              "training data must change both of them separately. Switch the dependence on under "
                              "*Parameters*. Empty: all resistances are constant.")
    G['dep'] = '' if len(sel) == 0 else (sel[0] if len(sel) == 1 else list(sel))


def _ints(G, var, label, help):
    txt = st.text_input(label, value=', '.join(str(int(v)) for v in _lst(G.get(var))), key=forms.wk(f"g|{var}"), help=help)
    try:
        G[var] = [int(float(v)) for v in txt.replace(';', ',').split(',') if v.strip()]
    except ValueError:
        st.warning(f"{label}: write whole numbers with commas, for example 1, 2, 5.")


def data_form(cfg):
    """Data settings of setup (formerly the 'Data' block of start.py)."""
    G = cfg[A.RUN_SECTION]
    c = st.columns(3)
    with c[0]:
        G['format'] = st.segmented_control("Format", ['mat', 'xlsx'], default=G.get('format', 'mat'), key=forms.wk("g|format"),
                                           help="File type of the data. mat: MATLAB file. xlsx: Excel workbook with one record on "
                                                "each sheet.") or G.get('format', 'mat')
    with c[1]:
        dims = {1: '1D signals', 2: '2D field', 3: '3D field'}
        G['datDim'] = st.segmented_control("Dimension", list(dims), default=int(G.get('datDim', 1)), key=forms.wk("g|datDim"),
                                           format_func=dims.get, help="Kind of data in the file. 1D: losses and temperatures over time. "
                                           "2D or 3D: temperature fields, only for the models PO, PS and KR.") or 1
    with c[2]:
        seps = {1: 'File', 2: 'Sheet', 3: 'ID', 4: 'Ratio'}
        G['datSep'] = st.segmented_control("Split by", list(seps), default=int(G.get('datSep', 1)), key=forms.wk("g|datSep"),
                                           format_func=seps.get, help="How the toolkit separates the data for training and test. File: "
                                           "one file for each. Sheet: sheets of one workbook. ID: numbers in the column "
                                           "`id`. Ratio: shares of one file.") or 1
    fmt, sep = G['format'], int(G['datSep'])
    names = dataset.files(fmt)
    hf = f"Files (.{fmt}) in the folder data/ and its subfolders."

    # Files
    st.markdown("**Files**")
    c = st.columns(3)
    with c[0]:
        _multi(G, 'trFile', "Training", names, hf)
    with c[1]:
        _multi(G, 'vlFile', "Validation", names, hf + " They stop the training at the right time. Empty: uses the training data.")
    with c[2]:
        _single(G, 'teFile', "Test", names, hf, none="uses the training data for the test")
    teName = G['teFile'] or (_lst(G.get('trFile')) or [''])[0]
    inf = dataset.info(teName, fmt)
    if inf['kind'] in ('missing', 'error'):
        st.warning(f"Data set '{teName}.{fmt}' not found under data/ — the run will stop.")
    elif inf['kind'] != '1D' and int(G['datDim']) == 1:
        st.info(f"'{teName}' is a {inf['kind']} field: set Dimension to {inf['kind']} for PO/PS/KR.")
    elif inf['kind'] == '1D' and int(G['datDim']) > 1:
        st.warning(f"'{teName}' contains 1D signals, but Dimension is {G['datDim']}D.")

    # Sheets, IDs, ratio
    if sep == 2:
        st.markdown("**Sheets**")
        sh = inf.get('sheets', [])
        c = st.columns(3)
        with c[0]:
            _multi(G, 'trSheet', "Training", sh, "Sheets of the training files.")
        with c[1]:
            _multi(G, 'vlSheet', "Validation", sh, "Sheets of the validation files. Empty: uses the training sheets.")
        with c[2]:
            _single(G, 'teSheet', "Test", sh, "Sheet of the test file.", none="uses the training data for the test")
    elif sep == 3:
        st.markdown("**Profile IDs**")
        ids = inf.get('ids', [])
        if ids:
            st.caption(f"IDs in '{teName}': {', '.join(map(str, ids[:60]))}{' …' if len(ids) > 60 else ''}")
        c = st.columns(3)
        with c[0]:
            _ints(G, 'trID', "Training", "Numbers of the records with commas. Empty: all records that the other two fields do not use.")
        with c[1]:
            _ints(G, 'vlID', "Validation", "Numbers of the records with commas.")
        with c[2]:
            _ints(G, 'teID', "Test", "Numbers of the records with commas.")
    elif sep == 4:
        c = st.columns(2)
        with c[0]:
            G['rTr'] = st.slider("Training share", 0.1, 0.95, float(G.get('rTr', 0.7)), 0.05, key=forms.wk("g|rTr"),
                                 help="Share of the samples for the training. The toolkit uses the rest for the test.")
        with c[1]:
            G['rVl'] = st.slider("Validation share (of training)", 0.0, 0.5, float(G.get('rVl', 0.2)), 0.05,
                                 key=forms.wk("g|rVl"), help="Share of the training samples for the validation. The training does not see them.")

    # Channels
    if int(G['datDim']) == 1:
        st.markdown("**Channels**")
        cols = [x for x in inf.get('cols', []) if x not in ('time', 'time_id', 'id')]
        c = [*st.columns(2, gap='medium'), *st.columns(2, gap='medium')]
        with c[0]:
            _multi(G, 'inp', "Inputs (losses)", cols, "Columns that heat the part, usually losses in W.")
        with c[1]:
            _multi(G, 'out', "Outputs (temperatures)", cols, "Columns with the temperatures that the model predicts, in °C.")
        with c[2]:
            _multi(G, 'ref', "References", cols, "Temperature to which the heat flows, usually the coolant. Choose one "
                                                 "for each output. *Start value: Reference channel* uses them.")
        with c[3]:
            _deps(G, cols)
        miss = [x for x in _lst(G['inp']) + _lst(G['out']) if cols and x not in cols]
        if miss:
            st.warning(f"Not in '{teName}': {', '.join(map(str, miss))}")


#######################################################################################################################
# Page
#######################################################################################################################
def page():
    cfg = forms.cfg()
    st.title("Setup")
    st.caption("Choose the data and the name of the run here. Then open a model.")

    with present.box("Start from a ready setup", "The setup replaces the present settings.", 'rocket_launch'):
        c1, c2 = st.columns([3, 1], vertical_alignment='bottom')
        names = [n for n in conf.list_configs() if n != 'default']
        pick = c1.selectbox("Setup file", names, key=forms.wk('sb|script'),
                            help="Ready setups from the start files and the folder setup/.")
        if c2.button("Load", icon=':material/download:', width='stretch', key=forms.wk('sb|scriptload')):
            forms.set_config(conf.read_config(pick), pick)
            st.toast(f"Setup '{pick}' loaded", icon=':material/check:')
            st.rerun()

    with present.box("Run", "Name of the run, its figures and its steps.", 'badge'):
        fields = [f for f in A.RUN_FIELDS if not f[1].startswith('file:') and (forms.expert() or 'expert' not in f[1])]
        toggles = [f for f in fields if f[1].endswith('toggle')]
        for group in ([f for f in fields if f not in toggles], toggles):
            for i in range(0, len(group), 3):
                for c, f in zip(st.columns(3, gap='medium', vertical_alignment='bottom'), group[i:i + 3]):
                    with c:
                        run_field(cfg, *f)

    with present.box("Data", "Files for training and test, and the columns that the model uses.", 'database'):
        data_form(cfg)

    if any(p['var'] not in A.RUN for p in forms.schema().get(A.RUN_SECTION, [])):
        forms.section(A.RUN_SECTION, cols=4)

    with present.box("Models", "Each model has its own page. All models use the data above.", 'model_training'):
        for i in range(0, len(A.MODES), 4):
            for c, (m, d) in zip(st.columns(4, gap='medium'), list(A.MODES.items())[i:i + 4]):
                with c:
                    if m in PAGES:
                        st.page_link(PAGES[m], label=f"**{m} · {d['title']}**")
                    st.caption(f"{d['text']} {d['use']}")
