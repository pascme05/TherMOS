#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         exports
# Date:         30.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Export of the model parameters in the GUI: one download button (CSV; a ZIP file if the model needs several tables) and the
explanation of the columns. The tables are made by src/py/general/exportPara.py and stored with every run.
Functions:  tables(run):        ({file name: table}, reason if there is no table)
            button(run, key):   download button or the reason
            view(run, key):     tab 'Export' of the Expert view
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui.core.style import table
from gui.core.viz_inputs import arrow_safe

# ==============================================================================
# External
# ==============================================================================
import io
import zipfile

import pandas as pd
import streamlit as st

HEAD = ("How do I use the model in another program?", "All numbers of the model as a table for Excel, MATLAB or Python.", 'download')
COLS = [('parameter', "Name of the number, for example R or C."), ('row', "Row in the matrix (starts at 1), or the name of the output or heat source."),
        ('column', "Column in the matrix (starts at 1), or the name of the input, RC pair or stage."), ('value', "The number."),
        ('unit', "Unit of the number."), ('meaning', "What the number describes and how the model uses it.")]


#######################################################################################################################
# Functions
#######################################################################################################################
def tables(run):
    data, name = run.get('data') or {}, str(((run.get('setup') or {}).get('Run') or {}).get('name') or 'model')
    ex = data.get('export') or {}
    if not ex:
        return {}, "This run holds no table of the parameters. Run the model again to get it."
    T = {f"{name}_{tag}_{k}.csv": df for tag, v in ex.items() for k, df in (v.get('tables') or {}).items()}
    return T, ' '.join(v['note'] for v in ex.values() if v.get('note'))


def _csv(df):
    return df.to_csv(index=False).encode('utf-8-sig')


def button(run, key, primary=False):
    T, note = tables(run)
    if not T:
        st.markdown(f":gray[{note}]")
        return
    name, blob, mime = next(iter(T)), None, 'text/csv'
    if len(T) == 1:
        blob = _csv(T[name])
    else:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
            for k, df in T.items():
                z.writestr(k, _csv(df))
        name, blob, mime = name.rsplit('_', 1)[0] + '.zip', buf.getvalue(), 'application/zip'
    st.download_button("Parameters as CSV", blob, file_name=name, mime=mime,
                       icon=':material/download:', key=f"{key}|csv", type='primary' if primary else 'secondary', on_click='ignore',
                       help="Saves all numbers of the model. Every row holds one number with its unit and its meaning." +
                       (f" The model has {len(T)} tables, so you get a ZIP file." if len(T) > 1 else ""))


def view(run, key):
    T, note = tables(run)
    button(run, key, True)
    if not T:
        return
    if note:
        st.caption(note)
    for (name, df), tab in zip(T.items(), st.tabs(list(T)) if len(T) > 1 else [st.container()]):
        with tab:
            table(arrow_safe(df.head(200)), hide_index=True, height=320)
            if len(df) > 200:
                st.caption(f"First 200 of {len(df):,} rows.")
    with st.expander("Columns of the table"):
        table(pd.DataFrame(COLS, columns=['Column', 'Meaning']), hide_index=True)


def interpret(run):
    T, note = tables(run)
    if not T:
        return [note]
    df = next(iter(T.values()))
    n = int(df['value'].notna().sum()) if 'value' in df.columns else len(df)
    out = [f"The table holds {n:,} numbers. With them you can calculate the temperature without this toolkit."]
    if 'parameter' in df.columns:
        P = list(dict.fromkeys(str(p) for p in df['parameter']))
        out.append(f"Parameters: {', '.join(P[0:12])}{' and more' if len(P) > 12 else ''}. The column *meaning* says how to use each of them.")
    out.append("The numbers belong to the time step and the units of the training data.")
    return out


#######################################################################################################################
# References
#######################################################################################################################
