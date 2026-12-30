#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         test_terms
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
Checks the words of the GUI: every input has an explanation, the sentences are short, the options are words without a
number in front, and the word list agrees with the config workbook.
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# Internal
# ==============================================================================
from gui import adapter as A
from gui.core import forms, terms
from gui.core.config import ROOT, load_schema
from src.tests.eq_symbols import missing

# ==============================================================================
# External
# ==============================================================================
import ast
import glob
import os
import re

import pytest

#######################################################################################################################
# Settings
#######################################################################################################################
WORDS = 20                                                                     # largest number of words in a sentence
WIDGETS = {'selectbox', 'number_input', 'slider', 'select_slider', 'toggle', 'checkbox', 'text_input', 'text_area',
           'multiselect', 'radio', 'segmented_control', 'file_uploader', 'num'}
FILES = [f for f in glob.glob(os.path.join(ROOT, 'gui', '**', '*.py'), recursive=True) if 'look' not in f]


#######################################################################################################################
# Functions
#######################################################################################################################
def long_sentences(text):
    """Sentences of a text with too many words; code, bold marks and list marks do not count."""
    text = re.sub(r'`[^`]*`|\*|\b(\d)\.(\d)', 'x', text)
    out = re.split(r'(?<=[.!?:;])\s+|\n+', text)
    return [s for s in out if len(re.findall(r'\w[\w.,/%°-]*', s)) > WORDS]


def literal(node):
    """Text of a string in the code; the calculated parts of an f-string count as one word."""
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.JoinedStr):
        return ''.join(str(v.value) if isinstance(v, ast.Constant) else 'x' for v in node.values)
    if isinstance(node, ast.BinOp):
        return literal(node.left) + literal(node.right)
    return ''


def calls(file):
    """(call, keywords) of all inputs in a file."""
    for n in ast.walk(ast.parse(open(file, encoding='utf-8').read())):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in WIDGETS:
            yield n, {k.arg: k.value for k in n.keywords}


#######################################################################################################################
# Tests
#######################################################################################################################
def test_list_matches_workbook():
    raw = {f"{s}.{p['cat']}.{p['var']}": p for s, ps in __import__('json').load(
        open(os.path.join(ROOT, 'gui', 'schema.json'), encoding='utf-8')).items() for p in ps}
    assert set(raw) == set(terms.PARAMS)
    for k, p in raw.items():
        assert {str(o) for o in p['options'] or {}} == {str(o) for o in terms.PARAMS[k][2]}, k


def test_options_are_words():
    texts = [w for ps in load_schema().values() for p in ps for w in (p['options'] or {}).values()]
    texts += [w for o in A.RUN_OPTIONS.values() for w, _ in o.values()]
    texts += [w for d in A.MODES.values() if d.get('pick') for w in d['pick'][1].values()]
    assert texts and not [t for t in texts if re.match(r'\s*(\d+\s*[):.=]|\d+$)', t)]


def test_no_number_in_front():
    """No selector builds its text as 'number) word'."""
    for f in FILES:
        for n, kw in calls(f):
            if 'format_func' in kw:
                assert not re.search(r"(^|\s)\{\}\s*[):]", literal_of(kw['format_func'])), (f, n.lineno)


def literal_of(node):
    """Source of the f-strings inside a node with {} for the calculated parts."""
    return ' '.join(''.join(str(v.value) if isinstance(v, ast.Constant) else '{}' for v in j.values)
                    for j in ast.walk(node) if isinstance(j, ast.JoinedStr))


@pytest.mark.parametrize('file', FILES, ids=lambda f: os.path.relpath(f, ROOT))
def test_inputs_have_help(file):
    miss = [n.lineno for n, kw in calls(file) if 'help' not in kw
            and getattr(kw.get('label_visibility'), 'value', '') != 'collapsed'
            and not (n.func.attr == 'num' and len(n.args) > 4)
            and None not in kw]                                               # **kw passes the explanation on
    assert not miss, f"no explanation in lines {miss}"


def test_sentences_are_short():
    bad = [(k, s) for k, (_, t, o) in terms.PARAMS.items() for x in [t] + [m for _, m in o.values()]
           for s in long_sentences(x)]
    bad += [(k, s) for k, t in terms.TERMS.items() for s in long_sentences(t)]
    bad += [(v, s) for v, _, _, t in A.RUN_FIELDS for s in long_sentences(t)]
    for f in FILES:
        bad += [(os.path.basename(f), n.lineno, s) for n, kw in calls(f) if 'help' in kw
                for s in long_sentences(literal(kw['help']))]
    assert not bad, '\n'.join(map(str, bad))


def test_every_parameter_can_be_shown():
    for section, ps in load_schema().items():
        for p in ps:
            txt = forms._help(section, p)
            assert 'Default:' in txt and p['name'] and len(p['desc']) > 20, p
            for v in (p['options'] or {}):
                assert forms.words(p, v) in txt


def test_no_unused_term():
    code = ''.join(open(f, encoding='utf-8').read() for f in FILES if not f.endswith('terms.py'))
    assert not [k for k in terms.TERMS if f'"{k}"' not in code and f'"{k.split(":", 1)[-1]}"' not in code]


def test_single_equations_have_symbols():
    """An equation outside cm.equations has a symbol table in the same function, and the table is complete."""
    for f in [f for f in FILES if not f.endswith('_common.py')]:
        for fn in [n for n in ast.walk(ast.parse(open(f, encoding='utf-8').read())) if isinstance(n, ast.FunctionDef)]:
            C = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
            tex = [' '.join(literal(j) for j in [n.args[0]]) for n in C if n.func.attr == 'latex']
            if tex:
                rows = [literal(t.elts[0]) for n in C if n.func.attr == 'symbols' for t in n.args[0].elts]
                assert rows and not missing(tex, rows), (os.path.basename(f), fn.name, missing(tex, rows))
