#######################################################################################################################
#######################################################################################################################
# Title:        Thermal Model Order Reduction and Simulation (TherMOS)
# Topic:        Power Electronics, Model Order Reduction
# File:         eq_symbols.py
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
This file finds the symbols of LaTeX equations that the symbol table below them does not explain. A symbol is compared
without its indices, hats and dots: R_{th,jc} counts as R, \\hat\\theta as θ. Counters of a sum (i, j, k, l, m, n) and
the time t are common notation and need no row.
Inputs:     1) eqs:     equations (list of LaTeX strings)
            2) table:   first column of the symbol table, e.g. ['R_k, τ_k', 'T_ref']
Outputs:    1) miss:    sorted list of the symbols without a row
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# External
# ==============================================================================
import re

#######################################################################################################################
# Settings
#######################################################################################################################
GREEK = dict(alpha='α', beta='β', gamma='γ', delta='δ', epsilon='ε', varepsilon='ε', eta='η', theta='θ', vartheta='ϑ',
             kappa='κ', lambda_='λ', mu='μ', nu='ν', pi='π', rho='ρ', sigma='σ', tau='τ', phi='φ', varphi='φ', psi='ψ',
             omega='ω', Gamma='Γ', Delta='Δ', Theta='Θ', Lambda='Λ', Sigma='Σ', Phi='Φ', Psi='Ψ', Omega='Ω')
GREEK['lambda'] = GREEK.pop('lambda_')
FREE = set('ijklmnstde') | {'π', 'J'}                                         # counters, time, differential, Bessel functions
WORDS = r'\\(?:text|mathrm|textit|operatorname|color|begin|end|mathbb)\s*\{[^{}]*\}|\\mathcal\s*\{O\}'


#######################################################################################################################
# Functions
#######################################################################################################################
def _cut(tex):
    """Removes the indices and exponents that name something: _{...} completely, ^{...} only as text."""
    out, i = '', 0
    while i < len(tex):
        if tex[i] == '_':
            i += 1
            while i < len(tex) and tex[i] == ' ':
                i += 1
            if i < len(tex) and tex[i] == '{':
                n, i = 1, i + 1
                while i < len(tex) and n:
                    n += {'{': 1, '}': -1}.get(tex[i], 0)
                    i += 1
            elif i < len(tex) and tex[i] == '\\':
                i += len(re.match(r'\\[A-Za-z]+', tex[i:]).group())
            else:
                i += 1
            out += ' '
        else:
            out += tex[i]
            i += 1
    return out


def symbols(tex):
    """Symbols of one equation without indices."""
    tex = re.sub(WORDS, '{}', tex.replace('°C', ''))
    two = set(re.findall(r'(?<![A-Za-z\\])(Bi|Re|Nu|Pr|Gz|Ra|TC|BLT)(?![a-z])', tex))
    tex = _cut(tex)
    tex = re.sub(r'(?<![A-Za-z\\])(Bi|Re|Nu|Pr|Gz|Ra|TC|BLT)(?![a-z])', ' ', tex)
    out = set(two)
    for cmd in re.findall(r'\\([A-Za-z]+)', tex):
        if cmd in GREEK:
            out.add(GREEK[cmd])
    tex = re.sub(r'\\[A-Za-z]+', ' ', tex)
    out |= {c for c in re.sub(r'\^\s*T', ' ', tex) if c.isalpha()}
    return out - FREE


def missing(eqs, table):
    text = re.sub(r'_[^\s,;/()|]+', ' ', ' '.join(table))
    have = {c for c in text if c.isalpha()} | set(re.findall(r'\b(Bi|Re|Nu|Pr|Gz|Ra|TC|BLT)\b', text))
    return sorted(set().union(*map(symbols, eqs)) - have)
