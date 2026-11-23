"""Rate constants from modified Arrhenius parameters (the code side checked by verify_reactions.py).

    k(T) = A * (T / T_ref)**n * exp(-Ea / (R * T))      Ea as an energy per mole
    k(T) = A * (T / T_ref)**n * exp(-Ea / T)            Ea given as a temperature (Ea / R, in K)

Needed for the steps after H abstraction (O2 addition, peroxy radical H shifts), whose SAR rate parameters are
given in this form. Written with plain operators and the module-level `exp`, so verify_reactions.py can call the
same code with SymPy symbols (formula check) and with pint quantities (unit check).
"""
import math

exp = math.exp
R = 8.314462618                     # J mol-1 K-1
R_CAL = R / 4.184                   # cal mol-1 K-1


def modified_arrhenius(T, A, n, Ea, T_ref=1.0, R_gas=R):
    """Ea per mole (unit of R_gas); T and T_ref in K."""
    return A * (T / T_ref) ** n * exp(-Ea / (R_gas * T))


def modified_arrhenius_K(T, A, n, Ea_K, T_ref=1.0):
    """Ea given as Ea / R in K, as in SAR tables (e.g. Vereecken and Noziere 2020)."""
    return A * (T / T_ref) ** n * exp(-Ea_K / T)
