"""SCRAP - Steel Cost-optimal Recycling And Production pathways.

Mixed-integer linear model of the EU crude steel fleet, 2025-2050 (solved to
2065 so that late investments are not cut off by the horizon). For every
production unit the model chooses the furnace (BF-BOF, NG-DRI, H2-DRI, EAF),
the timing of reinvestment, efficiency upgrades, and the charge of scrap, iron
ore and pig iron, minimizing the net present value of total system cost. The
complete formulation is given in Appendix A of the paper.

    build_model(run)        -> Pyomo model for one run (see scenarios.py)
    solve_model(m, run, path) -> solve with Gurobi
    save_results(m, path)   -> write the result files used by plots.ipynb

Use main.py to run the cases reported in the paper.
"""

import json
import math
import os
from datetime import datetime

import numpy as np
import pandas as pd
import pyomo.environ as py
from pandas import ExcelWriter
from scipy.interpolate import interp1d

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'data.xlsx')

# Gurobi settings used for every published run. The MIP gap is set per run in
# scenarios.py (2%, or 2.5% for Window_1yr). A gap leaves room for a different
# incumbent of equal quality, so a re-run matches the published results within
# the gap, not digit for digit.
SOLVER_OPTIONS = {
    'Threads': 0,       # use all available cores
    'MIPFocus': 1,      # focus on finding feasible solutions
    'Presolve': 2,      # aggressive presolve
}

# ==============================================================================
# INPUT DATA
# ==============================================================================
ec_df = pd.read_excel(DATA_FILE, sheet_name='energy_carrier', header=0)
ef_df = pd.read_excel(DATA_FILE, sheet_name='emission_factor', header=0)
plant_df = pd.read_excel(DATA_FILE, sheet_name='plant', index_col='Plant ID', header=0)
new_plant_df = pd.read_excel(DATA_FILE, sheet_name='plant_construction', index_col='Plant ID', header=0)
f_df = pd.read_excel(DATA_FILE, sheet_name='furnace', index_col='process', header=0)
t_df = pd.read_excel(DATA_FILE, sheet_name='tech', header=0)
carbon_df = pd.read_excel(DATA_FILE, sheet_name='carbon', header=0)
material_df = pd.read_excel(DATA_FILE, sheet_name='material', header=0)

# One EU-wide carbon price path, applied to every region
_co2_trajectory = dict(carbon_df.groupby('year')['cost'].first())


# ==============================================================================
# MODEL
# ==============================================================================
def build_model(run):
    """Build the model for one run.

    Parameters
    ----------
    run : dict
        Lever settings, see scenarios.py:
        scrap_index, h2_price, ore_price, hq_share_shift, investment_window.
    """
    m = py.ConcreteModel()
    m.name = f"SCRAP_{run['code']}"

    # Scrap availability index s (Section 3.2). HQ supply scales with 1 + s and
    # LQ supply with 1 + 0.7 s, export limits shrink with 1 - s, and the
    # discount on domestic scrap grows with 50 + 50 s EUR/t.
    s = run['scrap_index']
    hq_av_mult = round(1.0 + s, 4)
    lq_av_mult = round(1.0 + 0.7 * s, 4)
    export_limit_mult = round(1.0 - s, 4)
    _domestic_premium = round(50.0 + 50.0 * s, 2)

    h2_price_mult = run['h2_price']
    ore_price_mult = run['ore_price']
    pig_iron_mult = run['ore_price']    # pig iron is ore-derived and moves with it
    _grade_shift = run['hq_share_shift']
    _investment_window = int(run['investment_window'])

    # ==========================================================================
    # SETS
    # ==========================================================================
    _years = list(range(2025, 2066, 1))
    m.y = py.Set(initialize=_years, ordered=True, doc='set of timesteps in years')
    m.region = py.Set(initialize=ec_df['region'].unique(), ordered=True)
    m.pu = py.Set(initialize=plant_df.index, ordered=True)
    m.energy_carrier = py.Set(
        initialize=['Electricity', 'Coal', 'Natural Gas', 'Hydrogen', 'Biomethane'],
        ordered=True
    )
    m.furnace = py.Set(initialize=f_df.index, ordered=True)
    m.tech = py.Set(initialize=t_df['tech'].unique(), ordered=True)
    m.grade = py.Set(initialize=material_df['grade'].unique(), ordered=True)
    m.export_dest = py.Set(initialize=['advantage', 'standard'], ordered=True)

    # ==========================================================================
    # PARAMETERS - ECONOMIC
    # ==========================================================================
    def interpolate_ec_price(m, year, region, carrier):
        rows = ec_df.loc[ec_df['region'] == region, ['year', carrier]].dropna()
        rows = rows.sort_values('year')
        years = rows['year'].to_numpy(dtype=float)
        vals = rows[carrier].to_numpy(dtype=float)
        if years.size == 0:
            price = 0.0
        elif year <= years[0]:
            price = float(vals[0])
        elif year >= years[-1]:
            price = float(vals[-1])
        else:
            price = float(np.interp(float(year), years, vals))
        if carrier == 'Hydrogen':
            return price * h2_price_mult
        return price

    m.p_ec_price = py.Param(
        m.y * m.region * m.energy_carrier,
        initialize=interpolate_ec_price,
        within=py.NonNegativeReals
    )

    def interpolate_carbon_cost(m, year, region):
        years = sorted(_co2_trajectory.keys())
        vals = [_co2_trajectory[y] for y in years]
        if year <= years[0]:
            return float(vals[0])
        if year >= years[-1]:
            return float(vals[-1])
        return float(np.interp(float(year), years, vals))

    m.p_carbon_cost = py.Param(
        m.y * m.region,
        initialize=interpolate_carbon_cost,
        within=py.NonNegativeReals
    )

    # EU ETS product benchmarks (tCO2/t steel) for free allocation
    _ets_benchmarks = {'BF': 1.328, 'EAF': 0.283, 'DRI NG': 1.328, 'DRI H2': 1.328}
    m.p_benchmark = py.Param(
        m.furnace,
        initialize=lambda m, f: _ets_benchmarks.get(f, 1.328),
        within=py.NonNegativeReals,
        doc='EU ETS product benchmark for free allowances in tCO2/t'
    )

    # Phase-out of free allocation alongside the CBAM phase-in
    _free_share_schedule = {
        2025: 1.0, 2026: 0.975, 2027: 0.95, 2028: 0.90, 2029: 0.775,
        2030: 0.515, 2031: 0.39, 2032: 0.265, 2033: 0.14
    }
    m.p_free_share = py.Param(
        m.y,
        initialize=lambda m, y: _free_share_schedule.get(y, 1.0 if y <= 2025 else 0.0),
        within=py.UnitInterval,
        doc='share of benchmark covered by free allowances (CBAM phase-out)'
    )

    def _interp_material(g, col, y):
        """Linear interpolation between the 2025 and 2050 rows of the material sheet."""
        df_g = material_df[material_df['grade'] == g]
        y0 = df_g['year'].min()
        y1 = df_g['year'].max()
        c0 = df_g.loc[df_g['year'] == y0, col].values[0]
        c1 = df_g.loc[df_g['year'] == y1, col].values[0]
        if y <= y0:
            return c0
        elif y >= y1:
            return c1
        else:
            return float(interp1d([y0, y1], [c0, c1], kind='linear')(y))

    m.p_scrap_EU_cost = py.Param(
        m.y * m.grade,
        initialize=lambda m, y, g: _interp_material(g, 'scrap_price', y),
        within=py.NonNegativeReals
    )
    m.p_scrap_export_price = py.Param(
        m.y * m.grade * m.export_dest,
        initialize=lambda m, y, g, dest: _interp_material(g, f'scrap_export_price_{dest}', y),
        within=py.NonNegativeReals
    )
    m.p_scrap_import_cost = py.Param(
        m.y * m.grade,
        initialize=lambda m, y, g: _interp_material(g, 'scrap_import_price', y),
        within=py.NonNegativeReals
    )
    m.p_ore_cost = py.Param(
        m.y,
        initialize=lambda m, y: _interp_material('HQ', 'iron_ore_price', y) * ore_price_mult,
        within=py.NonNegativeReals
    )
    m.p_pig_iron_cost = py.Param(
        m.y,
        initialize=lambda m, y: _interp_material('HQ', 'pig_iron_price', y) * pig_iron_mult,
        within=py.NonNegativeReals
    )

    # Furnace and technology CAPEX/OPEX
    m.p_capex_furnace = py.Param(m.furnace, initialize=lambda m, f: f_df.loc[f, 'capex'], within=py.NonNegativeReals)
    m.p_opex_furnace = py.Param(m.furnace, initialize=lambda m, f: f_df.loc[f, 'opex'], within=py.NonNegativeReals)
    m.p_capex_tech = py.Param(
        m.furnace * m.tech,
        initialize=lambda m, f, t: t_df.loc[(t_df['tech'] == t) & (t_df['furnace'] == f), 'capex'].values[0],
        within=py.NonNegativeReals
    )
    m.p_wacc = py.Param(initialize=0.08, within=py.NonNegativeReals)

    # ==========================================================================
    # PARAMETERS - TECHNICAL
    # ==========================================================================
    m.p_inst = py.Param(
        m.pu * m.furnace,
        initialize=lambda m, pu, f: 1 if plant_df.loc[pu, 'process'] == f else 0,
        within=py.Binary
    )
    m.p_product_grade = py.Param(
        m.pu,
        initialize=lambda m, pu: 1 if plant_df.loc[pu, 'product_grade'] == 'HQ' else 0,
        within=py.Binary
    )
    m.p_sec = py.Param(
        m.energy_carrier * m.furnace,
        initialize=lambda m, ec, f: f_df.loc[f, ec],
        within=py.NonNegativeReals
    )

    def interpolate_emission_factor(m, y, r, c):
        rows = ef_df.loc[ef_df['region'] == r, ['year', c]].dropna()
        rows = rows.sort_values('year')
        years = rows['year'].to_numpy(dtype=float)
        vals = rows[c].to_numpy(dtype=float)
        if years.size == 0:
            return 0.0
        if y <= years[0]:
            return float(vals[0])
        if y >= years[-1]:
            return float(vals[-1])
        return float(np.interp(float(y), years, vals))

    m.p_emission_factor = py.Param(
        m.y * m.region * m.energy_carrier,
        initialize=interpolate_emission_factor,
        within=py.Reals
    )

    m.p_process_sce = py.Param(m.furnace, initialize=lambda m, f: f_df.loc[f, 'process_emission'], within=py.NonNegativeReals)

    # Year of the last reinvestment before 2025. Units whose furnace would
    # already be past its lifetime are rolled forward by whole lifetimes.
    def calc_age(m, pu):
        start_year = plant_df.loc[pu, 'start year']
        if math.isnan(start_year):
            start_year = 2005
        furnace = plant_df.loc[pu, 'process']
        lifetime = f_df.loc[furnace, 'lifetime']
        first_year = m.y.first()
        threshold = first_year - lifetime + 3
        if start_year >= threshold:
            return min(int(start_year), first_year)
        while start_year < threshold:
            start_year += lifetime
        return min(int(start_year), first_year)

    m.p_age = py.Param(m.pu, initialize=calc_age, within=py.NonNegativeIntegers)
    m.p_lifetime = py.Param(m.furnace, initialize=lambda m, f: f_df.loc[f, 'lifetime'], within=py.NonNegativeReals)
    m.p_delta_sec = py.Param(
        m.energy_carrier * m.furnace * m.tech,
        initialize=lambda m, c, f, t: t_df.loc[(t_df['tech'] == t) & (t_df['furnace'] == f), c].values[0],
        within=py.Reals
    )
    m.p_delta_sce = py.Param(
        m.furnace * m.tech,
        initialize=lambda m, f, t: t_df.loc[(t_df['tech'] == t) & (t_df['furnace'] == f), 'delta_sce'].values[0],
        within=py.Reals
    )
    m.p_trl = py.Param(m.furnace, initialize=lambda m, f: f_df.loc[f, 'TRL'], within=py.NonNegativeReals)
    m.p_pu_region = py.Param(m.pu, initialize=lambda m, pu: plant_df.loc[pu, 'Region'], within=m.region)
    m.p_new_furnace_year = py.Param(
        m.pu,
        initialize=lambda m, pu: 2025 if pu not in new_plant_df.index or new_plant_df.loc[pu, 'status'] == 'announced' else new_plant_df.loc[pu, 'start year'],
        within=py.NonNegativeIntegers
    )
    m.p_new_furnace_type = py.Param(
        m.pu,
        initialize=lambda m, pu: 'BF' if pu not in new_plant_df.index or new_plant_df.loc[pu, 'status'] == 'announced' else new_plant_df.loc[pu, 'process'],
        within=m.furnace
    )

    # ==========================================================================
    # PARAMETERS - MATERIAL
    # ==========================================================================
    m.p_steel_cap = py.Param(
        m.y * m.pu,
        initialize=lambda m, y, pu: plant_df.loc[pu, 'capacity'] / 1e3,
        within=py.NonNegativeReals
    )
    m.p_utilization = py.Param(
        m.y * m.pu,
        initialize=lambda m, y, pu: plant_df.loc[pu, 'utilization_rate'],
        within=py.UnitInterval
    )
    m.p_steel_out = py.Param(
        m.y * m.pu,
        initialize=lambda m, y, pu: m.p_steel_cap[y, pu] * m.p_utilization[y, pu],
        within=py.NonNegativeReals
    )

    # Domestic scrap availability per grade, in Mt.
    # hq_share_shift moves a share of the TOTAL supply from LQ to HQ in every
    # year (hq += shift * total, lq -= shift * total), which shifts the boundary
    # between the two grades while leaving the total unchanged.
    def _base_scrap_av(y, g):
        return _interp_material(g, 'max_scrap_av', y) / 1e3

    def interpolate_max_scrap(m, y, g):
        base = _base_scrap_av(y, g)
        if _grade_shift:
            total = _base_scrap_av(y, 'HQ') + _base_scrap_av(y, 'LQ')
            moved = _grade_shift * total
            base = base + moved if g == 'HQ' else base - moved
            if base < 0:
                raise ValueError(
                    f"hq_share_shift={_grade_shift} drives {g} scrap availability "
                    f"negative in {y} (total {total:.1f} Mt). Reduce the shift."
                )
        mult = hq_av_mult if g == 'HQ' else lq_av_mult
        return base * mult

    m.p_scrap_EU = py.Param(m.y * m.grade, initialize=interpolate_max_scrap, within=py.NonNegativeReals)

    # Scrap export limits per grade and destination, in Mt
    def interpolate_scrap_export_limit(m, y, g, dest):
        df_g = material_df[material_df['grade'] == g]
        y0 = df_g['year'].min()
        y1 = df_g['year'].max()
        col = f'max_export_{dest}'
        val0 = df_g.loc[df_g['year'] == y0, col].values[0]
        val1 = df_g.loc[df_g['year'] == y1, col].values[0]
        BIG_M = 1e3
        is_nan0 = val0 is None or (isinstance(val0, float) and math.isnan(val0))
        is_nan1 = val1 is None or (isinstance(val1, float) and math.isnan(val1))
        q0 = val0 if not is_nan0 else BIG_M
        q1 = val1 if not is_nan1 else BIG_M
        if y <= y0:
            base = BIG_M if is_nan0 else q0 / 1e3
        elif y >= y1:
            base = BIG_M if is_nan1 else q1 / 1e3
        else:
            if is_nan0 or is_nan1:
                base = BIG_M
            else:
                base = float(interp1d([y0, y1], [q0, q1], kind='linear')(y)) / 1e3
        return base * export_limit_mult

    m.p_scrap_export_limit = py.Param(m.y * m.grade * m.export_dest, initialize=interpolate_scrap_export_limit, within=py.NonNegativeReals)

    # Scrap import limits in Mt (empty cells = unlimited)
    def interpolate_scrap_import_limit(m, y, g):
        df_g = material_df[material_df['grade'] == g]
        y0 = df_g['year'].min()
        y1 = df_g['year'].max()
        val0 = df_g.loc[df_g['year'] == y0, 'max_import'].values[0]
        val1 = df_g.loc[df_g['year'] == y1, 'max_import'].values[0]
        BIG_M = 1e3
        q0 = val0 if not (val0 is None or (isinstance(val0, float) and math.isnan(val0))) else BIG_M
        q1 = val1 if not (val1 is None or (isinstance(val1, float) and math.isnan(val1))) else BIG_M
        if y <= y0:
            return q0 / 1e3 if q0 < BIG_M else BIG_M
        elif y >= y1:
            return q1 / 1e3 if q1 < BIG_M else BIG_M
        else:
            if q0 >= BIG_M or q1 >= BIG_M:
                return BIG_M
            else:
                return float(interp1d([y0, y1], [q0, q1], kind='linear')(y)) / 1e3

    m.p_scrap_import_limit = py.Param(m.y * m.grade, initialize=interpolate_scrap_import_limit, within=py.NonNegativeReals)

    # Reducing-agent demand displaced per tonne of scrap charged into a DRI-EAF
    m.p_scrap_factor = py.Param(
        m.energy_carrier,
        initialize=lambda m, c: f_df.loc['DRI NG', c] if c == 'Natural Gas' else f_df.loc['DRI H2', c] if c == 'Hydrogen' else 0,
        within=py.Reals
    )
    # Process emissions displaced per tonne of scrap, relative to the EAF
    _eaf_process_sce = f_df.loc['EAF', 'process_emission']
    m.p_scrap_process_factor = py.Param(
        m.furnace,
        initialize=lambda m, f: max(0, f_df.loc[f, 'process_emission'] - _eaf_process_sce),
        within=py.NonNegativeReals
    )
    m.p_scrap_yield = py.Param(initialize=1/1.05, within=py.UnitInterval)

    # EU-wide availability of hydrogen and biomethane in TWh, linear 2025-2050
    _max_ec_2025 = {'Electricity': 1e6, 'Coal': 1e6, 'Natural Gas': 1e6, 'Hydrogen': 0, 'Biomethane': 3.5}
    _max_ec_2050 = {'Electricity': 1e6, 'Coal': 1e6, 'Natural Gas': 1e6, 'Hydrogen': 200, 'Biomethane': 100}

    def interpolate_max_ec(m, y, c):
        val_2025 = _max_ec_2025.get(c, 1e6)
        val_2050 = _max_ec_2050.get(c, 1e6)
        if y <= 2025:
            return val_2025
        elif y >= 2050:
            return val_2050
        return val_2025 + (val_2050 - val_2025) * (y - 2025) / (2050 - 2025)

    m.p_max_ec = py.Param(m.y * m.energy_carrier, initialize=interpolate_max_ec, within=py.NonNegativeReals)
    m.p_ore_yield = py.Param(initialize=1/1.4, within=py.UnitInterval)

    # ==========================================================================
    # VARIABLES
    # ==========================================================================
    m.v_reinvest_year = py.Var(m.y * m.pu, within=py.NonNegativeReals)
    m.v_capex = py.Var(m.y, within=py.NonNegativeReals)
    m.v_opex = py.Var(m.y, within=py.NonNegativeReals)
    m.v_scrap_costs = py.Var(m.y, within=py.Reals)
    m.v_depreciation = py.Var(m.y, within=py.NonNegativeReals)
    m.v_decommissioned = py.Var(m.y * m.pu * m.furnace, within=py.Binary)
    m.v_depreciation_factor = py.Var(m.y * m.pu * m.furnace, within=py.NonNegativeReals)
    m.v_depreciation_component = py.Var(m.y * m.pu * m.furnace, within=py.NonNegativeReals)
    m.v_inv_furnace = py.Var(m.y * m.pu * m.furnace, within=py.Binary)
    m.v_switch_furnace = py.Var(m.y * m.pu * m.furnace, within=py.Binary)

    # DRI-family switch helper (continuous, takes binary values naturally)
    _dri_set = ['DRI NG', 'DRI H2']
    _dri_other = {'DRI NG': 'DRI H2', 'DRI H2': 'DRI NG'}
    m.v_dri_switch = py.Var(
        m.y * m.pu * m.furnace,
        within=py.UnitInterval,
        doc='1 if switching between DRI types (NG<->H2); 0 otherwise'
    )

    m.v_inv_tech = py.Var(m.y * m.pu * m.furnace * m.tech, within=py.UnitInterval)
    m.v_sec = py.Var(m.y * m.energy_carrier * m.pu, within=py.NonNegativeReals)
    m.v_sce = py.Var(m.y * m.pu, within=py.NonNegativeReals)
    m.v_e_in = py.Var(m.y * m.energy_carrier * m.pu, within=py.NonNegativeReals)
    m.v_q_carbon = py.Var(m.y * m.pu, within=py.Reals)
    m.v_carbon_cost = py.Var(m.y * m.pu, within=py.NonNegativeReals,
        doc='carbon cost after free allowances per production unit in EUR')
    m.v_inst_furnace = py.Var(m.y * m.pu * m.furnace, within=py.Binary)
    m.v_inst_tech = py.Var(m.y * m.pu * m.furnace * m.tech, within=py.UnitInterval)
    m.v_scrap = py.Var(m.y * m.pu * m.grade, within=py.NonNegativeReals)
    m.v_scrap_EU = py.Var(m.y * m.grade, within=py.NonNegativeReals)
    m.v_scrap_export = py.Var(m.y * m.grade * m.export_dest, within=py.NonNegativeReals)
    m.v_scrap_import = py.Var(m.y * m.grade, within=py.NonNegativeReals)
    m.v_scrap_stockpile = py.Var(m.y * m.grade, within=py.NonNegativeReals)
    m.v_ore = py.Var(m.y * m.pu, within=py.NonNegativeReals)
    m.v_pig_iron = py.Var(m.y * m.pu, within=py.NonNegativeReals)

    # Scrap attributed to the installed furnace (see _scrap_process_credit)
    m.v_scrap_f = py.Var(
        m.y * m.pu * m.furnace,
        within=py.NonNegativeReals,
        doc='scrap consumed at a pu, attributed to the installed furnace'
    )

    # --------------------------------------------------------------------------
    # LINEARIZATION
    # Appendix A writes two constraints with a product of two variables:
    # the scrap credit in the SCE equation (scrap x installed furnace) and the
    # reinvestment-year update (investment x reinvestment year). Both are
    # implemented here in an exact linear form, so the model is a pure MILP with
    # the same feasible set and the same optimum.
    # --------------------------------------------------------------------------
    def _scrap_process_credit(m, y, pu):
        """Process emissions avoided by scrap, per t of steel.

        Scrap is first attributed to the installed furnace by eq_scrap_f_ub and
        eq_scrap_f_total, which leaves only parameter x variable products.
        """
        return sum(m.p_scrap_process_factor[f] * 0.5 * m.v_scrap_f[y, pu, f]
                   for f in m.furnace) / m.p_steel_out[y, pu]

    def _reinvest_no_invest_rule(m, y, pu):
        """The reinvestment year may only rise in a year with a furnace investment.

        z = 0 -> the year cannot rise;  z = 1 -> bounded by eq_reinvest_year_upper_lim.
        M = y - p_age[pu] is valid because eq_reinvest_year_rising keeps
        v_reinvest_year >= p_age[pu] throughout.
        """
        z = sum(m.v_inv_furnace[y, pu, f] for f in m.furnace)
        if y == m.y.first():
            return m.v_reinvest_year[y, pu] <= m.p_age[pu] + z * (y - m.p_age[pu])
        return m.v_reinvest_year[y, pu] <= m.v_reinvest_year[y-1, pu] + (y - m.p_age[pu]) * z

    # ==========================================================================
    # CONSTRAINTS - ECONOMIC
    # ==========================================================================
    m.eq_inv_furnace = py.Constraint(
        m.y * m.pu * m.furnace,
        rule=lambda m, y, pu, f: m.v_inv_furnace[y, pu, f] >= m.v_inst_furnace[y, pu, f] - m.v_inst_furnace[y-1, pu, f] if y > m.y.first() else m.v_inv_furnace[y, pu, f] >= m.v_inst_furnace[y, pu, f] - m.p_inst[pu, f]
    )
    m.eq_inv_limit = py.Constraint(
        m.y * m.pu * m.furnace,
        rule=lambda m, y, pu, f: m.v_inv_furnace[y, pu, f] <= m.v_inst_furnace[y, pu, f]
    )
    m.eq_inv_tech = py.Constraint(
        m.y * m.pu * m.furnace * m.tech,
        rule=lambda m, y, pu, f, t: m.v_inv_tech[y, pu, f, t] >= m.v_inst_tech[y, pu, f, t] - m.v_inst_tech[y-1, pu, f, t] if y > m.y.first() else m.v_inv_tech[y, pu, f, t] >= m.v_inst_tech[y, pu, f, t]
    )

    # CAPEX: full cost for a new furnace type, 50% for a switch within the DRI
    # family (NG <-> H2), 25% for relining the same furnace type
    _relining_cost_factor = 0.25
    _dri_switch_cost_factor = 0.50

    m.eq_capex = py.Constraint(
        m.y,
        rule=lambda m, y: m.v_capex[y] == (
            sum(m.p_capex_furnace[f] * m.v_switch_furnace[y, pu, f] *
                m.p_steel_cap[y, pu] for f in m.furnace for pu in m.pu)
            - sum(m.p_capex_furnace[f] * m.v_dri_switch[y, pu, f]
                * (1 - _dri_switch_cost_factor) * m.p_steel_cap[y, pu]
                for f in _dri_set for pu in m.pu)
            + sum(m.p_capex_furnace[f] * (m.v_inv_furnace[y, pu, f] - m.v_switch_furnace[y, pu, f])
                * _relining_cost_factor * m.p_steel_cap[y, pu] for f in m.furnace for pu in m.pu)
            + sum(m.p_capex_tech[f, t] * m.v_inv_tech[y, pu, f, t] *
                m.p_steel_cap[y, pu] for f in m.furnace for t in m.tech for pu in m.pu)
        ),
        doc='total capital expenditure (full for new, 50% for DRI switch, 25% for relining)'
    )

    m.eq_opex = py.Constraint(
        m.y,
        rule=lambda m, y: m.v_opex[y] == (
            sum(sum(m.v_e_in[y, c, pu] * m.p_ec_price[y, m.p_pu_region[pu], c] for c in m.energy_carrier)
                + m.v_carbon_cost[y, pu]
                + m.v_ore[y, pu] * m.p_ore_cost[y]
                + m.v_pig_iron[y, pu] * m.p_pig_iron_cost[y]
                + sum(m.p_opex_furnace[f] * m.v_inst_furnace[y, pu, f]
                      for f in m.furnace) * m.p_steel_out[y, pu]
                for pu in m.pu) + m.v_scrap_costs[y]
        ),
        doc='total operational expenditure per year'
    )

    _stockpile_penalty = 1000
    m.eq_scrap_costs = py.Constraint(
        m.y,
        rule=lambda m, y: m.v_scrap_costs[y] == sum(
            m.v_scrap_EU[y, g] * (m.p_scrap_EU_cost[y, g] - _domestic_premium)
            + m.v_scrap_import[y, g] * m.p_scrap_import_cost[y, g]
            + m.v_scrap_stockpile[y, g] * _stockpile_penalty
            for g in m.grade
        ) - sum(
            m.v_scrap_export[y, g, dest] * (m.p_scrap_export_price[y, g, dest] - m.p_scrap_EU_cost[y, g])
            for g in m.grade for dest in m.export_dest
        )
    )

    m.eq_decommissioned = py.Constraint(
        m.y * m.pu * m.furnace,
        rule=lambda m, y, pu, f: m.v_decommissioned[y, pu, f] >= m.v_inst_furnace[y-1, pu, f] - m.v_inst_furnace[y, pu, f] if y > m.y.first() else m.v_decommissioned[y, pu, f] >= m.p_inst[pu, f] - m.v_inst_furnace[y, pu, f]
    )
    m.eq_depreciation_component_ub1 = py.Constraint(m.y * m.pu * m.furnace, rule=lambda m, y, pu, f: m.v_depreciation_component[y, pu, f] <= m.v_depreciation_factor[y, pu, f])
    m.eq_depreciation_component_ub2 = py.Constraint(m.y * m.pu * m.furnace, rule=lambda m, y, pu, f: m.v_depreciation_component[y, pu, f] <= m.v_decommissioned[y, pu, f])
    m.eq_depreciation_component_lb = py.Constraint(m.y * m.pu * m.furnace, rule=lambda m, y, pu, f: m.v_depreciation_component[y, pu, f] >= m.v_depreciation_factor[y, pu, f] - (1 - m.v_decommissioned[y, pu, f]))
    m.eq_reinvest_year = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: m.v_reinvest_year[y, pu] >= y * sum(m.v_inv_furnace[y, pu, f] for f in m.furnace))
    m.eq_reinvest_year_upper_lim = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: m.v_reinvest_year[y, pu] <= y)
    m.eq_reinvest_year_rising = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: m.v_reinvest_year[y, pu] >= m.v_reinvest_year[y-1, pu] if y > m.y.first() else m.v_reinvest_year[y, pu] >= m.p_age[pu])
    m.eq_reinvest_year_no_invest = py.Constraint(m.y * m.pu, rule=_reinvest_no_invest_rule)
    m.eq_depreciation_factor = py.Constraint(m.y * m.pu * m.furnace, rule=lambda m, y, pu, f: m.v_depreciation_factor[y, pu, f] >= 1 - (y - m.v_reinvest_year[y, pu]) / m.p_lifetime[f])
    m.eq_depreciation = py.Constraint(m.y, rule=lambda m, y: m.v_depreciation[y] == sum(m.p_capex_furnace[f] * m.p_steel_cap[y, pu] * m.v_depreciation_component[y, pu, f] for f in m.furnace for pu in m.pu))
    m.eq_furnace_eol = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: y - m.v_reinvest_year[y, pu] + 3 <= sum(m.p_lifetime[f] * m.v_inst_furnace[y, pu, f] for f in m.furnace))

    dri = ['DRI NG', 'DRI H2', 'EAF']
    m.eq_no_bf_after_dri = py.Constraint(
        m.y * m.pu,
        rule=lambda m, y, pu: sum(m.v_inst_furnace[y, pu, f] for f in m.furnace if f in dri) >= sum(m.v_inst_furnace[y-1, pu, f] for f in m.furnace if f in dri) if y > m.y.first() else sum(m.v_inst_furnace[y, pu, f] for f in m.furnace if f in dri) >= sum(m.p_inst[pu, f] for f in m.furnace if f in dri)
    )
    m.eq_fix_new_furnace = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: sum(m.v_inst_furnace[y, pu, f] for f in m.furnace) >= sum(m.v_decommissioned[y, pu, f] for f in m.furnace))

    # ==========================================================================
    # CONSTRAINTS - FURNACE SWITCHING
    # ==========================================================================
    m.eq_switch_furnace_ub = py.Constraint(m.y * m.pu * m.furnace, rule=lambda m, y, pu, f: m.v_switch_furnace[y, pu, f] <= m.v_inv_furnace[y, pu, f])
    m.eq_switch_furnace_lb = py.Constraint(m.y * m.pu * m.furnace, rule=lambda m, y, pu, f: m.v_switch_furnace[y, pu, f] >= m.v_inv_furnace[y, pu, f] - (m.v_inst_furnace[y-1, pu, f] if y > m.y.first() else m.p_inst[pu, f]))

    # DRI-family switch bounds (NG <-> H2 only)
    m.eq_dri_switch_ub1 = py.Constraint(
        m.y * m.pu * m.furnace,
        rule=lambda m, y, pu, f: (
            m.v_dri_switch[y, pu, f] <= m.v_switch_furnace[y, pu, f]
            if f in _dri_set else m.v_dri_switch[y, pu, f] <= 0
        ),
        doc='DRI switch only if switching to a DRI furnace; forced to 0 for BF/EAF'
    )
    m.eq_dri_switch_ub2 = py.Constraint(
        m.y * m.pu * m.furnace,
        rule=lambda m, y, pu, f: (
            m.v_dri_switch[y, pu, f] <= (
                m.v_inst_furnace[y-1, pu, _dri_other[f]] if y > m.y.first()
                else m.p_inst[pu, _dri_other[f]]
            ) if f in _dri_set else py.Constraint.Skip
        ),
        doc='DRI switch only if previous furnace was the other DRI type'
    )

    # ==========================================================================
    # CONSTRAINTS - TECHNICAL
    # ==========================================================================
    m.eq_sec = py.Constraint(
        m.y * m.energy_carrier * m.pu,
        rule=lambda m, y, c, pu: py.Constraint.Skip if m.p_steel_out[y, pu] == 0 else m.v_sec[y, c, pu] >= sum(m.v_inst_furnace[y, pu, f] * m.p_sec[c, f] for f in m.furnace) - sum(m.v_inst_tech[y, pu, f, t] * m.p_delta_sec[c, f, t] for t in m.tech for f in m.furnace) - sum(m.v_scrap[y, pu, g] for g in m.grade) / m.p_steel_out[y, pu] * m.p_scrap_factor[c]
    )
    m.eq_sce = py.Constraint(
        m.y * m.pu,
        rule=lambda m, y, pu: py.Constraint.Skip if m.p_steel_out[y, pu] == 0 else m.v_sce[y, pu] >= sum(m.v_e_in[y, c, pu] * m.p_emission_factor[y, m.p_pu_region[pu], c] / m.p_steel_out[y, pu] for c in m.energy_carrier) + sum(m.p_process_sce[f] * m.v_inst_furnace[y, pu, f] for f in m.furnace) - sum(m.v_inst_tech[y, pu, f, t] * m.p_delta_sce[f, t] for t in m.tech for f in m.furnace) - _scrap_process_credit(m, y, pu)
    )

    # Attribution constraints backing _scrap_process_credit. Exact because
    # eq_one_furnace installs exactly one furnace: the bound zeroes every other
    # furnace and the equality hands all the scrap to the installed one. The 1.05
    # factor is the tightest valid bound, from eq_steel with p_scrap_yield = 1/1.05.
    m.eq_scrap_f_ub = py.Constraint(
        m.y * m.pu * m.furnace,
        rule=lambda m, y, pu, f: m.v_scrap_f[y, pu, f] <= 1.05 * m.p_steel_out[y, pu] * m.v_inst_furnace[y, pu, f],
        doc='scrap can only be attributed to the installed furnace'
    )
    m.eq_scrap_f_total = py.Constraint(
        m.y * m.pu,
        rule=lambda m, y, pu: sum(m.v_scrap_f[y, pu, f] for f in m.furnace) == sum(m.v_scrap[y, pu, g] for g in m.grade),
        doc='attributed scrap adds up to the scrap actually consumed'
    )
    m.eq_e_in = py.Constraint(
        m.y * m.energy_carrier * m.pu,
        rule=lambda m, y, c, pu: m.v_e_in[y, 'Natural Gas', pu] + m.v_e_in[y, 'Biomethane', pu] == (m.v_sec[y, 'Natural Gas', pu] + m.v_sec[y, 'Biomethane', pu]) * m.p_steel_out[y, pu] if c in ['Natural Gas', 'Biomethane'] else m.v_e_in[y, c, pu] == m.v_sec[y, c, pu] * m.p_steel_out[y, pu]
    )
    m.eq_q_carbon = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: m.v_q_carbon[y, pu] == m.v_sce[y, pu] * m.p_steel_out[y, pu])

    # Carbon cost after free allowances
    m.eq_carbon_cost = py.Constraint(
        m.y * m.pu,
        rule=lambda m, y, pu: (
            m.v_carbon_cost[y, pu] >= (
                m.v_q_carbon[y, pu]
                - sum(m.p_benchmark[f] * m.v_inst_furnace[y, pu, f] for f in m.furnace)
                  * m.p_steel_out[y, pu] * m.p_free_share[y]
            ) * m.p_carbon_cost[y, m.p_pu_region[pu]]
        ),
        doc='carbon cost = max(0, (emissions - free_allowance) * price)'
    )

    m.eq_init_furnace = py.Constraint(m.y * m.pu * m.furnace, rule=lambda m, y, pu, f: m.v_inst_furnace[y, pu, f] == m.p_inst[pu, f] if y == m.y.first() else py.Constraint.Skip)
    m.eq_one_furnace = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: sum(m.v_inst_furnace[y, pu, f] for f in m.furnace) == 1)
    m.eq_tech_inst = py.Constraint(m.y * m.pu * m.furnace * m.tech, rule=lambda m, y, pu, f, t: m.v_inst_tech[y, pu, f, t] <= m.v_inst_furnace[y, pu, f])
    m.eq_trl = py.Constraint(m.y * m.pu * m.furnace, rule=lambda m, y, pu, f: m.v_inst_furnace[y, pu, f] <= 0 if y <= m.p_trl[f] else py.Constraint.Skip)
    m.eq_max_ec = py.Constraint(m.y * m.energy_carrier, rule=lambda m, y, c: py.Constraint.Skip if m.p_max_ec[y, c] >= 1e5 else sum(m.v_e_in[y, c, pu] for pu in m.pu) <= m.p_max_ec[y, c])

    # ==========================================================================
    # INVESTMENT WINDOWS
    # ==========================================================================
    # Switching to another furnace type is allowed only on a grid anchored at
    # 2028 with a spacing of _investment_window years (2 in the paper).
    # Relining the same furnace type stays possible in every year.
    _investment_years = set(range(2028, 2066, _investment_window))

    # Planned new furnaces are snapped to the next investment year
    def _snap_to_investment_year(orig_year):
        for iy in sorted(_investment_years):
            if iy >= orig_year:
                return iy
        return max(_investment_years)

    _snapped_years = {}
    for pu_id in new_plant_df.index:
        if new_plant_df.loc[pu_id, 'status'] != 'announced':
            _snapped_years[pu_id] = _snap_to_investment_year(int(new_plant_df.loc[pu_id, 'start year']))

    m.eq_predefined_new_furnace = py.Constraint(
        m.y * m.pu,
        rule=lambda m, y, pu: (
            m.v_inst_furnace[y, pu, m.p_new_furnace_type[pu]] == 1
            if y > m.y.first() and pu in _snapped_years and y == _snapped_years[pu]
            else py.Constraint.Skip
        ),
        doc='predefined new furnace snapped to the investment grid'
    )

    for _y in m.y:
        if _y in _investment_years or _y == m.y.first():
            continue
        for _pu in m.pu:
            for _f in m.furnace:
                m.v_switch_furnace[_y, _pu, _f].fix(0)

    # Capacity that may switch furnace type per investment year, scaled with the
    # window so that the average turnover stays at 8 Mt/yr for any window length
    _max_new_furnace_investment = 8 * _investment_window

    m.eq_max_new_furnace_investment = py.Constraint(
        m.y,
        rule=lambda m, y: (
            sum(m.v_switch_furnace[y, pu, f] * m.p_steel_cap[y, pu]
                for pu in m.pu for f in m.furnace)
            <= _max_new_furnace_investment
        ),
        doc='maximum investment in new furnace types per investment window'
    )

    m.eq_no_inv_2025 = py.Constraint(
        m.pu * m.furnace,
        rule=lambda m, pu, f: m.v_inv_furnace[2025, pu, f] == 0,
        doc='no investments allowed in 2025'
    )

    # ==========================================================================
    # CONSTRAINTS - MATERIAL
    # ==========================================================================
    m.eq_steel = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: m.p_steel_out[y, pu] == sum(m.v_scrap[y, pu, g] for g in m.grade) * m.p_scrap_yield + m.v_ore[y, pu] * m.p_ore_yield + m.v_pig_iron[y, pu] * m.p_scrap_yield)
    m.eq_material_limits = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: m.v_ore[y, pu] <= sum(m.v_inst_furnace[y, pu, f] * m.p_steel_cap[y, pu] for f in m.furnace if f != 'EAF'))
    m.eq_min_scrap_eaf = py.Constraint(
        m.y * m.pu,
        rule=lambda m, y, pu: (
            sum(m.v_scrap[y, pu, g] for g in m.grade) >=
            (0.3 * m.p_product_grade[pu] + 0.65 * (1 - m.p_product_grade[pu]))
            * m.v_inst_furnace[y, pu, 'EAF'] * m.p_steel_out[y, pu]
        ),
        doc='minimum scrap rate in EAF (differentiated by product grade)'
    )
    m.eq_scrap_balance = py.Constraint(m.y * m.grade, rule=lambda m, y, g: sum(m.v_scrap[y, pu, g] for pu in m.pu) == m.v_scrap_EU[y, g] + m.v_scrap_import[y, g])
    m.eq_scrap_EU = py.Constraint(m.y * m.grade, rule=lambda m, y, g: m.p_scrap_EU[y, g] == m.v_scrap_EU[y, g] + sum(m.v_scrap_export[y, g, dest] for dest in m.export_dest) + m.v_scrap_stockpile[y, g])
    m.eq_scrap_export_limit = py.Constraint(m.y * m.grade * m.export_dest, rule=lambda m, y, g, dest: m.v_scrap_export[y, g, dest] <= m.p_scrap_export_limit[y, g, dest])
    m.eq_scrap_import_limit = py.Constraint(m.y * m.grade, rule=lambda m, y, g: m.v_scrap_import[y, g] <= m.p_scrap_import_limit[y, g])
    m.eq_max_scrap_bf = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: py.Constraint.Skip if m.p_steel_out[y, pu] == 0 else sum(m.v_scrap[y, pu, g] for g in m.grade) / m.p_steel_out[y, pu] <= sum(0.3 * m.v_inst_furnace[y, pu, f] for f in m.furnace if f == 'BF') + (1 - sum(m.v_inst_furnace[y, pu, f] for f in m.furnace if f == 'BF')))
    m.eq_max_pig_iron_bf = py.Constraint(m.y * m.pu, rule=lambda m, y, pu: py.Constraint.Skip if m.p_steel_out[y, pu] == 0 else m.v_pig_iron[y, pu] / m.p_steel_out[y, pu] <= sum(0.3 * m.v_inst_furnace[y, pu, f] for f in m.furnace if f == 'BF') + (1 - sum(m.v_inst_furnace[y, pu, f] for f in m.furnace if f == 'BF')))

    # HQ product quality: at most 10% LQ scrap and a scrap rate of at most 50%
    _max_lq_in_hq = 0.10
    _max_scrap_hq = 0.50

    m.eq_hq_scrap_only = py.Constraint(
        m.y * m.pu,
        rule=lambda m, y, pu: m.v_scrap[y, pu, 'LQ'] <= _max_lq_in_hq * m.p_product_grade[pu] * m.p_steel_out[y, pu] + (1 - m.p_product_grade[pu]) * m.p_steel_out[y, pu]
    )
    m.eq_max_scrap_hq = py.Constraint(
        m.y * m.pu,
        rule=lambda m, y, pu: py.Constraint.Skip if m.p_steel_out[y, pu] == 0 else sum(m.v_scrap[y, pu, g] for g in m.grade) / m.p_steel_out[y, pu] <= _max_scrap_hq * m.p_product_grade[pu] + (1 - m.p_product_grade[pu])
    )

    # ==========================================================================
    # OBJECTIVE FUNCTION
    # ==========================================================================
    def objective_function(m):
        npv = 0
        for y in m.y:
            value = m.v_capex[y] + m.v_opex[y] + m.v_depreciation[y]
            year = y - m.y.first()
            npv += value / (1 + m.p_wacc) ** year
        return npv

    m.obj_func = py.Objective(expr=objective_function, sense=py.minimize)

    return m


# ==============================================================================
# SOLVE
# ==============================================================================
def solve_model(m, run, results_dir):
    """Solve with Gurobi; the solver log is written next to the results."""
    os.makedirs(results_dir, exist_ok=True)
    solver = py.SolverFactory('gurobi')
    solver.options.update(SOLVER_OPTIONS)
    solver.options['mipgap'] = run['mipgap']
    solver.options['LogFile'] = os.path.join(results_dir, 'gurobi.log')
    return solver.solve(m, tee=True)


def is_feasible(solution):
    return (
        solution.solver.status in (py.SolverStatus.ok, py.SolverStatus.aborted)
        and solution.solver.termination_condition in (
            py.TerminationCondition.optimal,
            py.TerminationCondition.feasible,
            py.TerminationCondition.maxTimeLimit,
        )
    )


# ==============================================================================
# RESULTS
# ==============================================================================
def _value(v):
    """Variable value with solver noise below 1e-3 set to zero."""
    val = v.value
    return 0 if val is None or abs(val) < 1e-3 else val


def _to_excel(component, sets, results_dir, values):
    """Write a 1- to 4-dimensional component to <name>.xlsx.

    1-D and 2-D components go to a single sheet 'data' (rows = first set).
    3-D components get one sheet per element of the first set (usually years).
    4-D components (v_inst_tech) are summed over the third set (furnace).
    """
    path = os.path.join(results_dir, f'{component.name}.xlsx')
    dim = len(sets)
    if dim == 1:
        data = pd.DataFrame(index=sets[0], columns=['value'])
        for x in sets[0]:
            data.loc[x, 'value'] = values(component[x])
        data.to_excel(path, sheet_name='data', index=True)
    elif dim == 2:
        data = pd.DataFrame(index=sets[0], columns=sets[1])
        for x in sets[0]:
            for y in sets[1]:
                data.loc[x, y] = values(component[x, y])
        data.to_excel(path, sheet_name='data', index=True)
    elif dim == 3:
        with ExcelWriter(path) as writer:
            for x in sets[0]:
                data = pd.DataFrame(index=sets[1], columns=sets[2])
                for y in sets[1]:
                    for z in sets[2]:
                        data.loc[y, z] = values(component[x, y, z])
                data.to_excel(writer, sheet_name=str(x), index=True)
    elif dim == 4:
        with ExcelWriter(path) as writer:
            for x in sets[0]:
                data = pd.DataFrame(index=sets[1], columns=sets[3])
                for y in sets[1]:
                    for z in sets[3]:
                        data.loc[y, z] = sum(component[x, y, f, z].value or 0 for f in sets[2])
                data.to_excel(writer, sheet_name=str(x), index=True)


def save_results(m, results_dir):
    """Write the result files that plots.ipynb reads."""
    os.makedirs(results_dir, exist_ok=True)
    par = lambda p: p
    for comp, sets in [
        (m.p_steel_cap, (m.y, m.pu)),
        (m.p_steel_out, (m.y, m.pu)),
        (m.p_scrap_EU, (m.y, m.grade)),
    ]:
        _to_excel(comp, sets, results_dir, par)
    for comp, sets in [
        (m.v_e_in, (m.y, m.energy_carrier, m.pu)),
        (m.v_q_carbon, (m.y, m.pu)),
        (m.v_scrap, (m.y, m.pu, m.grade)),
        (m.v_ore, (m.y, m.pu)),
        (m.v_pig_iron, (m.y, m.pu)),
        (m.v_opex, (m.y,)),
        (m.v_inst_furnace, (m.y, m.pu, m.furnace)),
        (m.v_inv_furnace, (m.y, m.pu, m.furnace)),
        (m.v_inst_tech, (m.y, m.pu, m.furnace, m.tech)),
        (m.v_reinvest_year, (m.y, m.pu)),
        (m.v_depreciation_factor, (m.y, m.pu, m.furnace)),
        (m.v_scrap_EU, (m.y, m.grade)),
        (m.v_scrap_export, (m.y, m.grade, m.export_dest)),
        (m.v_scrap_import, (m.y, m.grade)),
    ]:
        _to_excel(comp, sets, results_dir, _value)


def save_status(run, results_dir, start_time, solution=None, m=None, error=None):
    """Write solver_status.json with the run settings and headline numbers."""
    os.makedirs(results_dir, exist_ok=True)
    end_time = datetime.now()
    status = {
        'code': run['code'],
        'description': run['description'],
        'start_time': start_time.isoformat(),
        'end_time': end_time.isoformat(),
        'elapsed_seconds': (end_time - start_time).total_seconds(),
        'solver_settings': dict(SOLVER_OPTIONS, mipgap=run['mipgap']),
        'levers': {k: run[k] for k in
                   ('scrap_index', 'h2_price', 'ore_price', 'hq_share_shift', 'investment_window')},
    }
    if error is not None:
        status['status'] = 'ERROR'
        status['error_message'] = str(error)
    elif solution is None:
        status['status'] = 'NO_SOLUTION'
    else:
        status['solver_status'] = str(solution.solver.status)
        status['termination_condition'] = str(solution.solver.termination_condition)
        if is_feasible(solution):
            status['status'] = 'FEASIBLE'
            status['objective_value'] = py.value(m.obj_func)
            status['total_capex_bn'] = round(sum(m.v_capex[y].value for y in m.y) / 1e3, 2)
            status['total_opex_bn'] = round(sum(m.v_opex[y].value for y in m.y) / 1e3, 2)
            status['total_emissions_mt'] = round(sum(m.v_q_carbon[y, pu].value for y in m.y for pu in m.pu), 2)
        else:
            status['status'] = 'INFEASIBLE'
    with open(os.path.join(results_dir, 'solver_status.json'), 'w') as f:
        json.dump(status, f, indent=2)
    return status
