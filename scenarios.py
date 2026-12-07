"""The 19 model runs reported in the paper.

Every run is the reference case with one or two levers moved:

    scrap_index        s, the scrap availability index of Section 3.2. HQ scrap
                       supply scales with 1 + s, LQ supply with 1 + 0.7 s, scrap
                       export limits with 1 - s, and the discount on domestic
                       scrap is 50 + 50 s EUR/t.
    h2_price           multiplier on the hydrogen price path
    ore_price          multiplier on the iron ore and pig iron prices
    hq_share_shift     share of the total scrap supply reclassified from LQ to HQ
    investment_window  spacing of the furnace-switching grid in years

Every run is solved to a 2% MIP gap, except Window_1yr (2.5%), whose yearly
investment grid has about twice as many free switching binaries.

    group      runs                              where in the paper
    ---------  --------------------------------  ----------------------------------
    scrap      S01-S09 (S03 = reference case)    Section 3 and Appendix B, Table 1, Figures 1-7
    h2price    H2_{low,high}_scrap_{base,high}   Appendix C.1, Figure 8 (with S03, S09)
    oreprice   Ore_low, Ore_high                 Appendix C.2, Figure 9 (with S03)
    window     Window_1yr, Window_3yr            Section 2.4, investment window
    quality    HQ_low, HQ_high                   Section 2.4, scrap quality grades
"""

REFERENCE = {
    'scrap_index': 0.0,
    'h2_price': 1.0,
    'ore_price': 1.0,
    'hq_share_shift': 0.0,
    'investment_window': 2,
    'mipgap': 0.02,
}


def _run(code, group, description, **levers):
    run = dict(REFERENCE, code=code, group=group, description=description)
    run.update(levers)
    return run


_SCRAP_STEPS = [-0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

RUNS = {}

for i, s in enumerate(_SCRAP_STEPS, 1):
    code = f'S{i:02d}'
    label = 'reference case' if s == 0 else f'scrap availability {s:+.0%}'
    RUNS[code] = _run(code, 'scrap', label.capitalize(), scrap_index=s)

for scrap_label, s in [('base', 0.0), ('high', 0.30)]:
    for h2_label, h2 in [('low', 0.8), ('high', 1.2)]:
        code = f'H2_{h2_label}_scrap_{scrap_label}'
        scrap_text = 'Reference scrap availability' if s == 0 else f'Scrap availability {s:+.0%}'
        RUNS[code] = _run(code, 'h2price', f'{scrap_text}, hydrogen price x{h2}',
                          scrap_index=s, h2_price=h2)

RUNS['Ore_low'] = _run('Ore_low', 'oreprice', 'Iron ore and pig iron price -20%', ore_price=0.8)
RUNS['Ore_high'] = _run('Ore_high', 'oreprice', 'Iron ore and pig iron price +20%', ore_price=1.2)

RUNS['Window_1yr'] = _run('Window_1yr', 'window', 'One-year investment window', investment_window=1,
                          mipgap=0.025)
RUNS['Window_3yr'] = _run('Window_3yr', 'window', 'Three-year investment window', investment_window=3)

RUNS['HQ_low'] = _run('HQ_low', 'quality', '10% of scrap supply moved from HQ to LQ', hq_share_shift=-0.10)
RUNS['HQ_high'] = _run('HQ_high', 'quality', '10% of scrap supply moved from LQ to HQ', hq_share_shift=0.10)

GROUPS = {}
for _code, _run_def in RUNS.items():
    GROUPS.setdefault(_run_def['group'], []).append(_code)
