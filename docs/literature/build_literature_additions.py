"""Build data/raw/literature_additions.csv from values transcribed from open-access sources.

Every number below was copied from a table in the cited open-access paper (or, for
Abdul Samad et al., from the CC BY 4.0 Mendeley Data workbook linked to the Data in Brief
article). Nothing is digitised from figures. The output schema is exactly the header of
data/raw/forest_biomass.csv plus: source_doi, source_table, digitised, notes.

Conventions (match forest_biomass.csv):
  temperature degC; torrefaction_time_min = isothermal HOLD time (ramp excluded);
  N_flow_rate mL/min; heating_rate degC/min; particle_size_mm; HHV MJ/kg;
  proximate (volatile_carbon, fixed_carbon, ash) on a DRY basis when the source allows
  conversion (moisture reported separately); solid_yield as reported, basis in `notes`.
  Feedstock properties are always the RAW feedstock's (never torrefied product's);
  torrefied-product properties go only into tor_solid_* / energy_yield columns.

Run:  python docs/literature/build_literature_additions.py <path-to-mendeley-xlsx>
(the xlsx is the CC BY 4.0 file "Data Physicochemical Raw and Torrefied Wood Sawdust.xlsx",
 https://doi.org/10.17632/v7gcxxwmst.1). Without it, the Abdul Samad et al. rows are skipped.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADER = next(csv.reader(open(ROOT / "data/raw/forest_biomass.csv", encoding="latin-1")))
EXTRA = ["source_doi", "source_table", "digitised", "notes"]
KCAL = 4.1868e-3  # kcal/kg -> MJ/kg

rows = []


def add(feed, runs, src, table, note):
    """feed: dict of raw-feedstock columns; runs: list of dicts of run columns."""
    for r in runs:
        row = {c: "" for c in HEADER + EXTRA}
        row.update(feed)
        row.update(r)
        row.update({"Category": "Forest Biomass", "source_doi": src, "source_table": table,
                    "digitised": 0, "notes": note + (("; " + r.pop("_n")) if "_n" in r else "")})
        row.pop("_n", None)
        rows.append(row)


def dry(vm, fc, ash, m):
    """as-received proximate -> dry basis."""
    f = 100.0 / (100.0 - m)
    return round(vm * f, 2), round(fc * f, 2), round(ash * f, 2)


# ---------------------------------------------------------------- 1. Lin et al. 2022
# BioResources 17(1):316-328. Table 1 (raw), Tables 2-3 (mass & energy yield), Table 4 (HHV, kcal/kg)
SRC = "10.15376/biores.17.1.316-328"
common = dict(format="ground (<40 mesh)", reactor_type="tube furnace", particle_size_mm=0.42,
              N_flow_rate=100)
NOTE = ("Taiwan wood-utilisation-centre residues; yield = torrefied mass/raw mass x100 as defined by authors "
        "(raw not stated to be oven-dried, raw MC given) -> basis as-received/unspecified; "
        "proximate converted from as-received to dry basis with reported MC; hemicellulose = holocellulose - "
        "alpha-cellulose (derived); HHV oven-dry, converted from kcal/kg; N,S not detected; 5 g sample")
cj_vm, cj_fc, cj_ash = dry(73.39, 14.18, 0.50, 11.93)
feed_cj = dict(biomass="Cryptomeria japonica wood residue (softwood)", moisture_content=11.93,
               cellulose=43.80, hemicellulose=round(64.57 - 43.80, 2), lignin=30.66, extractives=7.80,
               volatile_carbon=cj_vm, fixed_carbon=cj_fc, ash=cj_ash, C=50.14, H=6.68, O=43.18,
               higher_heating_value=round(5119.97 * KCAL, 2), **common)
ac_vm, ac_fc, ac_ash = dry(74.18, 15.90, 0.19, 9.73)
feed_ac = dict(biomass="Acacia confusa wood residue (hardwood)", moisture_content=9.73,
               cellulose=47.58, hemicellulose=round(72.64 - 47.58, 2), lignin=20.63, extractives=9.03,
               volatile_carbon=ac_vm, fixed_carbon=ac_fc, ash=ac_ash, C=47.18, H=6.64, O=45.55,
               higher_heating_value=round(4654.18 * KCAL, 2), **common)
times = [10, 20, 30, 40, 50, 60]
cj = {290: [(95.23, 95.85), (73.37, 80.03), (65.46, 74.08), (61.70, 71.68), (59.04, 69.23), (55.97, 67.75)],
      310: [(84.65, 87.05), (60.50, 70.82), (51.63, 64.42), (47.35, 59.28), (47.29, 59.91), (46.73, 58.89)],
      330: [(62.04, 72.14), (46.18, 58.77), (43.66, 56.32), (42.83, 55.74), (42.75, 55.49), (41.30, 53.69)]}
cj_hhv = {290: [5153.62, 5584.51, 5793.89, 5947.78, 6003.77, 6197.23],
          310: [5265.33, 5992.92, 6387.95, 6410.16, 6486.78, 6452.62],
          330: [5953.27, 6516.04, 6605.17, 6663.84, 6645.46, 6656.28]}
ac = {290: [(82.19, 89.13), (73.22, 81.05), (70.08, 80.26), (63.4, 76.18), (61.17, 74.13), (58.67, 73.01)],
      310: [(67.21, 75.05), (56.14, 67.26), (46.89, 63.37), (45.83, 62.11), (44.53, 61.28), (41.01, 57.13)],
      330: [(68.27, 78.06), (43.52, 58.71), (40.70, 56.73), (40.43, 56.46), (40.15, 56.28), (39.92, 56.15)]}
ac_hhv = {290: [5047.17, 5151.89, 5330.26, 5592.36, 5640.25, 5791.75],
          310: [5197.09, 5576.06, 6289.94, 6307.46, 6404.85, 6483.62],
          330: [5321.60, 6278.65, 6487.26, 6499.51, 6523.97, 6546.40]}
for feed, data, hhv, tab in [(feed_cj, cj, cj_hhv, "Table 1; Table 2; Table 4"),
                             (feed_ac, ac, ac_hhv, "Table 1; Table 3; Table 4")]:
    runs = []
    for T, vals in data.items():
        for t, (my, ey), h in zip(times, vals, hhv[T]):
            runs.append(dict(torrefaction_temp=T, torrefaction_time_min=t, solid_yield=my, energy_yield=ey,
                             tor_solid_HHV=round(h * KCAL, 2)))
    add(feed, runs, SRC, tab, NOTE)

# ---------------------------------------------------------------- 2. Pierre et al. 2011
# BioResources 6(2):1204-1218. Table 2 (mass loss, oven-dry), Table 3 (AIM, extractives), Table 4 (VM, FC, HHV)
SRC = "10.15376/biores.6.2.1204-1218"
common = dict(format="wood blocks 5x1.5x20 cm", reactor_type="batch", particle_size_mm=15,
              heating_rate=5, N_flow_rate=5000, moisture_content=0)
NOTE = ("France, sapwood boards; samples oven-dried (103 C) before treatment -> solid_yield = 100 - mass loss on "
        "oven-dry basis; temperature = set/plateau temperature, time = plateau duration (1 h or 5 h); "
        "lignin = acid-insoluble material (Klason-type); cellulose+hemicellulose reported only together as "
        "acid-soluble material (pine 65.31, oak 74.4) so left blank; ash = 100 - VM - FC (derived); "
        "moisture_content 0 = oven-dry feed; particle_size = block thickness")
feed_mp = dict(biomass="Maritime pine (Pinus pinaster) sapwood", lignin=29.3, extractives=5.4,
               volatile_carbon=79.0, fixed_carbon=20.3, ash=round(100 - 79.0 - 20.3, 1),
               higher_heating_value=20.0, **common)
feed_po = dict(biomass="Pedunculate oak (Quercus robur) sapwood", lignin=17.92, extractives=7.7,
               volatile_carbon=79.6, fixed_carbon=19.9, ash=round(100 - 79.6 - 19.9, 1),
               higher_heating_value=19.26, **common)
mp = [(220, 60, 5.5, 20.37), (220, 300, 6.0, 20.2), (250, 60, 11.0, 20.45), (250, 300, 16.0, 20.84),
      (280, 60, 23.5, 21.70), (280, 300, 33.3, 23.07)]
po = [(220, 60, 5.7, 19.8), (220, 300, 11.4, 19.94), (250, 60, 19.0, 20.25), (250, 300, 23.4, 20.79),
      (280, 60, 32.9, 21.45), (280, 300, 48.7, 22.71)]
for feed, data in [(feed_mp, mp), (feed_po, po)]:
    add(feed, [dict(torrefaction_temp=T, torrefaction_time_min=t, solid_yield=round(100 - ml, 1),
                    tor_solid_HHV=h) for T, t, ml, h in data],
        SRC, "Table 2; Table 3; Table 4", NOTE)

# ---------------------------------------------------------------- 3. Carrasco et al. 2013 (fluidised bed)
# BioResources 8(4):5067-5082. Table 3 (mass loss), Table 4 (GCV), Table 5 (proximate), Table 6 (ultimate)
SRC = "10.15376/biores.8.4.5067-5082"
ro_vm, ro_fc, ro_ash = dry(77.0, 17.7, 0.2, 5.2)
feed_ro = dict(biomass="Red oak (Quercus rubra) debarked sawmill chips", moisture_content=5.2,
               volatile_carbon=ro_vm, fixed_carbon=ro_fc, ash=ro_ash, C=46.8, H=6.9, N=2.1, S=0, O=44.2,
               higher_heating_value=17.73)
NOTE13 = ("West Virginia sawmill; bench fluidised reactor, 10 g, N2 35 L/min, sample dropped into hot reactor "
          "(no ramp); feed at 5.15% MC and mass loss = (Mi-Mf)/Mi on as-received feed -> solid_yield = 100 - "
          "mass loss, as-received basis (dry-basis approx. = value/0.9485); proximate converted to dry basis; "
          "HHV = gross calorific value 17,732 kJ/kg (basis not stated); raw N 2.1% as reported (high for wood); "
          "mean of 1-3 replicate runs")
ml13 = [(230, 10, 19.0), (230, 20, 22.1), (230, 30, 23.2), (270, 10, 39.6), (300, 10, 51.8), (300, 20, 56.9),
        (300, 30, 57.9), (330, 10, 69.3), (330, 30, 75.8)]
gcv13 = {(230, 10): 19.695, (270, 10): 21.202, (300, 10): 21.948, (330, 10): 25.278}
ult13 = {(230, 10): (50.3, 5.9, 2.6, 0), (300, 10): (53.5, 5.5, 2.5, 0), (300, 30): (57.1, 5.3, 2.6, 0),
         (330, 10): (66.1, 4.9, 2.3, 0)}
runs = []
for T, t, ml in ml13:
    r = dict(torrefaction_temp=T, torrefaction_time_min=t, solid_yield=round(100 - ml, 1),
             format="flour 0.5-0.71 mm", reactor_type="fluidized bed", particle_size_mm=0.6,
             N_flow_rate=35000)
    if (T, t) in gcv13:
        r["tor_solid_HHV"] = gcv13[(T, t)]
    if (T, t) in ult13:
        r["tor_solid_C"], r["tor_solid_H"], r["tor_solid_N"], r["tor_solid_S"] = ult13[(T, t)]
    runs.append(r)
add(feed_ro, runs, SRC, "Table 3; Table 4; Table 5; Table 6", NOTE13)

# ---------------------------------------------------------------- 4. Carrasco et al. 2014 (pilot rotary kiln)
# BioResources 9(3):5417-5437. Table 4 (mass loss, GCV, energy yield), Table 6 (ultimate)
SRC = "10.15376/biores.9.3.5417-5437"
NOTE14 = ("same red-oak sawmill source as Carrasco et al. 2013 (raw ultimate and GCV identical in Table 6/4; raw "
          "proximate taken from the 2013 paper, Table 5, dry basis) -> treat as SAME feedstock series, different "
          "reactor; chips 2.0-9.51 mm oven-dried (107 C, 72 h) before torrefaction -> solid_yield = 100 - mass loss, "
          "dry basis; pilot rotary kiln, ~827 g, N2 35 L/min, 1 rpm; authors' time label = 20-min ramp from 200 C "
          "+ hold; torrefaction_time_min here = hold only (label - 20); moisture_content = 7 (before drying)")
ml14 = [(250, 20, 13.3, 20.638, 100.9), (250, 35, 16.0, 21.136, 100.1), (250, 50, 19.6, 21.129, 95.8),
        (250, 80, 19.7, 21.199, 96.0), (275, 20, 19.3, 21.416, 97.5), (275, 35, 25.1, None, None),
        (275, 50, 26.4, 21.631, 89.8), (275, 80, 27.8, 22.412, 91.2), (300, 20, 33.5, 22.307, 83.6),
        (300, 35, 40.8, 24.175, 80.7), (300, 50, 44.3, 24.484, 76.9), (300, 80, 46.1, 26.189, 79.6),
        (325, 20, 52.9, 26.592, 70.7), (325, 35, 55.7, None, None), (325, 50, 58.1, 28.896, 68.4),
        (325, 80, 57.9, 28.663, 68.1)]
ult14 = {(250, 20): (51.6, 5.9, 2.1), (250, 35): (53.8, 5.8, 2.5), (250, 50): (54.6, 6.0, 2.2),
         (250, 80): (53.8, 5.7, 2.4), (275, 20): (54.0, 5.7, 2.1), (275, 35): (56.6, 5.6, 2.0),
         (275, 50): (55.1, 5.8, 2.0), (275, 80): (56.0, 5.6, 2.1), (300, 20): (57.7, 6.1, 2.1),
         (300, 35): (61.9, 5.4, 2.2), (300, 50): (62.2, 5.2, 2.0), (300, 80): (66.5, 4.9, 2.1),
         (325, 20): (66.6, 5.0, 2.2), (325, 35): (70.4, 4.6, 2.4), (325, 50): (72.2, 4.6, 2.3),
         (325, 80): (72.1, 4.5, 2.1)}
runs = []
for T, lab, ml, gcv, ey in ml14:
    C, H, N = ult14[(T, lab)]
    r = dict(torrefaction_temp=T, torrefaction_time_min=lab - 20, solid_yield=round(100 - ml, 1),
             format="chips 2.0-9.51 mm", reactor_type="rotary kiln (pilot)", particle_size_mm=5.8,
             N_flow_rate=35000, tor_solid_C=C, tor_solid_H=H, tor_solid_N=N, tor_solid_S=0,
             _n=f"authors' label RO-{T}-{lab}")
    if gcv:
        r["tor_solid_HHV"], r["energy_yield"] = gcv, ey
    runs.append(r)
feed_ro14 = dict(feed_ro, moisture_content=7)
add(feed_ro14, runs, SRC, "Table 2; Table 4; Table 6", NOTE14)

# ---------------------------------------------------------------- 5. Processes 2022, 10, 1912 (rotary kiln, ENplus pellets)
SRC = "10.3390/pr10101912"
feed_wp = dict(biomass="Commercial ENplus A1 wood pellets (species not stated)", format="pellets",
               moisture_content=5.22, volatile_carbon=84.50, fixed_carbon=15.30, ash=0.22, C=51.40, H=6.28,
               N=0.080, S=0.008, O=41.90, reactor_type="rotary kiln (bench, 80 L)", N_flow_rate=10000)
NOTE = ("Germany; 5 kg per run, drying stage at 105 C then torrefaction; hold 20 min at set reactor temperature "
        "(Section 3.1 / Table 3); solid_yield = 100 - manually determined mass loss (Table 3, Delta m_man) on the "
        "as-received pellet charge (MC 5.22%) -> as-received basis; NOTE text/Fig. 3a give solid yields of 84% "
        "(200 C) and 41.1% (270 C), slightly different from Table 3; raw HHV not reported (only NCV 18.0 MJ/kg "
        "a.r.) so left blank; raw proximate/ultimate on dry basis (Table 6)")
tab6 = {200: (54.20, 5.40, 0.030, 0.007), 230: (59.90, 5.80, 0.047, 0.015), 250: (71.00, 4.51, 0.070, 0.0015),
        270: (75.20, 4.29, 0.070, 0.0015)}
add(feed_wp, [dict(torrefaction_temp=T, torrefaction_time_min=20, solid_yield=100 - dm,
                   tor_solid_C=tab6[T][0], tor_solid_H=tab6[T][1], tor_solid_N=tab6[T][2], tor_solid_S=tab6[T][3])
              for T, dm in [(200, 12), (230, 29), (250, 50), (270, 57)]],
    SRC, "Table 3; Table 6", NOTE)

# ---------------------------------------------------------------- 6. Energies 2025, 18, 458 (poplar pellets, muffle furnace)
SRC = "10.3390/en18030458"
feed_pp = dict(biomass="Poplar wood chips incl. bark, pelletised (Austria)", format="pellets 6 mm",
               particle_size_mm=6, moisture_content=7, volatile_carbon=82, fixed_carbon=16, ash=2, C=48.7, H=6.0,
               N=0.2, O=42.9, reactor_type="batch (retort in muffle furnace)")
NOTE = ("~1 kg per run in N2-flushed retort; heating <10 K/min, 20 min hold at PEAK SAMPLE-SURFACE temperature "
        "(MF285/310/325/340); solid_yield = dry-basis solid yield row of Table 1 (as-received and daf rows also "
        "given); Table 1 values reported as integers; raw O from Table 2 (PDF text layer partly garbled, "
        "O = 42.9 consistent with C+H+N+ash closure); heating_rate left blank (only '<10 K/min')")
pp = [(285, 70, 59.5, 5.2), (310, 54, 64.3, 4.8), (325, 45, 68.2, 3.9), (340, 41, 69.7, 3.6)]
add(feed_pp, [dict(torrefaction_temp=T, torrefaction_time_min=20, solid_yield=y, tor_solid_C=C, tor_solid_H=H)
              for T, y, C, H in pp], SRC, "Table 1; Table 2", NOTE)

# ---------------------------------------------------------------- 7. Abdul Samad et al. Data in Brief 2026 (Mendeley CC BY 4.0)
SRC = "10.1016/j.dib.2025.112438"
NOTE = ("Malaysia sawmill sawdust; dataset doi:10.17632/v7gcxxwmst.1 (CC BY 4.0), sheet 'Properties Raw and "
        "Torrefied'; vertical tubular reactor, ~10 g, 0.5-1 mm, N2 10 mL/min (purge), 10 C/min to set T, "
        "hold = residence time; sawdust oven-dried to <15% MC before torrefaction (exact MC not given); "
        "mass yield basis not stated; raw proximate dry basis; triplicate means. QUALITY FLAGS: several energy "
        "yields >100% (Seraya) and raw/torrefied N of 3-7 wt% (Chengal, Kulim) are implausible for wood - "
        "verify with authors before use")
if len(sys.argv) > 1:
    import openpyxl  # noqa: E402
    ws = openpyxl.load_workbook(sys.argv[1], data_only=True).active
    cur = None
    for r in ws.iter_rows(min_row=3, values_only=True):
        _, sp, t, T, my, ey, hhv, ef, vm, fc, ash, C, H, N, O, S, hc, oc = r[:18]
        if not isinstance(vm, (int, float)):  # header / blank rows
            continue
        if sp:
            cur = dict(biomass=f"{sp} tropical hardwood sawdust (Malaysia)", format="sawdust 0.5-1 mm",
                       particle_size_mm=0.75, reactor_type="tube reactor", heating_rate=10, N_flow_rate=10,
                       volatile_carbon=round(vm, 2), fixed_carbon=round(fc, 2), ash=round(ash, 2), C=round(C, 2),
                       H=round(H, 2), N=round(N, 2), S=round(S, 2), O=round(O, 2),
                       higher_heating_value=round(hhv, 2))
            continue
        if t is None:
            continue
        add(cur, [dict(torrefaction_temp=T, torrefaction_time_min=t, solid_yield=round(my, 2),
                       energy_yield=round(ey, 2), tor_solid_HHV=round(hhv, 2), tor_solid_C=round(C, 2),
                       tor_solid_H=round(H, 2), tor_solid_N=round(N, 2), tor_solid_S=round(S, 2))],
            SRC, "Mendeley Data xlsx (all rows); article Specifications table", NOTE)

# ---------------------------------------------------------------- write
out = ROOT / "data/raw/literature_additions.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(HEADER + EXTRA)
    for i, r in enumerate(rows):
        r[HEADER[0]] = i
        w.writerow([r.get(c, "") for c in HEADER + EXTRA])
print(f"wrote {len(rows)} rows, {len({r['biomass'] for r in rows})} feedstock labels -> {out}")
