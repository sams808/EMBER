# Getting the data

**This repository contains no Hanford tank inventory data.** Ember reads the
Best-Basis Inventory as it is published through PNNL's
[PHOENIX](https://phoenix.pnnl.gov) (Hanford Online Information Exchange).
Each user downloads the tables from PHOENIX and places them next to Ember.

## What to download

From [phoenix.pnnl.gov](https://phoenix.pnnl.gov), the Best-Basis Inventory
tables, exported as CSV:

| Table | Save it as | Needed? |
|---|---|---|
| Tank waste composition: every analyte (chemicals and radionuclides) by tank, waste phase and waste type | `Hanford.csv` | yes |
| Tank attributes: type, capacity, integrity, service dates | `Tank_attributes.csv` | optional |

Ember reads the PHOENIX export as it comes: keep the column names and the
values unchanged, only rename the files.

**`Hanford.csv`** must have the columns `WasteSiteId, Analyte, WastePhase,
WasteType, Inventory, Units`. Ember also uses `Inventory_RSD, Volume,
VolumeUnits, VolumeRSD, ComponentDensity, DensityUnits,
AdjustedConcentration, AdjustedConcentrationUnits, DecayDate, PublishedDate,
CCBLog` when present. Values written as `undefined`, `NA` or left blank are
read as missing.

**`Tank_attributes.csv`** is joined onto the composition data by tank name
(`Name` or `WasteSiteId`), with columns such as `TankType, Capacity,
TankStatus, TankIntegrity, InServiceDate`. Without it Ember still runs; the
tank-attribute page and the grouping by single- or double-shell tank
need it.

## Where to put the files

| How Ember is run | Folder for `Hanford.csv` and `Tank_attributes.csv` |
|---|---|
| From source (`python qt_main.py` or `Ember.bat`) | the repository folder, next to `qt_main.py` |
| Built executable | next to `Ember.exe` (`dist\Ember\`) |
| Anywhere else | any folder: open the file with **File → Open data file…** |

On launch, **File → Open default dataset** looks for `Hanford.csv` in the
application folder, then in the current working folder, and takes
`Tank_attributes.csv` from the same place. The status bar then reports the
number of records and tanks. Ember writes a cache
(`Hanford.cleaned.ember_v3.parquet`) next to the CSV to open faster the next
time; it is rebuilt when the CSV changes and can be deleted at any time.

Both file names are excluded from git in this repository (`.gitignore`), so
a downloaded copy is never committed by mistake.

## Which export the documentation refers to

The numbers quoted in `NOTICE.md` and in the release notes come from the
PHOENIX export of 2026-11-16: 46,597 records, 177 tanks, published
2015–2026. A later export gives different numbers; Ember shows the
publication dates of whatever file it has loaded in its header.

## Specific activities

Curies are converted to grams with the specific activities PHOENIX publishes
with the inventory. These 50 per-nuclide constants (Ci/g) are written into
`reference_data.py`, with the half-life calculation as a cross-check; they
are reference constants, not tank data, and need no download.

## Tests

Tests that need the real export are marked `requires_real_data` and are
skipped when `Hanford.csv` is absent. To run them, place the export in the
repository folder as above.

## Citing the data

> Brulotte, P.J., and Christensen, K.C. "Tri-Party Agreement databases,
> access mechanism and procedures". United States. doi:10.2172/10112540.
> https://www.osti.gov/servlets/purl/10112540
>
> "PNNL Hanford Online Information Exchange (PHOENIX)", Pacific Northwest
> National Laboratory, Richland WA, U.S. Department of Energy.
> https://phoenix.pnnl.gov

Cite the export date of the copy used. Ember is an independent project, not
produced or endorsed by PNNL or the U.S. Department of Energy.
