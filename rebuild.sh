#!/usr/bin/env bash
# Rebuilds the processed catalogues from the raw AFAD files in data_raw/.
# Run from the project folder:  bash rebuild.sh
set -euo pipefail
mkdir -p data_processed tables figures

prep () {  # raw file, tag: audit -> study domain and projection -> Mc per half-year
  local f=$1 tag=$2 y0 y1
  y0=$(python3 -c "import pandas as pd; t=pd.to_datetime(pd.read_csv('$f', encoding='utf-8-sig').Date, format='%d/%m/%Y %H:%M:%S'); print(t.min().year, t.max().year)")
  set -- $y0
  python3 src/audit_afad.py "$f" "$tag" "$1-01-01 00:00:00" "$2-12-31 23:59:59" > /dev/null
  python3 src/domain.py "$tag" > /dev/null
  echo "prepared $tag"
}

# 2015-2025 (pilot and undergraduate project)
prep data_raw/afad_lead2012-2014_M4_raw.csv lead2012-2014
prep data_raw/afad_2015_raw.csv 2015
prep data_raw/afad_2016_raw.csv 2016
prep data_raw/afad_2017-2018_raw.csv 2017-2018
prep data_raw/afad_2019-2022_raw.csv 2019-2022
prep data_raw/afad_2023Q1_raw.csv 2023Q1
prep data_raw/afad_2023Q2_raw.csv 2023Q2
prep data_raw/afad_2023Q3_raw.csv 2023Q3
prep data_raw/afad_2023Q4_raw.csv 2023Q4
prep data_raw/afad_2024_full_raw.csv full2024
prep data_raw/afad_2025_raw.csv 2025
python3 src/combine.py              # -> data_processed/afad_2012_2025_catalogue.csv
python3 src/stage4_full.py          # -> declustered catalogue, tables/stage4_windows_2015_2025.csv
python3 src/analysis_catalogue.py   # -> data_processed/analysis_points_M2.5.csv
python3 src/pazarcik_week_mc.py > /dev/null   # -> tables/pazarcik_week_mc.csv

# 2005-2013 (independent test of the pilot)
prep data_raw/afad_lead2002-2004_M4_raw.csv lead2002-2004
prep data_raw/afad_2005-2006_raw.csv 2005-2006
prep data_raw/afad_2007-2008_raw.csv 2007-2008
prep data_raw/afad_2009-2010_raw.csv 2009-2010
prep data_raw/afad_2011-2012_raw.csv 2011-2012
prep data_raw/afad_2013-2014_raw.csv 2013-2014
python3 src/magnitude_break.py > /dev/null     # -> tables/magnitude_break_2013.csv
python3 src/independent_catalogue.py   # -> data_processed/indep_points_M3.3.csv
# GEM fault comparison (needs data_external/gem_gaf, see README):  python3 src/gem_coverage.py
echo "done"
