# Income and district gaps in the use of a municipal digital local currency, Incheon, 2021-2025

Analysis code for a repeated cross-sectional study of the Incheon Social Survey (2019, 2021, 2023, 2025).

## Data
The microdata are not included. They can be requested from the Statistics Korea Microdata Integrated Service
(https://mdis.mods.go.kr) under its terms of use. The scripts read one parquet file that stacks the four waves,
keeping the released Korean variable names and adding a survey-year column (`연도`).

## Run
    pip install -r requirements.txt
    export INCHEON_SURVEY=/path/to/merged.parquet
    OUTDIR=results python code/analysis.py
    OUTDIR=results python code/gaps.py
    OUTDIR=results python code/gap_contrasts.py code/gaps.py results
    OUTDIR=results FIGDIR=figures python code/figures.py

Random seeds are fixed in the code.
