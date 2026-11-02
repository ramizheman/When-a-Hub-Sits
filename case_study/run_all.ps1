# Reproduces the pre-absence case study end to end.
# Stage 1 fixes the eligible pool and the case selection without computing any outcome.
# Stage 2 reveals the absence periods and writes pool_outcomes.csv, case_results.json, cells_*.csv.
$py = "$env:TEMP\supp_audit_venv\Scripts\python.exe"
Set-Location $PSScriptRoot
& $py -u stage1_select.py *> "$env:TEMP\stage1_select.log"
& $py -c "import pandas as pd; p=pd.read_csv('eligible_pool_pre_absence.csv'); s=pd.read_csv('selected_cases.csv'); sup=p[(~p.in_july_core)&(~p.player_id.astype(str).isin(s.player_id.astype(str)))].head(3).copy(); sup['selection_reason']='supplement: top-3 L_pred outside July core'; sup.to_csv('supplementary_cases.csv', index=False)"
$env:PYTHONIOENCODING = "utf-8"
& $py -u stage2_outcomes.py *> "$env:TEMP\stage2_outcomes.log"
& $py -u stage3_confounds.py *> "$env:TEMP\stage3_confounds.log"
