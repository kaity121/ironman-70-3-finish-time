"""Kiem tra cuoi: moi bang/hinh du kien da tao; mot so bat bien; ghi t27_run_manifest.csv (+ phien ban thu vien)."""
import os, sys, pandas as pd, numpy as np, platform, importlib.metadata as md, config as C
T=['t00_input_manifest','t00_sample_reconciliation','t00b_scope_numbers','t01_metric_recompute_vs_khue','t02_cbm_reproduction_check','t02b_baseline_rule_check','t03_mae_rmse_by_checkpoint','t04_checkpoint_transitions','t05_model_vs_B2_same_info','t06_algorithm_pairs_fixed_config',
   't07_by_year_gender_ageband','t08_mae_per_race','t09_checkpoint_reduction_by_group','t10_rq2_procedure_check','t11_rq2_location_value_by_tier','t11b_location_tier_counts','t12_interval_quality_test','t13_interval_calibration_params','t14_quantile_crossing',
   't15_interval_by_year_gender','t16_interval_ci_and_pairs','t17_old2_vs_new2_mae_rmse','t18_old2_vs_new2_paired_delta_mae','t19_sensitivity_drop_flagged_test_II','t19b_interval_sensitivity_drop144','t19c_transition_zero_by_source','t20_age70_kyII_models',
   't20b_age70_kyII_RF_per_race','t20d_RF_kyII_delta_C0C1_by_ageband','t20e_fit_test_size_by_ageband_I','t20e_fit_test_size_by_ageband_II','t21_model_audit','t21b_model_audit_checks','t22_interval_target_check','t23_interval_by_ageband','t24_interval_by_race','t24b_interval_by_race_summary','t25_flag_groups_113_vs_144',
   'location_map','location_pairs_to_verify','demo_cases_II','demo_cases_II_check','flagged_ids_test_II','ageband_label_map']
Fg=['fig1_mae_three_checkpoints','fig2_reduction_by_step','fig2b_model_vs_B2_same_checkpoint','fig3_interval_80_coverage_width','fig4_interval_90_coverage_width']
miss=[t+'.csv' for t in T if not os.path.exists(C.T+t+'.csv')]+[f+'.png' for f in Fg if not os.path.exists(C.F+f+'.png')]
if not os.path.exists(C.T+'rowlevel_predictions_and_intervals.parquet'): miss.append('rowlevel_predictions_and_intervals.parquet')
if miss: sys.exit('[s13] THIEU: '+', '.join(miss))
t01=pd.read_csv(C.T+'t01_metric_recompute_vs_khue.csv'); t05=pd.read_csv(C.T+'t05_model_vs_B2_same_info.csv'); t22=pd.read_csv(C.T+'t22_interval_target_check.csv'); t26=pd.read_csv(C.T+'t26_v1_input_check.csv') if os.path.exists(C.T+'t26_v1_input_check.csv') else None
inv={'t01: 32 to hop, lech MAE/RMSE < 1e-9':len(t01)==32 and t01.d_mae.abs().max()<1e-9 and t01.d_rmse.abs().max()<1e-9,'t05: 18/18 CI loai tru 0':int(t05.ci_excludes_0.sum())==18,
     't22: so o CI tren < muc tieu = (80%:I 5, II 9; 90%:I 5, II 8)':t22.set_index(['split','level']).ci_upper_below_target.to_dict()=={('I',80):5,('I',90):5,('II',80):9,('II',90):8},'t26: moi kiem tra V1 dat':bool(t26.ok.all()) if t26 is not None else None}
for k,v in inv.items(): print(('OK   ' if v else 'LECH ' if v is not None else 'BO QUA'),k)
rows=[dict(file=os.path.relpath(os.path.join(dp,f),C.OUT),bytes=os.path.getsize(os.path.join(dp,f))) for dp,_,fs in os.walk(C.OUT) for f in fs if 'work' not in dp.split(os.sep)]
M=pd.DataFrame(rows); M.to_csv(C.T+'t27_run_manifest.csv',index=False)
open(C.OUT+'versions_used.txt','w').write(f'python {platform.python_version()}\n'+'\n'.join(f'{k}=={md.version(k)}' for k in ['numpy','pandas','scikit-learn','catboost','pyarrow','matplotlib'])+'\n')
print('[s13] da tao',len(T),'bang,',len(Fg),'hinh +',1,'parquet; invariants:',all(v for v in inv.values() if v is not None))
sys.exit(0 if all(v for v in inv.values() if v is not None) else 3)
