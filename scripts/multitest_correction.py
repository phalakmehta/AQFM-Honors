import glob
import json
import os

pollutants = ['PM2.5', 'PM10', 'Ozone', 'NOx', 'NO2']
weather_settings = ['with_weather', 'no_weather']
leads = ['1h', '6h', '24h', '72h']

records = []

for pol in pollutants:
    for ws in weather_settings:
        fn = f'results/paper/delhi_{pol}_{ws}_no2d_xgblast.json'
        with open(fn) as f:
            d = json.load(f)
        for lead in leads:
            lead_data = d['leads'][lead]
            vs = lead_data['vs_first']
            xgb_key = [k for k in vs.keys() if 'last reading' in k][0]
            entry = vs[xgb_key]
            records.append({
                'pollutant': pol,
                'weather': ws,
                'lead': lead,
                'mae_diff': entry['MAE_diff'],
                'dm_z': entry['dm_z'],
                'dm_p': entry['dm_p'],
                'raw_sig_05': entry['dm_p'] < 0.05,
                'aqfm_better': entry['MAE_diff'] > 0 and entry['dm_p'] < 0.05,
                'xgb_better': entry['MAE_diff'] < 0 and entry['dm_p'] < 0.05
            })

print(f"Total records: {len(records)}")
raw_wins = [r for r in records if r['aqfm_better']]
raw_losses = [r for r in records if r['xgb_better']]
print(f"Raw significant wins (p < 0.05): {len(raw_wins)}")
print(f"Raw significant losses (p < 0.05): {len(raw_losses)}")

# Sort p-values in ascending order
sorted_records = sorted(records, key=lambda x: x['dm_p'])
m = len(sorted_records)
q_threshold = 0.05

for k, r in enumerate(sorted_records, 1):
    r['k'] = k
    r['bh_crit'] = (k / m) * q_threshold
    r['bh_sig_step'] = r['dm_p'] <= r['bh_crit']

max_k = max([r['k'] for r in sorted_records if r['bh_sig_step']] + [0])
for r in sorted_records:
    r['bh_sig'] = r['k'] <= max_k

# BH adjusted p-values: p_adj[i] = min_{j >= i} (p[j] * m / j)
p_adj = [0.0] * m
cum_min = 1.0
for i in range(m - 1, -1, -1):
    val = sorted_records[i]['dm_p'] * m / sorted_records[i]['k']
    cum_min = min(cum_min, val)
    sorted_records[i]['p_bh_adj'] = min(cum_min, 1.0)

# Holm-Bonferroni adjusted p-values: p_adj[i] = min_{j >= i} (p[j] * (m - j + 1))
cum_min_holm = 1.0
for i in range(m - 1, -1, -1):
    val = sorted_records[i]['dm_p'] * (m - sorted_records[i]['k'] + 1)
    cum_min_holm = min(cum_min_holm, val)
    sorted_records[i]['p_holm_adj'] = min(cum_min_holm, 1.0)

print("\n--- ALL 40 COMPARISONS SORTED BY P-VALUE ---")
print(f"{'Rank':4s} | {'Target':5s} | {'Weather':12s} | {'Lead':4s} | {'Diff':6s} | {'Raw p':8s} | {'BH adj p':9s} | {'Holm adj':9s} | {'BH Sig?':7s} | {'Holm Sig?':9s}")
for r in sorted_records:
    bh_s = "YES" if r['p_bh_adj'] < 0.05 else "no"
    holm_s = "YES" if r['p_holm_adj'] < 0.05 else "no"
    print(f"{r['k']:4d} | {r['pollutant']:5s} | {r['weather']:12s} | {r['lead']:4s} | {r['mae_diff']:+6.2f} | {r['dm_p']:.6f} | {r['p_bh_adj']:.6f} | {r['p_holm_adj']:.6f} | {bh_s:7s} | {holm_s:9s}")

bh_wins = [r for r in sorted_records if r['p_bh_adj'] < 0.05 and r['mae_diff'] > 0]
holm_wins = [r for r in sorted_records if r['p_holm_adj'] < 0.05 and r['mae_diff'] > 0]
print(f"\nSurviving wins under Benjamini-Hochberg (FDR q < 0.05): {len(bh_wins)} of 40")
print(f"Surviving wins under Holm-Bonferroni (FWER alpha < 0.05): {len(holm_wins)} of 40")

print("\nSurviving wins details under BH:")
for r in bh_wins:
    print(f"  - {r['pollutant']} ({r['weather']}, {r['lead']}): raw p = {r['dm_p']:.4f}, BH adj p = {r['p_bh_adj']:.4f}, MAE diff = {r['mae_diff']:+.2f}")
