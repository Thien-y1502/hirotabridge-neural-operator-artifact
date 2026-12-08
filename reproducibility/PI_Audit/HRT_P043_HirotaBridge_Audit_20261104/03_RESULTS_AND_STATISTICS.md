# Kết quả được báo cáo và kiểm toán thống kê

## 1. Nguồn và trạng thái

Table 6 được chép từ trang in 17 của `HirotaBridge.pdf` và kiểm tra trực quan bằng render cục bộ. PDF tuyên bố mean endpoint relative complex-field (L_2) error tại (z=2), cùng CI hierarchical bootstrap 95%. Tất cả số dưới đây là **source-reported**. Không có prediction arrays, trajectories, seed-level metrics hoặc mã bootstrap để tự tái tạo chúng.

## 2. Table 6 (mean [95% CI])

| Phương pháp | ID | Family | Pulse | Equation | Defect | Compound |
|---|---:|---:|---:|---:|---:|---:|
| Centered sensitivity | .0158 [.0124,.0200] | .0491 [.0408,.0579] | .1677 [.1352,.2036] | .0208 [.0162,.0264] | .1082 [.0926,.1245] | .2056 [.1577,.2621] |
| Integrable anchor | .1042 [.0929,.1167] | .1350 [.1201,.1504] | .3287 [.2810,.3802] | .1148 [.1005,.1308] | .3156 [.2922,.3394] | .3431 [.2920,.3985] |
| Residual-FNO | .1254 [.1005,.1536] | .1657 [.1451,.1879] | .4078 [.3670,.4511] | .1432 [.1246,.1631] | .2673 [.2411,.2944] | .4096 [.3745,.4465] |
| HirotaBridge | .1073 [.0964,.1192] | .1350 [.1285,.1419] | .3286 [.3067,.3513] | .1148 [.1082,.1215] | .3198 [.2862,.3551] | .3431 [.3195,.3670] |
| FNO | .3677 [.3300,.4030] | .6428 [.6087,.6782] | 1.1771 [1.1152,1.2388] | .5307 [.4882,.5732] | .3555 [.3216,.3887] | 1.1478 [1.0906,1.2073] |
| Derivative-informed FNO | .3693 [.3231,.4284] | .6573 [.6018,.7247] | 1.2456 [1.1703,1.3226] | .5326 [.4707,.6093] | .3568 [.3142,.4070] | 1.2122 [1.1302,1.2956] |
| DeepONet | .5272 [.4923,.5632] | .8515 [.8177,.8868] | 1.8518 [1.7856,1.9177] | .7677 [.7160,.8202] | .5330 [.5019,.5642] | 1.8742 [1.8028,1.9449] |

## 3. Claim-level reading

- **Solver anchor vs full-map models:** reported margins are large in the long-horizon (z=2) setting. This supports a comparison for these tested models/protocol only; it does not establish a new correction method or dominance over all operators.
- **HirotaBridge vs anchor:** mean differences HB−anchor by regime are (+0.0031, 0, -0.0001, 0, +0.0042, 0) at printed precision. PDF paired intervals for ID and Defect include zero. No general gain over anchor is established.
- **HirotaBridge vs matched Residual-FNO:** PDF reports lower HB errors in Family, Pulse, Equation, Compound; ID interval ([-0.0456,0.0064]) includes zero; Defect favors Residual-FNO with HB−Residual (+0.0523[0.0108,0.0928]). This adverse result is central to the paper, not an appendix caveat.
- **Support gate:** Compound no-gate comparison is HB (0.3431) vs NoGate (0.5036), paired HB−NoGate (-0.1607[-0.1966,-0.1332]). Gate effects in ID and Defect are unresolved. This is a shift-specific reversion result.
- **Source jet/tau/tangent:** source-jet removal worsens ID by a reported paired (-0.0296[-0.0359,-0.0232]); tau intervals do not resolve a consistent incremental benefit; no-tangent ID is slightly better (+0.0059[0.0003,0.0134]) under the stated sign convention. No endpoint accuracy claim for tangent supervision.
- **Centered sensitivity:** lowest printed mean in all six regimes. It is an intrusive, seven-solve implementation reference, not a matched-cost baseline.

## 4. Numerical audit executed here

`audit_table6.py` confirms: (a) 42/42 printed means fall inside their printed marginal intervals, (b) the CI width ratios above, and (c) timing arithmetic. Recomputed values:

- HB batch-1 overhead over anchor: $(544.87/477.55-1)\times100=14.09695\%$, reported as 14.10%.
- Centered-sensitivity/HB batch-1 latency: $6042.78/544.87=11.0903\times$.
- Anchor/HB marginal CI width ratios: Family 2.2612; Pulse 2.2242; Equation 2.2782; Compound 2.2421.

These checks use rounded values transcribed from one PDF. They do not reconstruct paired contrasts, the bootstrap, numerical solver error, latency logs or training results.

## 5. Bootstrap gate: unresolved, not a verdict of error

The manuscript says there are five independent training seeds, 200 independent initial-value trajectories per confirmation regime, 10,000 hierarchical draws, seed resampled first and trajectory second, with paired comparisons where same IDs exist. The v1.1 overlay correctly flags the uncertainty target: the trajectory set is shared across five seed fits, so trajectory variation must not be multiplied by treating repeated seed–trajectory cells as independent trajectory samples. A valid reanalysis needs the seed × trajectory × method error array and the exact resampling code/estimand.

The marginal interval widths for anchor vs HirotaBridge have ratios near (\sqrt{5}\) in four regimes (2.22–2.28). That is an **audit signal**, not proof of a bootstrap bug: differences in method/seed variability and interval construction can alter widths. No correction can be inferred from printed intervals alone. The 10/26 overlay records that a synthetic bootstrap fixture was checked by `audit_checks.py`; the referenced file and execution log are absent. The 10/31 handoff states that no bootstrap was run as part of that handoff; this does not establish whether an earlier fixture run happened, and neither record validates the Table 6 CIs.

## 6. Cost boundary

PDF batch-1 times over 11 saved distances: anchor 477.55 ms; Residual-FNO 492.27 ms; HirotaBridge 544.87 ms; centered sensitivity 6042.78 ms. HB is slower than anchor in this measurement and has near-anchor mean error in several regimes. The (11.09\times) centered/HB timing ratio is not an accuracy-matched speedup because centered sensitivity is more accurate across every regime. Batched HB timing is reported at 32.67 ms/query (batch 16) and 8.37 ms/query (batch 64); no raw logs/full amortized system cost are present.

