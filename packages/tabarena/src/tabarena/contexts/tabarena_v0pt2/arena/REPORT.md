# What to know before you quote a result of TabArena-v0.2

Written by `python -P -m tabarena.contexts.tabarena_v0pt2.ledger report --store <bucket folder>` from the
ledger and a result store, on 2026-12-23. Do not edit it by hand.

It covers the entrants of the leaderboard on the `core` splits of `TabArena-v0.2-dev-hub@2026.12.0-rc8`. A
finding on this page removes no method: a maintainer decides what follows from it.

## Was it trained on real data?

A model or an encoder that was trained on real data may have seen a dataset of the benchmark. The answers
are the authors' statements and were not tested here. Weights without a source count as yes.

| Pretrained part | First used by | Trained on real data | Source | Note |
|---|---|---|---|---|
| Causilo-1.5 | Causilo-1.5@2026-12-21b | no | https://arxiv.org/abs/2612.08668, abstract and Sec. 2: synthetic tables alone |  |
| text step (TileText) | Causilo-1.5@2026-12-21b | yes | https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md, 'Training Data' |  |
| Kumo-Tabular | Kumo-Tabular@2026-12-23 | no | https://docs.api.nvidia.com/nim/reference/nvidia-kumo-tabular, 'Training Dataset', and https://arxiv.org/abs/2611.23001, p. 16: synthetic tables alone | Developed with subsets of TabArena, BeyondArena and TALENT as validation data (paper, p. 15). |
| Kumo-Tabular-Medium | Kumo-Tabular-Medium@2026-12-23 | no | https://docs.api.nvidia.com/nim/reference/nvidia-kumo-tabular, 'Training Dataset', and https://arxiv.org/abs/2611.23001, p. 16: synthetic tables alone | Developed with subsets of TabArena, BeyondArena and TALENT as validation data (paper, p. 15). |
| TabPFN-3.5 | TabPFN-3.5@2026-12-17 | no | https://huggingface.co/Prior-Labs/tabpfn_3_5, 'Training Data and Priors': synthetic tables alone |  |
| Seldon | Seldon@2026-12-17 | no | https://huggingface.co/Neuralk-AI/seldon and https://huggingface.co/Neuralk-AI/seldon-mini, 'Pretraining', and https://arxiv.org/abs/2611.32257, Sec. 3.2: synthetic tables alone |  |
| LimiX-2-1016 | LimiX-2-1016@2026-12-18 | no | https://github.com/autogluon/tabarena/issues/648#issuecomment-6793554305 and https://arxiv.org/abs/2609.17488v2, p. 3 and p. 24 | The first checkpoint of the model was trained on real tables through two bugs, which its authors say are fixed in this one. |
| Causilo | Causilo@2026-12-19 | no | https://arxiv.org/abs/2609.22866, abstract and p. 3: synthetic tables alone |  |
| Kumo-Tabular-Small | Kumo-Tabular-Small@2026-12-23 | no | https://docs.api.nvidia.com/nim/reference/nvidia-kumo-tabular, 'Training Dataset', and https://arxiv.org/abs/2611.23001, p. 16: synthetic tables alone | Developed with subsets of TabArena, BeyondArena and TALENT as validation data (paper, p. 15). |
| TabPFN-3.5-Fast | TabPFN-3.5-Fast@2026-12-17 | no | https://huggingface.co/Prior-Labs/tabpfn_3_5, 'Training Data and Priors': synthetic tables alone |  |
| Seldon-Mini | Seldon-Mini@2026-12-23 | no | https://huggingface.co/Neuralk-AI/seldon and https://huggingface.co/Neuralk-AI/seldon-mini, 'Pretraining', and https://arxiv.org/abs/2611.32257, Sec. 3.2: synthetic tables alone |  |
| LightPFN-2 | LightPFN-2@2026-12-23 | no | https://huggingface.co/ueuegio/LightPFN, 'Models': synthetic tables alone | Checkpoints were chosen on real data without TabArena, and the ensemble on TabArena-Lite. |

No pretrained weights: KNN, XGBoost, Linear, RandomForest, ExtraTrees, RealMLP, LightGBM, CatBoost, TabM, TabPack, EBM.

## Leak checks

The check for a pretrained model asks whether it predicts the test rows better when the columns are in the
order they were published in, which is a sign that it has seen the table. A pass does not prove that it has
not. `python -P -m tabarena.certify <method> --tier contamination --release <name@version>` runs it. A text
encoder gets a memory test in its place (`python -P -m tabarena.tools.audit_encoder_memory`).

| Model | Finding |
|---|---|
| Causilo-1.5 | Causilo-1.5 is pretrained and has no certificate of the contamination tier |
| Kumo-Tabular | Kumo-Tabular is pretrained and has no certificate of the contamination tier |
| Kumo-Tabular-Medium | Kumo-Tabular-Medium is pretrained and has no certificate of the contamination tier |
| TabPFN-3.5 | TabPFN-3.5 is pretrained and has no certificate of the contamination tier |
| Seldon | Seldon is pretrained and has no certificate of the contamination tier |
| LimiX-2-1016 | LimiX-2-1016 is pretrained and has no certificate of the contamination tier |
| Causilo | Causilo is pretrained and has no certificate of the contamination tier |
| Kumo-Tabular-Small | Kumo-Tabular-Small is pretrained and has no certificate of the contamination tier |
| TabPFN-3.5-Fast | TabPFN-3.5-Fast is pretrained and has no certificate of the contamination tier |
| Seldon-Mini | Seldon-Mini is pretrained and has no certificate of the contamination tier |
| LightPFN-2 | LightPFN-2 is pretrained and has no certificate of the contamination tier |

## Fallback steps used

A model that runs out of memory or time on a dataset runs again at its next declared fallback step, such as
fewer rows or columns. Its result there is of that smaller setting and not of its default one. `ROSTER.md`
has the number of steps of each entrant.

| Entrant | Splits at a fallback step | Datasets | Which |
|---|---|---|---|
| Causilo-1.5@2026-12-21b | 3 of 2,105 | 1 | step 1: gse40279_methylation_age |
| Causilo-1.5@2026-12-17 | 3 of 2,105 | 1 | step 1: gse40279_methylation_age |
| Kumo-Tabular@2026-12-23 | 12 of 2,105 | 4 | step 1: kdd_cup_09_appetency, numerai_v5_2_1m, papyrus_bioactivity; step 4: force_2020_well_well_log_and_lithofacies_dataset_for_machine_learning_competition |
| Kumo-Tabular@2026-12-18 | 12 of 2,105 | 4 | step 1: kdd_cup_09_appetency, numerai_v5_2_1m, papyrus_bioactivity; step 4: force_2020_well_well_log_and_lithofacies_dataset_for_machine_learning_competition |
| Kumo-Tabular-Medium@2026-12-23 | 3 of 2,105 | 1 | step 1: force_2020_well_well_log_and_lithofacies_dataset_for_machine_learning_competition |
| Kumo-Tabular-Medium@2026-12-18 | 3 of 2,105 | 1 | step 1: force_2020_well_well_log_and_lithofacies_dataset_for_machine_learning_competition |
| LimiX-2-1016@2026-12-18 | 91 of 2,105 | 30 | step 1: alfa_battle_2_0_task_2, allstate_claim_prediction_challenge_1m, amex_non_iid_1m, ashrae_great_energy_predictor_iii_1m, bcsc_risk_estimation, climate_model_weather_forecasting_1m, consumer_complaints_1m, cooking_time_1m, delivery_eta_1m, electric_motor_temperature_prediction, force_2020_well_well_log_and_lithofacies_dataset_for_machine_learning_competition, fraud_detection_in_electricity_and_gas_consumption_1m, fremtpl2, fugaku_hpc_job_failure_1m, g_research_crypto_forecasting_1m, home_credit_default_risk, home_credit_default_stability_1m, huntprohibited_1m, liberty_mutual_fire_peril_loss_cost, maps_router_eta_1m, meituan_food_delivery_time, mercari_price_suggestion, noaa_afsc_bottom_trawl_survey_cpue, noaa_storm_events_damage, numerai_v5_2_1m, nyc_taxi_trip_duration_1m, open_soil_spectral_library, pkdd_15_taxi_trip_time_prediction_ii_1m, sepsis_prediction_1m, spanish_motor_insurance_coverage_level_2022_2024 |
| Causilo@2026-12-19 | 6 of 2,105 | 2 | step 1: gse40279_methylation_age, numerai_v5_2_1m |
| Kumo-Tabular-Small@2026-12-23 | 3 of 2,105 | 1 | step 1: force_2020_well_well_log_and_lithofacies_dataset_for_machine_learning_competition |
| Kumo-Tabular-Small@2026-12-18 | 3 of 2,105 | 1 | step 1: force_2020_well_well_log_and_lithofacies_dataset_for_machine_learning_competition |
| LightPFN-2@2026-12-23 | 1 of 2,105 | 1 | step 1: force_2020_well_well_log_and_lithofacies_dataset_for_machine_learning_competition |
| LightPFN-2@2026-12-17 | 1 of 2,105 | 1 | step 1: force_2020_well_well_log_and_lithofacies_dataset_for_machine_learning_competition |
| XGBoost@2026-12-18 | 3 of 2,105 | 1 | step 1: gse40279_methylation_age |
| Linear@2026-12-18 | 4 of 2,105 | 2 | step 1: alfa_battle_2_0_task_2, numerai_v5_2_1m |
| RealMLP@2026-12-18 | 6 of 2,105 | 2 | step 1: gse40279_methylation_age, numerai_v5_2_1m |
| CatBoost@2026-12-18 | 3 of 2,105 | 1 | step 1: gse40279_methylation_age |
| TabM@2026-12-18 | 10 of 2,105 | 6 | step 1: cooking_time_1m, maps_router_eta_1m, numerai_v5_2_1m, papyrus_bioactivity; step 2: gse40279_methylation_age, ieee_fraud_detection |
| TabPack@2026-12-18 | 11 of 2,105 | 4 | step 1: gse40279_methylation_age, kdd_cup_09_appetency, sarcoma; step 2: kdd_cup_09_appetency, numerai_v5_2_1m |
| EBM@2026-12-18 | 47 of 2,105 | 10 | step 1: gse40279_methylation_age, kdd_cup_09_appetency, lung_adenocarcinoma_metastasis, lung_cancer_epithelial_genexp, micro_mass, pancreatic_cancer_mouse_detection, papyrus_bioactivity; step 2: maps_router_eta_1m, numerai_v5_2_1m, pancreatic_cancer_mouse_detection, sarcoma |

Entrants that needed none: TabPFN-3.5@2026-12-17, Seldon@2026-12-17, TabPFN-3.5-Fast@2026-12-17, Seldon-Mini@2026-12-23, Seldon-Mini@2026-12-17, KNN@2026-12-23, KNN@2026-12-17, RandomForest@2026-12-18, ExtraTrees@2026-12-18, LightGBM@2026-12-20.

## Results of an earlier version

A new version of a model that changes only some items runs those alone, and its other results stay valid.
The note of the entrant in `ROSTER.md` says what changed.

- Kumo-Tabular@2026-12-18 runs version 2; of its 2,105 records, 188 state version 1.
- Kumo-Tabular-Medium@2026-12-18 runs version 2; of its 2,105 records, 192 state version 1.
- LimiX-2-1016@2026-12-18 runs version 2; of its 2,105 records, 166 state version 1.
- Causilo@2026-12-19 runs version 2; of its 2,105 records, 191 state version 1.
- Kumo-Tabular-Small@2026-12-18 runs version 2; of its 2,105 records, 192 state version 1.
- KNN@2026-12-17 runs version 2; of its 2,105 records, 2,105 state version 1.
- XGBoost@2026-12-18 runs version 3; of its 2,105 records, 193 state version 1.
- Linear@2026-12-18 runs version 3; of its 2,105 records, 192 state version 1, 1 state version 2.
- RandomForest@2026-12-18 runs version 3; of its 2,105 records, 193 state version 1.
- ExtraTrees@2026-12-18 runs version 3; of its 2,105 records, 193 state version 1.
- RealMLP@2026-12-18 runs version 3; of its 2,105 records, 192 state version 1, 1 state version 2.
- LightGBM@2026-12-20 runs version 2; of its 2,105 records, 2,105 state version 1.
- CatBoost@2026-12-18 runs version 3; of its 2,105 records, 192 state version 1, 1 state version 2.
- TabM@2026-12-18 runs version 3; of its 2,105 records, 187 state version 1, 4 state version 2.
- TabPack@2026-12-18 runs version 3; of its 2,105 records, 189 state version 1.
- EBM@2026-12-18 runs version 3; of its 2,105 records, 184 state version 1, 6 state version 2.

## Decision threshold

A threshold can change the error on 1 of the 193 datasets:
sepsis_prediction_1m. A model without an inner validation holds out a fifth of its rows there,
fits the threshold on them and is then fitted again on all rows. Its times on these datasets include both fits.

## Time and cost

The time to deploy includes the feature steps, every fit, choosing the ensemble, and fitting the threshold
and the temperature. It does not include attempts that failed before a fallback step. The seconds of a cached
feature step are those of computing it once. The shares below are of the default entry, summed over the splits.

| Entrant | Hours to deploy | Features | Model fits | Threshold and temperature |
|---|---|---|---|---|
| Causilo-1.5@2026-12-21b | 70.1 | 97.4% | 2.6% | 0.0% |
| Causilo-1.5@2026-12-17 | 17.7 | 89.6% | 10.3% | 0.0% |
| Kumo-Tabular@2026-12-23 | 104.5 | 65.3% | 34.6% | 0.0% |
| Kumo-Tabular@2026-12-18 | 52.7 | 30.1% | 69.8% | 0.0% |
| Kumo-Tabular-Medium@2026-12-23 | 82.1 | 83.2% | 16.8% | 0.0% |
| Kumo-Tabular-Medium@2026-12-18 | 29.9 | 53.1% | 46.9% | 0.0% |
| TabPFN-3.5@2026-12-17 | 20.2 | 78.4% | 21.5% | 0.0% |
| Seldon@2026-12-17 | 21.8 | 72.9% | 27.0% | 0.0% |
| LimiX-2-1016@2026-12-18 | 17.0 | 93.6% | 6.1% | 0.0% |
| Causilo@2026-12-19 | 35.8 | 44.3% | 55.7% | 0.0% |
| Kumo-Tabular-Small@2026-12-23 | 77.6 | 88.0% | 12.0% | 0.0% |
| Kumo-Tabular-Small@2026-12-18 | 25.4 | 62.7% | 37.2% | 0.0% |
| TabPFN-3.5-Fast@2026-12-17 | 17.6 | 90.4% | 9.5% | 0.0% |
| Seldon-Mini@2026-12-23 | 72.2 | 94.6% | 5.4% | 0.0% |
| Seldon-Mini@2026-12-17 | 19.9 | 79.9% | 20.0% | 0.0% |
| LightPFN-2@2026-12-23 | 71.1 | 96.0% | 4.0% | 0.0% |
| LightPFN-2@2026-12-17 | 18.8 | 84.5% | 15.4% | 0.0% |
| KNN@2026-12-23 | 70.0 | 98.2% | 1.8% | 0.0% |
| KNN@2026-12-17 | 17.6 | 92.7% | 7.1% | 0.0% |
| XGBoost@2026-12-18 | 247.6 | 6.6% | 93.4% | 0.0% |
| Linear@2026-12-18 | 227.7 | 7.2% | 92.8% | 0.0% |
| RandomForest@2026-12-18 | 327.8 | 5.0% | 95.0% | 0.0% |
| ExtraTrees@2026-12-18 | 183.6 | 8.9% | 91.1% | 0.0% |
| RealMLP@2026-12-18 | 336.6 | 4.7% | 95.3% | 0.0% |
| LightGBM@2026-12-20 | 264.7 | 6.2% | 93.8% | 0.0% |
| CatBoost@2026-12-18 | 921.7 | 1.8% | 98.2% | 0.0% |
| TabM@2026-12-18 | 248.2 | 6.4% | 93.6% | 0.0% |
| TabPack@2026-12-18 | 924.0 | 1.7% | 98.3% | 0.0% |
| EBM@2026-12-18 | 1,694.4 | 1.0% | 99.0% | 0.0% |

The results of Causilo-1.5@2026-12-17, Kumo-Tabular@2026-12-18, Kumo-Tabular-Medium@2026-12-18, TabPFN-3.5@2026-12-17, Seldon@2026-12-17, LimiX-2-1016@2026-12-18, Causilo@2026-12-19, Kumo-Tabular-Small@2026-12-18, TabPFN-3.5-Fast@2026-12-17, Seldon-Mini@2026-12-17, LightPFN-2@2026-12-17, KNN@2026-12-17, XGBoost@2026-12-18, Linear@2026-12-18, RandomForest@2026-12-18, ExtraTrees@2026-12-18, RealMLP@2026-12-18, LightGBM@2026-12-20, CatBoost@2026-12-18, TabM@2026-12-18, TabPack@2026-12-18, EBM@2026-12-18 were packed before the seconds of fitting the threshold and the temperature were
kept, so these fits count as 0 seconds above until the results are packed again.

Costs use one fixed spot price per machine type, computed on 2026-12-21 as the mean of
2026-12-07 to 2026-12-20: t2d-standard-16 at 0.363 USD per hour, t2d-standard-32 at 0.725 USD per hour, g4-standard-48 at 2.166 USD per hour.
They compare methods roughly and are not what a run was billed.

## What "data checked" means

A result store marks an upload as data checked when every stored prediction was read back and its scores were
computed again from it on the benchmark's own labels. It says that files and scores agree. It says nothing
about how the model was trained or whether its authors agree with the settings.
