# Shift logs to reliability data (Deep Learning Indaba submission)

Pipeline (run from this folder):

Data repair, 15 Dec 2026: the first export lost the fault column of March 2025 (headed JOB ID in the plant's
sheets) and misread about 900 late-April 2025 rows pasted in a newer column order. `01_consolidate.py` now repairs
both; the old files are in `data/v1_backup/`. The 1,482-record labelled sample was drawn from the first export and
is kept as drawn (109 March 2025 records without their fault field); `labeling/label_items_PRIVATE.csv` row ids
now point into the repaired `events_clean.csv`. Do not rerun 03_label_sample.py: it would draw a different sample.

```
python pipeline/01_consolidate.py "2025-2026 LOSS TRESS REPORT.zip" data/events_consolidated.csv   # folder or zip
python pipeline/02_clean.py data/events_consolidated.csv data            # clean, anonymise, silver labels
python pipeline/03_label_sample.py data/events_clean.csv labeling         # annotation sample (drawn once; see note)
python pipeline/04_forecast.py data/events_clean.csv results [mode_col]   # RQ3 forecasting
python labeling/taxonomy_v1/relabel_v1.py                                 # taxonomy v1 labels (Dec 14)
python pipeline/05_benchmark.py --labels labeling/labels_claude_v1.csv     # CPU normalisation baselines
python pipeline/06_export_colab.py                                        # data/colab_bundle.csv for Colab
#   then run notebooks/finetune_colab.ipynb on a Colab T4 and put its CSVs in results/
python pipeline/07_compare.py                                             # fine-tuned vs baselines, bootstrap CIs
python pipeline/08_predict_modes.py                                       # label all events with TF-IDF
python pipeline/04_forecast.py data/events_pred.csv results pred_mode     # forecasting with model modes
#   humans label the test set in the app; the owner copies all labels to labeling/labels_human.csv
#   or offline: python labeling/offline/make_offline.py --done labeling/labels_human.csv --labeller <first annotator id>
#   then, per filled sheet: python labeling/offline/import_offline.py <sheet> --labeller <id> --append labeling/labels_human.csv
python pipeline/09_human_eval.py                                          # kappa, adjudication sheet, human test bundle
python pipeline/10_analysis.py                                            # drift, label budget, error slices
python paper/figures/make_figures.py                                      # paper figures (vector PDF)
python pipeline/07_compare.py --bundle data/colab_bundle_human.csv --out results/human   # scores on human labels
```

Paper draft: `paper/main.tex` + `paper/refs.bib` (IJCAI kit needed to compile; red `\pending{}` marks open numbers).
Abstract for the submission form: `paper/abstract.txt`.

| File | What it is | Share? |
| --- | --- | --- |
| data/events_consolidated.csv | all 17 workbooks merged, one source sheet per day | no (raw plant data) |
| data/events_clean.csv | cleaned events, technician codes, silver modes | no |
| data/technician_map_PRIVATE.csv | names to codes | never |
| data/taxonomy_v0.csv | keyword rules behind the silver labels | yes |
| labeling/label_items.json | anonymised records, first labelling app version (1,482) | team only |
| labeling/test_app/ | blind test-set app: 417 test records (near-repeats removed); first annotator labels all, second a random 150 | team only |
| labeling/offline/*.csv, *.xlsx | offline labelling sheets from the same queue (record text, empty label columns) | team only |
| labeling/labels_claude_v1.csv | LLM labels, taxonomy v1 (12 causes, 27 components); v0 in labels_claude.csv | no |
| labeling/taxonomy_v1/ | the v1 relabelling script and its component moves | yes |
| labeling/labels_human.csv, adjudicate.csv | human test labels, disputes to adjudicate | no |
| labeling/label_items_PRIVATE.csv | item to source rows + silver label, for evaluation | no |
| results/forecast_results_silver_mode.csv | preliminary forecasting scores | yes |

Labelling app (now the blind test set, 445 records): https://claude.ai/artifact/Ssjqff8Rw8GMTtmNqessQ4
Proposal: https://claude.ai/artifact/AfXkNYFj2xF3vp8uW5jzkD
