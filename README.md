# Wine quality prediction

Use Python 3.12. Put the competition files `train.csv`, `test.csv` and `sample_submission.csv` in `data/`.

```sh
python -m pip install -r requirements.txt
python main.py
```

The script prints development QWK for S2, H1 and H2 and writes all four submission files to `output/`. S2 uses the development rows. H1, H2 and H3 refit on all labeled rows.

Run `python main.py --nested` for validation only, including the slower nested evaluation of H3. The two modes reproduce the thread settings used for validation and final fitting.
