# Wine quality prediction

Use Python 3.12. Put the competition files `train.csv`, `test.csv` and `sample_submission.csv` in `data/`.

```sh
python -m pip install -r requirements.txt
python main.py
```

The script prints mean quadratic weighted kappa across repeated development folds and writes submission files to `output/`. S2 uses the development rows. H1 and H2 refit on all labeled rows.
