"""The recipe catalog: an index of public notebooks and training scripts (links and metadata only).

    index.py     open catalog.sqlite, search it, get one entry
    api.py       fetch an entry's file from its upstream URL
    commands.py  `gpu-rich search | show | fetch | report | catalog ...`
    report.py    the small test report of a run whose target was a catalog id

The catalog file is built offline by catalog-build/ (see .github/workflows/catalog.yml).
"""
