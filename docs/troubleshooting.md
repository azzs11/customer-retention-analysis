# Troubleshooting

## The download fails

`retention fetch` gets the file from the UCI repository. If the site is down or a proxy blocks it,
download `online+retail+ii.zip` in a browser from the
[dataset page](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and pass it in:

```bash
uv run retention fetch --from-file path/to/online+retail+ii.zip
```

The checksum is verified either way.

## Checksum mismatch

The file is not the one these results were computed from: usually an interrupted download, or an error
page saved as a zip. Delete it and fetch again. If a fresh download still differs, UCI has
changed the file, and the published numbers may not reproduce with it.

## A parquet file is not found

Each command needs the output of the one before it, and the error names the one to run. In order:
`fetch`, `clean`, then any of `audit`, `bench`, `segments` and `decide`.

## The audit stops the run

This is the tool working. The message names the check and the column. [Leakage
checks](method.md#leakage-checks) says what each one means. Fix the feature or the cutoff;
do not raise the threshold to get past it.

## A model is stopped for scoring too well

A ROC-AUC above 0.95 on this task almost always means that a feature knows the answer. Look first at
the newest feature, then at anything that did not come from `src/retention/features/sql/`.

## My numbers differ from the published ones

Compare the `provenance` block of your file in `results/` with the published one: data checksum,
seed, library versions and commit. Install with `uv sync --locked --all-groups` to get the same
versions. To see exactly what moved, copy the published `results/` somewhere first, rerun, then:

```bash
uv run retention compare path/to/published results
```

It ignores tiny differences, which are expected on another operating system or processor. Add
`--exact` to list those as well; reruns on one machine should show none.

## The type checker reports many unknown types

The dashboard's packages are not installed. Run `uv sync --all-groups`.

## The app says a results file is missing

The app only reads `results/` and never trains anything. Run the command it shows, or restore the
published files with `git checkout -- results`.

## LightGBM does not load on macOS

An error that mentions `libomp.dylib` means the OpenMP runtime is missing: `brew install libomp`.
