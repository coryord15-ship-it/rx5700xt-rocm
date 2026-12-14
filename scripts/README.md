# Job scripts (evidence)

The 334 scripts in this folder are the snapshots that produced every
number in `../TEST-RECORD.md`. Each test entry in the record names its
script, its input files and sizes, its pass criteria, and its verdict.

These files are evidence: they are preserved exactly as run, including
absolute paths from the original machine (for example `/home/cory/...`)
in path settings and recorded output. The paths reflect the machine
that ran them; they were not rewritten, because a rewritten log is no
longer a record. To re-run a script on your own machine, adjust the
paths at its top to your layout — the scripts verify the device by name
and architecture before measuring.
