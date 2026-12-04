# SETI-RF study bundle, version 1.0.0

**Candidate retention in two-beam radio interference triage at the Allen Telescope Array**  
Paolo Oliveira and Vishal Gajjar, SETI Institute

This release contains the methods, derived measurements and software source for the paired-beam RFI triage study. Eight ATA cutouts were used across the exploratory, confirmation and fractional-drift experiments. The public data manifests identify each input by archive URL, sample boundaries and array checksums.

- Start with the [experimental report in Portuguese](RELATORIO.md) or the [reproduction instructions](validacao/README.md).
- The [fractional-drift scan summaries](resultados/fracionarias/summary.csv) and [review-budget tables](resultados/fracionarias/review_budgets.csv) support the comparison of 168 versus 79 protected injections recovered with full queues, and 82 versus 79 at 82 review slots.
- The [software](software/) is a source export of revision `58ce4646078047dbf5a952e23da682b0f106846e`. The cumulative patch reproduces its tree from the public base `cd566edb2a035cfc7f127d1d10a5691a389f77d8`. Existing software license and attribution files are included.
- The [figure scripts](paper/) rebuild the paper figures from these archived tables. Run `python paper/make_figure.py` and `python paper/make_budget_figure.py` with Matplotlib installed.
- The [review kit](revisao/avaliadores/) contains blank forms and blinded candidate panels. The study did not obtain independent field classifications.

## Inputs and verification

The two-beam follow-up downloads its own public ATA inputs and runs independently of the FRB cutout and legacy waveforms. The GPS data must be fetched from the cited Zenodo record. The FRB test also requires authorized access to the internal ATA cutout. Original capture bytes, legacy waveform fixtures and demo media are omitted from this distribution. The review key and journal manuscript are held separately. Machine-specific path prefixes in some logs and documentation have been shortened. The checksums in this release apply to the distributed files.

To verify all files after extracting the release, run `shasum -a 256 -c SHA256SUMS` from this directory (or `sha256sum -c SHA256SUMS` on Linux). For a checkout including the upstream fixtures and demos, run the following from the extracted root.

```sh
git clone https://github.com/paoloo/seti-rf.git complete-source
git -C complete-source checkout --detach cd566edb2a035cfc7f127d1d10a5691a389f77d8
git -C complete-source apply --index ../seti-rf-paper-series.patch
git -C complete-source write-tree
```

The expected source tree is `514a60d5f5aee107b87ec49663fbb19e50dcbf4b`. See `CITATION.cff` for the recommended citation for this study bundle.
