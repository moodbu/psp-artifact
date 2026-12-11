# Depositing the artifact for double-blind review (AsiaCCS 2027)

The paper's Open Science appendix (Appendix A) has two placeholders:
`[anonymous code link]` and `[anonymous data link]`. A missing or unreachable link is a
desk-reject ground, and the links must stay reachable for the whole review.

## Files

- `psp_artifact_code.zip` (about 60 MB): everything in this folder except `data/`:
  the PX4 patches, the flight runner, `meta/` for all 1709 flights, the analysis code,
  the trained models, `results/` and `paper_source/`.
- `psp_flights_processed_part1.zip`, `_part2.zip`, `_part3.zip` (about 320 MB each,
  1 GB in all): `data/`, one `.npz` per flight for the same 1709 flights, split into three
  self-contained archives. Unzip all three next to `meta/`; they fill the same `data/`
  folder, and the scripts then need no configuration.

The raw PX4 ULog files (about 4 GB) are not part of the review deposit. The paper says they
will be released with the final artifact. Only `analysis/px4_window.py` needs them.

## 1. Code link (anonymous.4open.science)

1. Create a new GitHub repository whose name and description say nothing about you.
   Unzip `psp_artifact_code.zip` into it and push. No file is over GitHub's 100 MB limit
   (the largest is `results/genmodels.pkl`, 33 MB).
2. At https://anonymous.4open.science, create an anonymised copy of that repository.
   Open the anonymised copy and check that no name, institution, e-mail or user path shows
   in any file or commit message.
3. Paste its URL over `[anonymous code link]` in `paper_source/main.tex` (Appendix A).

## 2. Data link (OSF view-only, anonymised)

1. Create a private OSF project and upload the three `psp_flights_processed_part*.zip` files.
   About 1 GB fits within OSF's storage cap for private projects.
2. Settings -> View-only Links -> create a link with "Anonymize" checked.
3. Paste that link over `[anonymous data link]` in Appendix A.

Do not use a personal GitHub page, a university drive or a Google Drive link: their URL or
owner page identifies you.

## 3. Before you submit

- Rebuild the PDF and confirm both links in Appendix A open in a private browser window.
- The two links are in Appendix A, after the references, so they do not change the
  12-page body count.
- Every author needs an ORCID in their HotCRP profile by the deadline.

## Camera-ready

For the final version, deposit the same files and the raw ULogs on Zenodo for a DOI,
replace the anonymous links, and add the author names.
