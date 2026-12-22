# Privacy and responsible release

Only generated geometric phantoms are distributed. No real participant data, hospital metadata, clinical metrics or patient-derived images are included.

- Keep all clinical inputs, participant manifests, weights and outputs in secure authorized storage, outside this project where possible.
- De-identification alone does not imply authorization to share images. Neuroimaging can retain facial anatomy; metadata, headers and filenames can reveal sensitive details.
- Model weights, logs, masks and saliency maps derived from patients may also reveal information. Do not publish without review.
- Before a public release, review all staged files with git status and git diff --cached --stat. Inspect staged contents including notebooks, hidden files and figures. Do not force-add ignored files.
- Avoid participant IDs, institutional secrets, credentials or private absolute paths in documentation, issues and commit history. Deleting committed data later does not remove earlier history.
- For public data from services such as OpenNeuro, check the specific dataset license, consent, usage conditions, version, labels and compatibility with the research question.

For research and software demonstration only. No diagnosis, prognosis, mental-health screening or treatment decisions. The synthetic classes are not disease categories.
