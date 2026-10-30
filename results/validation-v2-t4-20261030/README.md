# V2 Tesla T4 validation evidence — 2026-10-30

Original user-supplied `radar-stream-validation-v2-evidence.zip`, preserved byte
for byte from the Downloads folder. Run timestamp: 2026-10-30 12:39 UTC.

- [Original evidence ZIP](radar-stream-validation-v2-evidence.zip)
- [ZIP SHA-256](radar-stream-validation-v2-evidence.zip.sha256)
- [Validity check record](validation.json)
- [Reproducible validity checker](verify.py)

Validity checks passed: ZIP CRC and all 11 payload checksums, all 61 archived
source hashes, source-tree identity, all 28 overlay files against the importing
checkout, manifest cross-references, and independent recomputation of all 6,305
saved scene cells and the ordered candidate list. Supplied CTest logs record
8/8 passing tests, including `cuda_direct` and `cuda_pipeline`, on Tesla T4.
GPU tests were not rerun locally; executable hashes are recorded in the ZIP but
the executables themselves are not included.

This attachment contains correctness validation only (`performance_valid=false`).
Functional, pilot and confirmation experiment outputs are absent. No result
analysis, performance interpretation or new experiment was performed for import.
The ZIP's embedded sources retain the documentation as it existed during export.

From the repository root, repeat the validity checks with:

```bash
python3 results/validation-v2-t4-20261030/verify.py
cd results/validation-v2-t4-20261030
sha256sum -c radar-stream-validation-v2-evidence.zip.sha256
```
