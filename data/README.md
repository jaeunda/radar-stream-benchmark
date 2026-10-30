# Input evidence

`tools/smoke.py` creates a small noise-only power map inside its result directory.
The file is little-endian row-major uint16; shape, quantization, coefficient, seed,
and clipping are recorded in adjacent configuration and manifest files. The input
hash identifies the actual bytes used by the reference check.

Future performance banks will include four isolated targets at quarter/three-quarter
coordinates with SNR 10, 15, 20, and 25 dB. Save exact coordinates after resizing.
Large banks remain local; retain reproducible generation settings and byte hashes.
