# TensorFlow reimplementation of the Conditional Random Field (CRF) loss used in Oxford Nanopore Technologies' (ONT) Bonito basecaller.

This repository provides:
- A faithful TensorFlow implementation of Bonito's CRF loss
- A clear, readable reference for the forward/backward (log-space) dynamic programming algorithm
- An example of a custom CUDA kernel integrated into TensorFlow for a performance-critical function

This repository is intended for researchers studying basecalling models who work primarily in TensorFlow and want a clear reference implementation of Bonito’s CRF loss.

**Acknowledgement**:  
This work is inspired by and based on the ideas and formulations used in ONT’s Bonito basecaller.

**Disclaimer**:  
This project is not affiliated with, endorsed by, or maintained by Oxford Nanopore Technologies or the official Bonito repository.  
No guarantee is given that the implementation is fully correct or identical to Bonito’s internal training code.
