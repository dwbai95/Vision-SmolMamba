# Selective scan

The CUDA extension implements the forward and backward scans used by Vision-SmolMamba.
The default build selects the core backend. Build it in an environment with PyTorch,
the matching CUDA toolkit and a compatible C++ compiler.

    python -m pip install --no-build-isolation .

Run the build from this directory. The CPU evaluation path uses the PyTorch
implementation in the models package and does not require this build. The C++ and
CUDA sources retain their upstream copyright notices. This directory derives from
[VMamba](https://github.com/MzeroMiko/VMamba) and
[Mamba](https://github.com/state-spaces/mamba).
