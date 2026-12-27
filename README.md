# jetson-pytorch

PyTorch wheel + image for NVIDIA Jetson Orin (linux/arm64, sm_87),
built from source against the JetPack 7.2 CUDA toolkit.

## Image

`anarkiwi/jetson-pytorch:${PYTORCH_VERSION}` -- e.g.
`anarkiwi/jetson-pytorch:v2.16.0`. Tag `latest` tracks `main`.

| | |
|---|---|
| Base | `nvcr.io/nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04` |
| Host | JetPack 7.2 (Jetson Linux r39.2), Orin family |
| CUDA | 13.2.1 (Arm SBSA) |
| Arch | `TORCH_CUDA_ARCH_LIST=8.7` |

JetPack 7.2 is the first 7.x release covering AGX Orin / Orin NX /
Orin Nano, and CUDA 13.2 is the first toolkit to package Orin as
standard Arm SBSA, so the stock `nvidia/cuda` arm64 image replaces
`l4t-jetpack` (frozen at JetPack 6, `r36.4.0`). The release stage
keeps the `devel` base because `anarkiwi/jetson-triton` compiles
against it.

Triton is not included; see
[anarkiwi/jetson-triton](https://github.com/anarkiwi/jetson-triton).

## Build

```bash
docker buildx build --platform linux/arm64 \
    --build-arg PYTORCH_VERSION=v2.16.0 \
    -f Dockerfile.pytorch -t anarkiwi/jetson-pytorch:v2.16.0 .
```

Build args: `PYTORCH_VERSION` (pytorch git tag), `CUDA_BASE` (CUDA
base image tag), `PIP_OPTS` (extra pip flags, e.g. a local mirror).
An unpacked pytorch source tree at `./pytorch` is used if present,
otherwise the tag is cloned.

## Release

`upstream-bump` checks daily for a new pytorch release, builds and smoke
tests it, and opens a pull request. Merging it makes `docker-release`
publish `:vX.Y.Z` and `:latest` to Docker Hub and create the `vX.Y.Z`
GitHub release. `anarkiwi/jetson-triton` then picks that release up the
same way.

A failed bump is retried the next day. Once its pull request is open the
bump is skipped until the branch `upstream-vX.Y.Z` is deleted. It needs
"Allow GitHub Actions to create and approve pull requests" enabled in the
repository's Actions settings.

Pushing a `vX.Y.Z` tag matching the pytorch release still publishes that
version by hand. Requires `DOCKER_USERNAME` / `DOCKER_TOKEN` in the
`release` environment.

## Sanity check

`smoke_test.py` runs without a driver and gates CI on packaging;
`gpu_test.py` needs a real Orin and checks CUDA against CPU
references. Both ship in the image.

```bash
docker run --rm anarkiwi/jetson-pytorch:v2.16.0 python3 /smoke_test.py
docker run --rm --runtime nvidia anarkiwi/jetson-pytorch:v2.16.0 python3 /gpu_test.py
```

The release stage deletes `/usr/local/cuda/compat_orin`, the Orin
forward-compat driver the CUDA base ships.
nvidia-container-toolkit 1.19.1 panics parsing it, which stops any
container using the nvidia runtime from starting -- stock
`nvcr.io/nvidia/cuda` included. It is redundant here anyway: JetPack
7.2's driver is newer than the compat libraries. The cost is that
this image needs a JetPack 7.2-class driver (R595+) rather than
carrying its own fallback.
