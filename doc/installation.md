# Installation

## Requirements

- Linux (recommended); Windows 10 may require additional configuration ([known issue](https://github.com/cleardusk/3DDFA_V2/issues/12)).
- NVIDIA GPU with CUDA Toolkit 11.6 or later.
- Conda and Git.

## 1. Clone the Repository

```bash
git clone --recursive https://github.com/bnbucv/GDAvatar.git
cd GDAvatar
```

## 2. Create the Conda Environment

```bash
conda env create -f environment.yml
conda activate <environment-name>
```

Replace `<environment-name>` with the environment name specified in `environment.yml`.

## 3. Install 3D Gaussian Splatting Dependencies

Run the following commands from the repository root:

```bash
pip install ./submodules/diff-gaussian-rasterization
pip install ./submodules/simple-knn
```

## 4. Install PyTorch3D

```bash
git clone --branch v0.7.7 https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d
pip install .
cd ..
```

## 5. Install Additional Dependencies

**Mesh rendering**

```bash
pip install ./submodules/nvdiffrast
```

**Completion framework (if needed)**

```bash
pip install cmake dlib
cd submodules/3DDFA_V2
bash build.sh
cd ../..
```

On Windows, the 3DDFA_V2 build step may require manual installation.

## 6. Optional Dependencies for Baseline Methods

Install these dependencies only if running the corresponding baseline methods.

**MonoGaussianAvatar**

```bash
pip install functorch==0.2.0
```

**SplattingAvatar**

```bash
pip install libigl packaging pybind11
pip install ./submodules/simple_phongsurf
```

After installation, follow the [data preparation instructions](download.md).
