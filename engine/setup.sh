#!/bin/bash

set -e

echo "🚀 Starting setup for OnePoseviaGen..."

PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
if [[ "$PYTHON_VERSION" != 3.11* ]]; then
    echo "⚠️  Warning: This project is tested with Python 3.11, but current version is $PYTHON_VERSION"
    read -p "Continue anyway? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "❌ Setup canceled."
        exit 1
    fi
fi

echo "📦 Installing PyTorch with CUDA support..."
python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121

echo "📦 Installing requirements from requirements.txt..."
pip install -r requirements.txt

echo "📦 Installing Boost and Eigen via Conda..."
conda install -c conda-forge eigen=3.4.0 -y

echo "📦 Cloning and installing external extensions..."
mkdir -p tmp/extensions

echo "🛠️ Installing diffoctreerast..."
git clone --recurse-submodules https://github.com/JeffreyXiang/diffoctreerast.git tmp/extensions/diffoctreerast
pip install tmp/extensions/diffoctreerast

echo "🛠️ Installing mip-splatting and diff-gaussian-rasterization..."
git clone https://github.com/autonomousvision/mip-splatting.git tmp/extensions/mip-splatting
pip install tmp/extensions/mip-splatting/submodules/diff-gaussian-rasterization/

echo "🛠️ Installing PyTorch3D..."
python -m pip install --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git


echo "🛠️ Building F-Pose..."
cd oneposeviagen/fpose/fpose
CMAKE_PREFIX_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/pybind11/share/cmake/pybind11 bash build_all_conda.sh
cd ../../..

echo "🛠️ Installing local packages in editable mode..."

cd oneposeviagen

echo "📦 Installing fpose..."
cd fpose
pip install -e .
cd ..

echo "📦 Installing SAM2-in-video..."
cd SAM2-in-video
pip install -e .
cd ..

echo "📦 Installing Trellis..."
cd trellis
pip install -e .
cd ..

echo "📦 Installing Trellis..."
cd Amodal3R
pip install -e .
cd ..

echo "📦 Installing SpaTrackerV2..."
cd SpaTrackerV2
pip install -e .
cd ..

echo "📦 Downloading pretrained weights..."
python oneposeviagen/scripts/download_weights.py

echo "🎉 Setup completed successfully!"