# ML Inference on Jetson Nano using cuDNN, cuBLAS, and ROS2

Face recognition CNN built from scratch using NVIDIA cuDNN and cuBLAS, deployed on a Jetson Nano. The model treats face recognition as a binary classification problem. A separate ROS2 component handles image transport between publisher and subscriber nodes.

Built for UCR EE/CS 217 — GPU Architecture and Parallel Programming (Fall 2023).

---

## Repository Structure

```
ml-inference-jetson-nano/
├── cnn_train_inference/
│   ├── src/
│   │   ├── blob.h          # Tensor/memory management (host ↔ device)
│   │   ├── face.cpp/h      # Dataset loader using OpenCV
│   │   ├── helper.h        # CUDA error checking macros
│   │   ├── layer.cu/h      # cuDNN layer implementations (Conv2D, Pooling, Dense, Activation, Softmax)
│   │   ├── loss.cu/h       # Cross-entropy loss in CUDA
│   │   └── network.cpp/h   # Model class — forward, backward, update
│   ├── inference.cpp       # Loads pretrained weights, runs forward pass
│   ├── train_single.cpp    # Full training loop, saves weights to .bin
│   ├── Makefile
│   ├── make_files.sh
│   ├── clean_files.sh
│   ├── train.sh
│   ├── inference.sh
│   └── *.bin               # Pretrained weights (conv1-4, dense1-2 + biases)
├── Ros2_image_transport.zip # ROS2 image publisher/subscriber workspace
└── README.md
```

---

## CNN Architecture

4× Conv2D → MaxPool → Dense(500) → ReLU → Dense(2) → Softmax

Input: 128×128 RGB images. Output: binary class prediction (face / not face).

---

## Dependencies

- CUDA 10.2+ / CUDA 11+
- cuDNN
- cuBLAS
- OpenCV 4
- nvToolsExt
- g++, make
- ROS2 Humble (for image transport component only)

Tested on **Jetson Nano** (JetPack 4.6).

---

## CNN Training and Inference

```bash
git clone https://github.com/UCR-CSEE217/finalproject-f23-ml-inference-using-ros
cd cnn_train_inference
bash make_files.sh
bash train.sh
bash inference.sh
```

> **Note:** Place your dataset under `cnn_train_inference/dataset/` before training.

---

## ROS2 Image Transport

Tested on Ubuntu 20.04/22.04 with ROS2 Humble.

Install ROS2 Humble using the script here: https://gist.github.com/REGATTE/7101c20b7055d68e6f57b34687e4b8cd

```bash
unzip Ros2_image_transport.zip -d ~/
cd ~/image_transport_tutorials_ws/
source /opt/ros/humble/setup.bash
. install/setup.bash
rosdep install -i --from-path src --rosdistro humble -y
colcon build
```

Run the publisher:
```bash
ros2 run image_transport_tutorials my_publisher ~/image.jpg
```

Run the subscriber (separate terminal):
```bash
ros2 run image_transport_tutorials my_subscriber
```

The image renders in grayscale in a window named `view`.

---

## Presentation

[Project video](https://ucr.yuja.com/V/PlayList?node=39742290&a=610124213&autoplay=1)

---

## Team

- Sai Surya Vidul Chinthamaneni
- Saketh Bachu
- Nilesh Ram Balusu
