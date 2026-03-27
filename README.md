# ML Inference on Jetson Nano using cuDNN, cuBLAS, and ROS2

Face recognition CNN built from scratch using NVIDIA cuDNN and cuBLAS, deployed on a Jetson Nano. The model treats face recognition as a binary classification problem. A separate ROS2 component handles image transport between publisher and subscriber nodes.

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
├── images/
│   └── lenet_architecture.jpeg
└── README.md
```

---

## CNN Architecture

LeNet-based architecture adapted for binary face classification.

![LeNet Architecture](images/lenet_architecture.jpeg)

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

## Dataset

800 images total (400 per person) collected from two team members using a Logitech C270 HD webcam. Images are assigned binary class labels (0 and 1). Place the dataset under `cnn_train_inference/dataset/` with one subfolder per class before training.

---

## CNN Training and Inference

```bash
git clone https://github.com/vidul11/ml-inference-jetson-nano.git
cd ml-inference-jetson-nano/cnn_train_inference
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

## Results

GPU vs CPU benchmark on matrix multiplication (1024×1024×1024):

| Platform | Time |
|----------|------|
| GPU (Jetson) | 13.6 ms |
| CPU | 9925 ms |

The GPU delivers a ~729× speedup on this operation. Running the full LeNet inference pipeline on GPU shows a similar magnitude of improvement over CPU execution.

---

## Known Limitations

The CNN training/inference and ROS2 image transport both work independently. Full integration — running CNN inference inside a ROS2 subscriber node — was not completed. The blocker was configuring ROS2's CMakeLists.txt to compile `.cu` CUDA files, which requires a non-standard setup under the ROS2 compositions build system. This remains a target for future work.

---

## Course

This project was built for **UCR EE/CS 217 — GPU Architecture and Parallel Programming (Fall 2023)** by Sai Surya Vidul Chinthamaneni, Saketh Bachu, and Nilesh Ram Balusu.