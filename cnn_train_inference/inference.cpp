#include "src/face.h"
#include "src/network.h"
#include "src/layer.h"

#include <iomanip>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include <opencv2/core/core.hpp>
#include <fstream>
#include "opencv2/highgui/highgui.hpp"
#include "opencv2/imgcodecs.hpp"


using namespace cudl;

int main(int argc, char* argv[])
{
    /* configure the network */
    bool load_pretrain = true;
    int batch_size_test = 4;
    int num_steps_test = 1;    
    int output_n = batch_size_test;
    int output_h = 1;
    int output_w = 1;
    int input_n = batch_size_test;
    int input_c = 3;
    int input_h = 128;
    int input_w = 128;
    float *d_input = nullptr;
    Blob<float>*data_ = nullptr;
    std::cout << "== Face Recognition inference with CUDNN ==" << std::endl;

    // step 2. model initialization
    Network model;
    model.add_layer(new Conv2D("conv1", 20, 5));
    model.add_layer(new Pooling("pool", 2, 0, 2, CUDNN_POOLING_MAX));
    model.add_layer(new Conv2D("conv2", 50, 5));
    model.add_layer(new Pooling("pool", 2, 0, 2, CUDNN_POOLING_MAX));
    model.add_layer(new Conv2D("conv3", 100, 5));
    model.add_layer(new Pooling("pool", 2, 0, 2, CUDNN_POOLING_MAX));
    model.add_layer(new Conv2D("conv4", 100, 5));
    model.add_layer(new Pooling("pool", 2, 0, 2, CUDNN_POOLING_MAX));
    model.add_layer(new Dense("dense1", 500));
    model.add_layer(new Activation("relu", CUDNN_ACTIVATION_RELU));
    model.add_layer(new Dense("dense2", 2));
    model.add_layer(new Softmax("softmax"));
    model.cuda();

    if (load_pretrain)
        std::cout << "== Inferencing with Pretrained Weights ==" << std::endl;
        model.load_pretrain();

    std::cout << "[INFERENCE]" << std::endl;
    FACE test_data_loader = FACE("./dataset");
    test_data_loader.test(batch_size_test);

    model.test();
    // step 3. iterates the testing loop
    Blob<float> *test_data = test_data_loader.get_data();
    Blob<float> *test_target = test_data_loader.get_target();
    // int int_vec, tp_c;
    test_data_loader.get_batch();
    int pred = 0;
    int tp_count = 0;
    int step = 0;
    while (step < num_steps_test)
    {
        // nvtx profiling start
        std::string nvtx_message = std::string("step" + std::to_string(step));
        nvtxRangePushA(nvtx_message.c_str());
        // update shared buffer contents
		test_data->to(cuda);
		test_target->to(cuda);
        // forward
        model.forward(test_data);
        pred = model.get_prediction(test_target);
        // fetch next data
        step = test_data_loader.next();
        // nvtx profiling stop
        nvtxRangePop();
    }
    std::string name_pred = "None";
    if (pred == 0)
        name_pred = "Nilesh";
    if (pred==1)
        name_pred = "Saketh";
    std::cout << "Predicted Person: " << name_pred<< std::endl;
    std::cout << "Done." << std::endl;

    return 0;
}
