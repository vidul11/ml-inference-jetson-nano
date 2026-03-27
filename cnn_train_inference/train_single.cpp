#include "src/face.h"
#include "src/network.h"
#include "src/layer.h"
#include <iomanip>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <iostream>
#include <vector>


using namespace cudl;

int main(int argc, char* argv[])
{
    /* configure the network */
    int batch_size_train = 4;
    int num_steps_train = 100;
    int monitoring_step = 1;

    double learning_rate = 0.0002f;
    double lr_decay = 0.0005f;

    bool load_pretrain = false;
    bool file_save = true;

    int batch_size_test = batch_size_train;
    int num_steps_test = 1000;
    int a_size = 0;
    
    int output_n = batch_size_train;
    int output_h = 1;
    int output_w = 1;

    int input_n = batch_size_train;
    int input_c = 3;
    int input_h = 128;
    int input_w = 128;
    float *d_input = nullptr;


    std::cout << "== Face Recognition training with CUDNN ==" << std::endl;
    // phase 1. training
    std::cout << "[TRAIN]" << std::endl;
    // step 1. loading dataset
    FACE train_data_loader = FACE("./dataset");
    train_data_loader.train(batch_size_train, true);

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


    // if (load_pretrain)
    //     std::cout << "== Face Recognition training with Pretrained Weights ==" << std::endl;
    //     model.load_pretrain();
    model.train();
    // step 3. train
    int step = 0;
    Blob<float> *train_data = train_data_loader.get_data();
    Blob<float> *train_target = train_data_loader.get_target();

    train_data_loader.get_batch();

    int tp_count = 0;
    while (step < num_steps_train)
    {
        // nvtx profiling start
        std::string nvtx_message = std::string("step" + std::to_string(step));
        nvtxRangePushA(nvtx_message.c_str());
        // update shared buffer contents
        train_data->to(cuda);
        train_target->to(cuda);
        train_data = model.forward(train_data);
        tp_count += model.get_accuracy(train_target);
        // back-propagation
        model.backward(train_target);
        // update parameter
        // we will use learning rate decay to the learning rate
        learning_rate *= 1.f / (1.f + lr_decay * step);
        model.update(learning_rate);
        // fetch next data
        step = train_data_loader.next();
        // nvtx profiling end
        nvtxRangePop();
        // calculation softmax loss
        if (step % monitoring_step == 0)
        {
            float loss = model.loss(train_target);
            float accuracy =  100.f * tp_count / monitoring_step / batch_size_train;
            
            std::cout << "step: " << std::right << std::setw(4) << step << \
                         ", loss: " << std::left << std::setw(5) << std::fixed << std::setprecision(3) << loss << \
                         ", accuracy: " << accuracy << "%" << std::endl;

            tp_count = 0;
        }

    }
    // trained parameter save
    if (file_save)
        model.write_file();

    std::cout << "Training Completed." << std::endl;

    return 0;
}
