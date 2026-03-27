#ifndef _FACE_H_
#define _FACE_H_

#include <string>
#include <fstream>
#include <array>
#include <vector>
#include <algorithm>
#include <random>
#include <iostream>
#include <assert.h>

#include "blob.h"

namespace cudl
{

#define FACE_CLASS 2

class FACE
{
    public:
    FACE() : dataset_dir_("./") {}
    FACE(std::string dataset_dir) : dataset_dir_(dataset_dir) {}
    ~FACE();

    // load train dataset
    void train(int batch_size = 1, bool shuffle = true);

    // load test dataset
    void test(int batch_size = 1);

    // update shared batch data buffer at current step index
    void get_batch();
    // increase current step index
    // optionally it updates shared buffer if input parameter is true.
    int  next();

    // returns a pointer which has input batch data
    Blob<float>* get_data()   { return data_;  }
    // returns a pointer which has target batch data
    Blob<float>* get_target() { return target_;}

    private:
    // predefined file names
    std::string dataset_dir_;
#ifdef __linux__
    // std::string train_dataset_file_ = "train-images-idx3-ubyte";
    // std::string train_label_file_   = "train-labels-idx1-ubyte";
    // std::string test_dataset_file_  = "t10k-images-idx3-ubyte";
    // std::string test_label_file_    = "t10k-labels-idx1-ubyte";
    std::string train_dataset_file_ = "full_data_ubyte";
    std::string train_label_file_   = "full_labels_ubyte";

    std::string test_dataset_file_  = "inference_ubyte";
    std::string test_label_file_    = "full_labels_ubyte";

#elif _WIN32
    std::string train_dataset_file_ = "train-images.idx3-ubyte";
    std::string train_label_file_ 	= "train-labels.idx1-ubyte";
    std::string test_dataset_file_ 	= "t10k-images.idx3-ubyte";
    std::string test_label_file_ 	= "t10k-labels.idx1-ubyte";
#endif

    // container
    std::vector<std::vector<float>> data_pool_;
    std::vector<std::array<float, FACE_CLASS>> target_pool_;
    Blob<float>* data_ = nullptr;
    Blob<float>* target_ = nullptr;

    // data loader initialization
    void load_data(std::string &image_file_path);
    void load_target(std::string &label_file_path);

    void normalize_data();

    int to_int(uint8_t *ptr);

    // data loader control
    int  step_       = -1;
    bool shuffle_;
    int  batch_size_ = 1;
    int  channels_   = 1;
    int  height_     = 1;
    int  width_      = 1;
    int  num_classes_= 2;
    int  num_steps_  = 0;

    void create_shared_space();
    void shuffle_dataset();
};

} // namespace cudl


#endif // _FACE_H_
