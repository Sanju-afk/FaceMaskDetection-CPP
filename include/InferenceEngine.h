#ifndef INFERENCE_ENGINE_H
#define INFERENCE_ENGINE_H

#include <memory>   
#include <string>
#include <vector>

#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model.h"
#include <opencv2/opencv.hpp>

class InferenceEngine {
public:
    explicit InferenceEngine(const std::string& model_path);
    ~InferenceEngine();

    float predict(const cv::Mat& input_image);

private:
    std::unique_ptr<tflite::FlatBufferModel> model;
    std::unique_ptr<tflite::Interpreter> interpreter;
    tflite::ops::builtin::BuiltinOpResolver resolver;

    int input_width;
    int input_height;
    int input_channels;
}; 
#endif


