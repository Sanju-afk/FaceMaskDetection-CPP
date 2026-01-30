#include "../include/InferenceEngine.h"
#include <iostream>

InferenceEngine::InferenceEngine(const std::string& model_path) {
    model = tflite::FlatBufferModel::BuildFromFile(model_path.c_str());
    if (!model) {
        std::cerr << "Failed to load model: " << model_path << std::endl;
        exit(-1); 
    }    
    
    tflite::InterpreterBuilder(*model, resolver)(&interpreter);
    if (!interpreter) {
        std::cerr << "Failed to construct interpreter!" << std::endl;
        exit(-1);
    }
    
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        std::cerr << "Failed to allocate tensors!" << std::endl;
        exit(-1);
    }
    
    // Get input dimensions from the first input tensor
    int input_index = interpreter->inputs()[0];
    TfLiteIntArray* dims = interpreter->tensor(input_index)->dims;
    
    // Note: TFLite dims are usually [Batch, Height, Width, Channels]
    input_height   = dims->data[1];
    input_width    = dims->data[2];
    input_channels = dims->data[3];
    
    std::cout << "Model Loaded! Expecting Input: " << input_width << "x" << input_height << "x" << input_channels << std::endl;
}

InferenceEngine::~InferenceEngine() {
    // std::unique_ptr handles cleanup automatically
}

float InferenceEngine::predict(const cv::Mat& input_image) {
    if (input_image.empty()) return -1.0f;

    cv::Mat processed_image;
    
    // 1. Resize to model requirements
    cv::resize(input_image, processed_image, cv::Size(input_width, input_height));
    
    // 2. Convert BGR (OpenCV default) to RGB
    cv::cvtColor(processed_image, processed_image, cv::COLOR_BGR2RGB);
    
    // 3. Convert to Float32 and Normalize (0.0 to 1.0)
    processed_image.convertTo(processed_image, CV_32FC3, 1.0 / 255.0);
    
    // 4. Copy data to TFLite input tensor
    float* input_data_ptr = interpreter->typed_input_tensor<float>(0);
    if (!input_data_ptr) return -1.0f;

    // Ensure the data is copied correctly into the pre-allocated tensor memory
    std::memcpy(input_data_ptr, processed_image.data, 
                processed_image.total() * processed_image.elemSize());
    
    // 5. Run inference
    if (interpreter->Invoke() != kTfLiteOk) {
        std::cerr << "Inference failed!" << std::endl;
        return -1.0f;
    }
    
    // 6. Extract results from the first output tensor
    float *output = interpreter->typed_output_tensor<float>(0);
    
    return output[0];
}





























