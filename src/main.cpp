#include <opencv2/opencv.hpp>
#include "../include/InferenceEngine.h"
#include <iostream>

void drawResult(cv::Mat& frame, const cv::Rect& face, float score, 
const std::string& label);

int main(int argc, char** argv){
	//path to trained tflite model
	std::string model_path = "../assets/mask_model.tflite";
	
	//path to opencv face detector
	std::string cascade_path = "../assets/haarcascade_frontalface_default.xml";
	
	//load engine
	std::cout << "Loading TFlite model..." << std::endl;
	InferenceEngine engine(model_path);
	
	//load face detector
	cv::CascadeClassifier face_detector;
	if (!face_detector.load(cascade_path)){
		std::cerr << "Could not load Haar Cascade ! Check path : " << cascade_path << std::endl;
	return -1;	
	}
	
	//open camera
	cv::VideoCapture cap(0); // 0 is default webcam
	if (!cap.isOpened()){
		std::cerr << "Could not load webcam !! " << std::endl;
		return -1;
	}
	
	cv::Mat frame;
	std::cout << "Starting Loop, Press ESC to quit. " << std::endl;
	
	
	while (true){
		cap >> frame;
		if (frame.empty()) break;
		
		//detect faces
		std::vector<cv::Rect> faces;
		cv::Mat gray;
		cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
		
		// Equalize histogram for better detection in low light
	        cv::equalizeHist(gray, gray);
		
		face_detector.detectMultiScale(gray, faces, 1.1, 4);
		
		//processing each face
		for (const auto& face : faces){
			// Safety: Ensure the ROI is within frame boundaries
		        cv::Rect safe_face = face & cv::Rect(0, 0, frame.cols, frame.rows);
        		cv::Mat face_roi = frame(safe_face);
			
			//ask brain if this face is wearing a mask
			float prediction = engine.predict(face_roi);
			
			
			//interpret result, if prediction < 0.5 => There is mask
			std::string label = (prediction > 0.5f) ? "No Mask" : "Mask";
			
			//draw it on screen
			drawResult(frame, face, prediction, label);
		}
		
		//show the window
		cv::imshow("Face Mask Detection", frame);
		
		//exit on ESC key
		if (cv::waitKey(1) == 27) break;		
	}
	
	cap.release();
	cv::destroyAllWindows();
	return 0;
}



