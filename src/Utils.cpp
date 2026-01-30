#include <opencv2/opencv.hpp>
#include <string>

void drawResult(cv::Mat&frame, const cv::Rect& face, float score,
const std::string& label){
	
	cv::Scalar color;
	if (score < 0.5f){
		color = cv::Scalar(0, 255, 0); //Green (Mask present)
	}else{
		color = cv::Scalar(0, 0, 255);
	}
	
	//Drawing the box
	cv::rectangle(frame,face,color,2);
	
	//create label text
	std::string text = label + " ( " + std::to_string(static_cast<int>(score*100)) + "%)";
	
	//background for text
	int label_y = std::max(face.y,20);
	cv::rectangle(
		frame,
		cv::Point(face.x, label_y-20), 
		cv::Point(face.x + face.width, label_y), 
		color, 
		-1
	);
	
	//write the text
	cv::putText(
		frame ,
		text, 
		cv::Point(face.x+5, label_y-5), 
		cv::FONT_HERSHEY_SIMPLEX, 
		0.5,
		cv::Scalar(255,255,255), 1
		);
}

