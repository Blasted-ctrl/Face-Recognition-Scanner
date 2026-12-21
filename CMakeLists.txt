cmake_minimum_required(VERSION 3.16)
project(FaceScanner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED)
if(OpenCV_VERSION VERSION_LESS 4.8)
    message(FATAL_ERROR "OpenCV 4.8 or newer is required, found ${OpenCV_VERSION}")
endif()

file(GLOB SCANNER_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)
add_executable(face_scanner ${SCANNER_SOURCES})
target_link_libraries(face_scanner PRIVATE ${OpenCV_LIBS})
if(MSVC)
    target_compile_options(face_scanner PRIVATE /W4)
else()
    target_compile_options(face_scanner PRIVATE -Wall -Wextra -Wpedantic)
endif()

# The ONNX models are pulled from OpenCV Zoo on first configure and checked by hash.
set(MODEL_DIR ${CMAKE_SOURCE_DIR}/models)
set(ZOO https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models)
function(fetch_model folder name sha256)
    if(EXISTS ${MODEL_DIR}/${name})
        return()
    endif()
    message(STATUS "Downloading ${name}")
    file(DOWNLOAD ${ZOO}/${folder}/${name} ${MODEL_DIR}/${name} EXPECTED_HASH SHA256=${sha256} STATUS result)
    list(GET result 0 code)
    if(NOT code EQUAL 0)
        file(REMOVE ${MODEL_DIR}/${name})
        message(WARNING "Could not download ${name}. Get it from ${ZOO}/${folder}/${name} and put it in models/.")
    endif()
endfunction()
fetch_model(face_detection_yunet face_detection_yunet_2023mar.onnx
            8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4)
fetch_model(face_recognition_sface face_recognition_sface_2021dec.onnx
            0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79)
fetch_model(facial_expression_recognition facial_expression_recognition_mobilefacenet_2022july.onnx
            4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9)
