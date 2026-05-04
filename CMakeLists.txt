
 # CLOUDRUNNER
 cmake_minimum_required(VERSION 3.9)

 # Optional vcpkg integration: only used if VCPKG_ROOT is set in the environment
 # and the caller hasn't already supplied a toolchain via -DCMAKE_TOOLCHAIN_FILE.
 # Must be set before project().
 if(NOT DEFINED CMAKE_TOOLCHAIN_FILE AND DEFINED ENV{VCPKG_ROOT})
     set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake" CACHE STRING "")
 endif()

 project(cloudrunner)

 # init_qt: Let's do the CMake job for us
 set(CMAKE_AUTOMOC ON) # For meta object compiler
 set(CMAKE_AUTORCC ON) # Resource files
 set(CMAKE_AUTOUIC ON) # UI files

 # Find includes in corresponding build directories
 set(CMAKE_INCLUDE_CURRENT_DIR ON)


 # Find the QtWidgets library
 find_package(Qt5 REQUIRED Widgets)
 find_package(VTK REQUIRED)
 find_package(PCL 1.7.1 REQUIRED)
 find_package(OpenMP REQUIRED)
#  find_package(cpprestsdk REQUIRED)

 # Fix a compilation bug under ubuntu 16.04 (Xenial)
 list(REMOVE_ITEM PCL_LIBRARIES "vtkproj4")

 include_directories(${PCL_INCLUDE_DIRS})
 add_definitions(${PCL_DEFINITIONS})

 set(project_SOURCES main.cpp cloudrunner.cpp cloudrunner.ui)

 add_executable(${PROJECT_NAME} ${project_SOURCES})

 target_link_libraries(${PROJECT_NAME} ${PCL_LIBRARIES} Qt5::Widgets vtkGUISupportQt)
 target_link_libraries(${PROJECT_NAME} jsoncpp)
 target_link_libraries(${PROJECT_NAME} OpenMP::OpenMP_CXX)
#  target_link_libraries(${PROJECT_NAME} PRIVATE cpprestsdk::cpprest)