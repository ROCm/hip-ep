add_executable(hip-to-xir-opt hip-to-xir-opt.cpp)
target_link_libraries(hip-to-xir-opt PRIVATE HipToXIR MLIROptLib)
install(TARGETS hip-to-xir-opt RUNTIME DESTINATION bin)
