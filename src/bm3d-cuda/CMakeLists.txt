# bm3d-cuda/CMakeLists.txt

# Decode and encode PNG files with libpng. Without it, CImg runs the external
# ImageMagick or GraphicsMagick tools (convert, gm), which may not be installed.
find_package(PNG)
if(PNG_FOUND)
    set(BM3D_PNG_OPTIONS -Dcimg_use_png)
    set(BM3D_PNG_LIBRARIES PNG::PNG)
else()
    message(STATUS "libpng not found: bm3d-cuda needs ImageMagick or GraphicsMagick to read PNG files")
endif()

add_hecbench_benchmark(
    NAME bm3d
    MODEL cuda
    SOURCES blockmatching.cu dct8x8.cu filtering.cu main.cu
    CATEGORIES imaging
    COMPILE_OPTIONS ${BM3D_PNG_OPTIONS}
    LINK_LIBRARIES pthread ${BM3D_PNG_LIBRARIES}
)
