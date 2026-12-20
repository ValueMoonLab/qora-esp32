# Front end switch. Default = English: dizione (espeak-ng port) + phonemize.cpp.
# -DTV_ZH_FRONTEND=ON: the Chinese model ships a table-only front end (no 5.4 MB of dictionaries,
# no C++ runtime), same tvp_* API, data in the phonemizer partition (tools/pack_zh_front.py):
#   idf.py -B build/cardputer -DBOARD=cardputer -DTV_ZH_FRONTEND=ON build
if(TV_ZH_FRONTEND)
    set(TV_FRONTEND_SRCS "phonemize_zh.c" "zh_tn.c")
    set(TV_FRONTEND_INCLUDES "")
else()
    file(GLOB DIZIONE_SRCS "${CMAKE_CURRENT_LIST_DIR}/../../third_party/dizione/*.cpp")
    set(TV_FRONTEND_SRCS "phonemize.cpp" ${DIZIONE_SRCS})
    set(TV_FRONTEND_INCLUDES "../../third_party/dizione")
endif()
idf_component_register(
    SRCS "main.c" "line_input.c" "tv_kernels_s3.c" "tv_arena.c" "kernels_s3.S" "sentences.c" ${TV_FRONTEND_SRCS}
         "../boards/${BOARD}/board.c" "../drivers/es8311.c" "../drivers/i2s_player.c" "../drivers/ws2812.c"
         "../../engine/tv.c" "../../engine/tv_dsp.c"
    INCLUDE_DIRS "." "../drivers" "../../engine" ${TV_FRONTEND_INCLUDES}
    REQUIRES esp_partition spi_flash esp_timer esp_driver_usb_serial_jtag esp_driver_i2c esp_driver_i2s esp_driver_rmt)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-parameter -Wno-format-truncation)
# Tile size (engine/tv.c honours -DTV_TILE; the buffers scale linearly with it). A board without
# PSRAM cannot host the tile=64 scratch (684,544 B): tile=8 costs 89,600 B and leaves ~1.8 s of
# per-position state (768 B per position) inside the ~239 KB of internal RAM left after the model.
if(NOT DEFINED TV_TILE)
    if(BOARD STREQUAL "cardputer")
        set(TV_TILE 4)
    else()
        set(TV_TILE 64)
    endif()
endif()
if(NOT DEFINED TV_VOC_BLOCK)
    if(BOARD STREQUAL "cardputer")
        set(TV_VOC_BLOCK 1024)
    else()
        set(TV_VOC_BLOCK 8192)
    endif()
endif()
target_compile_definitions(${COMPONENT_LIB} PRIVATE TV_TILE=${TV_TILE} VOC_BLOCK=${TV_VOC_BLOCK})
if(NOT TV_ZH_FRONTEND)
    set_source_files_properties(${DIZIONE_SRCS} "phonemize.cpp" PROPERTIES COMPILE_OPTIONS "-std=gnu++17;-Wno-error;-Wno-unused-variable;-Wno-missing-field-initializers")
endif()
