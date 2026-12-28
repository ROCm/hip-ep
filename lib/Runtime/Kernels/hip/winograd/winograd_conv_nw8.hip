/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// AOT Winograd conv instances with 8 waves per group (see
// winograd_conv_impl.h): 8,1,0 general, and shape class and residual for
// C a multiple of 16 only (the configuration of many channels; another C runs
// the general instance, or the 4-wave residual instance).
#include "winograd_conv_impl.h"

namespace {
using Kind = HipWinogradKind;
constexpr HipWinogradInstance kInstances[] = {
    {true, false, Kind::General, hip_winograd_launch_instance<8, true, false>},
    {true, false, Kind::ClassC16,
     hip_winograd_launch_instance<8, true, false, true, true>},
    {true, false, Kind::ResC16, hip_winograd_launch_res<8, true, false, true>},
    {true, false, Kind::ClassC16Nhwc,
     hip_winograd_launch_instance<8, true, false, true, true, true>},
    {true, false, Kind::ClassC16In,
     hip_winograd_launch_instance<8, true, false, true, true, false, true>},
    {true, false, Kind::ClassC16InNhwc,
     hip_winograd_launch_instance<8, true, false, true, true, true, true>},
    {true, false, Kind::ClassC16D2s,
     hip_winograd_launch_view<8, true, false, true, 1>},
    {true, false, Kind::ClassC16Up2,
     hip_winograd_launch_view<8, true, false, true, 2>},
    {true, false, Kind::ClassC16D2sIn,
     hip_winograd_launch_view<8, true, false, true, 1, true>},
    {true, false, Kind::ResC16Nhwc,
     hip_winograd_launch_res<8, true, false, true, true>},
    {true, false, Kind::ResC16In,
     hip_winograd_launch_res<8, true, false, true, false, true>},
    {true, false, Kind::ResC16InNhwc,
     hip_winograd_launch_res<8, true, false, true, true, true>},
    {true, false, Kind::OddC16,
     hip_winograd_launch_instance<8, true, false, true, true, false, false,
                                  true>},
    {true, false, Kind::OddC16Nhwc,
     hip_winograd_launch_instance<8, true, false, true, true, true, false,
                                  true>},
    {true, false, Kind::OddC16In,
     hip_winograd_launch_instance<8, true, false, true, true, false, true,
                                  true>},
    {true, false, Kind::OddC16InNhwc,
     hip_winograd_launch_instance<8, true, false, true, true, true, true,
                                  true>},
};
} // namespace

HipWinogradTable hip_winograd_table_nw8() {
  return {kInstances, sizeof(kInstances) / sizeof(kInstances[0])};
}
