/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// AOT Winograd conv instances with 4 waves per group (see
// winograd_conv_impl.h): 4,1,0 general, shape class (C16 and any C) and
// residual (C16 and any C), and the shape-class instances with a
// channels-last output, input or both, or reading a 2x view's source; the
// residual instances with a channels-last output (and residual), input or
// both; and the odd-class instances (an odd H or W) in the four layouts.
#include "winograd_conv_impl.h"

namespace {
using Kind = HipWinogradKind;
constexpr HipWinogradInstance kInstances[] = {
    {true, false, Kind::General, hip_winograd_launch_instance<4, true, false>},
    {true, false, Kind::Class,
     hip_winograd_launch_instance<4, true, false, true>},
    {true, false, Kind::ClassC16,
     hip_winograd_launch_instance<4, true, false, true, true>},
    {true, false, Kind::Res, hip_winograd_launch_res<4, true, false, false>},
    {true, false, Kind::ResC16, hip_winograd_launch_res<4, true, false, true>},
    {true, false, Kind::ClassNhwc,
     hip_winograd_launch_instance<4, true, false, true, false, true>},
    {true, false, Kind::ClassC16Nhwc,
     hip_winograd_launch_instance<4, true, false, true, true, true>},
    {true, false, Kind::ClassIn,
     hip_winograd_launch_instance<4, true, false, true, false, false, true>},
    {true, false, Kind::ClassC16In,
     hip_winograd_launch_instance<4, true, false, true, true, false, true>},
    {true, false, Kind::ClassInNhwc,
     hip_winograd_launch_instance<4, true, false, true, false, true, true>},
    {true, false, Kind::ClassC16InNhwc,
     hip_winograd_launch_instance<4, true, false, true, true, true, true>},
    {true, false, Kind::ClassD2s,
     hip_winograd_launch_view<4, true, false, false, 1>},
    {true, false, Kind::ClassC16D2s,
     hip_winograd_launch_view<4, true, false, true, 1>},
    {true, false, Kind::ClassUp2,
     hip_winograd_launch_view<4, true, false, false, 2>},
    {true, false, Kind::ClassC16Up2,
     hip_winograd_launch_view<4, true, false, true, 2>},
    {true, false, Kind::ClassD2sIn,
     hip_winograd_launch_view<4, true, false, false, 1, true>},
    {true, false, Kind::ClassC16D2sIn,
     hip_winograd_launch_view<4, true, false, true, 1, true>},
    {true, false, Kind::ResNhwc,
     hip_winograd_launch_res<4, true, false, false, true>},
    {true, false, Kind::ResC16Nhwc,
     hip_winograd_launch_res<4, true, false, true, true>},
    {true, false, Kind::ResIn,
     hip_winograd_launch_res<4, true, false, false, false, true>},
    {true, false, Kind::ResC16In,
     hip_winograd_launch_res<4, true, false, true, false, true>},
    {true, false, Kind::ResInNhwc,
     hip_winograd_launch_res<4, true, false, false, true, true>},
    {true, false, Kind::ResC16InNhwc,
     hip_winograd_launch_res<4, true, false, true, true, true>},
    {true, false, Kind::Odd,
     hip_winograd_launch_instance<4, true, false, true, false, false, false,
                                  true>},
    {true, false, Kind::OddC16,
     hip_winograd_launch_instance<4, true, false, true, true, false, false,
                                  true>},
    {true, false, Kind::OddNhwc,
     hip_winograd_launch_instance<4, true, false, true, false, true, false,
                                  true>},
    {true, false, Kind::OddC16Nhwc,
     hip_winograd_launch_instance<4, true, false, true, true, true, false,
                                  true>},
    {true, false, Kind::OddIn,
     hip_winograd_launch_instance<4, true, false, true, false, false, true,
                                  true>},
    {true, false, Kind::OddC16In,
     hip_winograd_launch_instance<4, true, false, true, true, false, true,
                                  true>},
    {true, false, Kind::OddInNhwc,
     hip_winograd_launch_instance<4, true, false, true, false, true, true,
                                  true>},
    {true, false, Kind::OddC16InNhwc,
     hip_winograd_launch_instance<4, true, false, true, true, true, true,
                                  true>},
};
} // namespace

HipWinogradTable hip_winograd_table_nw4() {
  return {kInstances, sizeof(kInstances) / sizeof(kInstances[0])};
}
