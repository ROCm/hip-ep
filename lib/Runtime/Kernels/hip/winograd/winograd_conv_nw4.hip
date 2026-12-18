/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// AOT Winograd conv instances with 4 waves per group (see
// winograd_conv_impl.h): 4,1,0 general, shape class (C16 and any C) and
// residual (C16 and any C), and the shape-class instances with a
// channels-last output, input or both, or reading a 2x view's source.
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
};
} // namespace

HipWinogradTable hip_winograd_table_nw4() {
  return {kInstances, sizeof(kInstances) / sizeof(kInstances[0])};
}
