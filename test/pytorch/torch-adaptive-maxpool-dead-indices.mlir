module {
  func.func @main(%input: !torch.vtensor<[1,1,4,4],f16>) -> !torch.vtensor<[1,1,2,2],f16> {
    %two = torch.constant.int 2
    %sizes = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %out, %indices = torch.aten.adaptive_max_pool2d %input, %sizes : !torch.vtensor<[1,1,4,4],f16>, !torch.list<int> -> !torch.vtensor<[1,1,2,2],f16>, !torch.vtensor<[1,1,2,2],si64>
    return %out : !torch.vtensor<[1,1,2,2],f16>
  }
}
