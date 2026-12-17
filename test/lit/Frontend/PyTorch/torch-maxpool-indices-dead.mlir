module {
  func.func @main(%input: !torch.vtensor<[1,1,4,4],f16>) -> !torch.vtensor<[1,1,2,2],f16> {
    %two = torch.constant.int 2
    %one = torch.constant.int 1
    %zero = torch.constant.int 0
    %kernel = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %dilation = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %false = torch.constant.bool false
    %out, %indices = torch.aten.max_pool2d_with_indices %input, %kernel, %kernel, %pad, %dilation, %false : !torch.vtensor<[1,1,4,4],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,2,2],f16>, !torch.vtensor<[1,1,2,2],si64>
    return %out : !torch.vtensor<[1,1,2,2],f16>
  }
}
