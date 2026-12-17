module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2],f32> {
    %ord = torch.constant.int 2
    %axis = torch.constant.int -1
    %dims = torch.prim.ListConstruct %axis : (!torch.int) -> !torch.list<int>
    %keep = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.linalg_vector_norm %input, %ord, %dims, %keep, %none : !torch.vtensor<[2,3],f32>, !torch.int, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[2],f32>
    return %out : !torch.vtensor<[2],f32>
  }
}
