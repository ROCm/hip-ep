module {
  func.func @main(%input: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[2,3],f32> {
    %axis = torch.constant.int 2
    %false = torch.constant.bool false
    %none = torch.constant.none
    %axes = torch.prim.ListConstruct %axis : (!torch.int) -> !torch.list<int>
    %out = torch.aten.mean.dim %input, %axes, %false, %none : !torch.vtensor<[2,3,4],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[2,3],f32>
    return %out : !torch.vtensor<[2,3],f32>
  }
  func.func @mean_all(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[],f32> {
    %false = torch.constant.bool false
    %none = torch.constant.none
    %axes = torch.prim.ListConstruct : () -> !torch.list<int>
    %mean = torch.aten.mean.dim %input, %axes, %false, %none : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
    return %mean : !torch.vtensor<[],f32>
  }
}
