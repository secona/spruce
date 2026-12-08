{
  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
  };

  outputs =
    inputs:
    inputs.flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [ "x86_64-linux" ];

      perSystem =
        { system, ... }:
        let
          pkgs = import inputs.nixpkgs {
            inherit system;
            config.allowUnfree = true;
          };
          cuda = pkgs.cudaPackages_13;
          # Give CMake a single root for the split CUDA packages.
          cudaToolkit = pkgs.symlinkJoin {
            name = "spruce-cuda-toolkit";
            paths = [
              cuda.cuda_nvcc
              cuda.cuda_crt
              cuda.cuda_cudart
              (pkgs.lib.getDev cuda.cccl)
              (pkgs.lib.getOutput "include" cuda.libcusparse)
              (pkgs.lib.getLib cuda.libcusparse)
            ];
          };
        in
        {
          devShells.default = (pkgs.buildFHSEnv {
            name = "spruce";
            targetPkgs = pkgs: [
              pkgs.cmake
              pkgs.ninja
              pkgs.clang
              pkgs.clang-tools
              pkgs.lld
              pkgs.git
              pkgs.pkg-config
              pkgs.python313
              pkgs.zlib
              pkgs.zlib.dev
              pkgs.libxml2
              pkgs.libxml2.dev
              cudaToolkit
            ];
            profile = ''
              export CUDAToolkit_ROOT="${cudaToolkit}"
              export CMAKE_LIBRARY_PATH="/run/opengl-driver/lib''${CMAKE_LIBRARY_PATH:+:$CMAKE_LIBRARY_PATH}"
              export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath [
                pkgs.zlib
                pkgs.libxml2
                pkgs.stdenv.cc.cc.lib
                cudaToolkit
              ]}:''${LD_LIBRARY_PATH:-}"
            '';
          }).env;
        };
    };
}
