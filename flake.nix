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
          python = pkgs.python313;
          evalRequirements = ./eval/requirements.txt;
          evalEnvKey = "${builtins.baseNameOf python.outPath}-${builtins.hashFile "sha256" evalRequirements}";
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
              python
              pkgs.util-linux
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

              spruce_eval_venv="''${XDG_CACHE_HOME:-$HOME/.cache}/spruce/venvs/${evalEnvKey}"
              mkdir -p "$(dirname "$spruce_eval_venv")" || exit 1
              (
                flock 9 || exit 1
                if [ ! -f "$spruce_eval_venv/.installed" ]; then
                  "${python}/bin/python" -m venv "$spruce_eval_venv" &&
                    "$spruce_eval_venv/bin/python" -m pip install -r "${evalRequirements}" &&
                    touch "$spruce_eval_venv/.installed"
                fi
              ) 9>"$spruce_eval_venv.lock" >&2 || exit 1
              source "$spruce_eval_venv/bin/activate"
              unset spruce_eval_venv
            '';
          }).env;
        };
    };
}
