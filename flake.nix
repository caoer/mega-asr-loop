{
  description = "mega-asr-loop: a personal speech-recognition improvement loop";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" "x86_64-darwin" ];
      each = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      # The CLI with its stdlib core. The extras (quality, sherpa, train) and the recipe run from a checkout under uv.
      packages = each (pkgs: rec {
        mega-asr-loop = pkgs.python3Packages.buildPythonApplication {
          pname = "mega-asr-loop";
          version = "0.1.0";
          pyproject = true;
          src = ./.;
          build-system = [ pkgs.python3Packages.setuptools ];
          pythonImportsCheck = [ "mega_asr_loop" ];
          meta = {
            description = "A personal speech-recognition improvement loop";
            license = pkgs.lib.licenses.asl20;
            mainProgram = "mega-asr-loop";
          };
        };
        default = mega-asr-loop;
      });

      # `nix develop`, then `uv run pytest` or examples/public-demo.sh: uv installs the Python packages on the
      # shell's own interpreter, 3.12, which every locked wheel covers (sherpa-onnx has none for 3.14); Linux
      # wheels find libstdc++ and zlib through LD_LIBRARY_PATH, and glibc finds time zones through TZDIR, so the
      # shell works under `nix develop -i` too.
      devShells = each (pkgs: {
        default = pkgs.mkShell {
          packages = [ pkgs.python312 pkgs.uv pkgs.ffmpeg-headless pkgs.git pkgs.curl pkgs.go ];
          env = {
            UV_PYTHON = "${pkgs.python312}/bin/python3";
            UV_PYTHON_DOWNLOADS = "never";
            SSL_CERT_FILE = "${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt";
          } // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
            TZDIR = "${pkgs.tzdata}/share/zoneinfo";
          };
        };
      });
    };
}
