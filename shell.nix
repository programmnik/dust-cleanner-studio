{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = with pkgs; [
    python312
    stdenv.cc.cc.lib
    zlib
    zstd
    libGL
    libglvnd
    glib
    libxkbcommon
    libx11
    libxcb
    libxext
    libxrender
    xcbutilcursor
    fontconfig
    freetype
    dbus
    wayland
  ];

  shellHook = ''
    export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [
      pkgs.stdenv.cc.cc.lib
      pkgs.zlib
      pkgs.zstd
      pkgs.libGL
      pkgs.libglvnd
      pkgs.glib
      pkgs.libxkbcommon
      pkgs.libx11
      pkgs.libxcb
      pkgs.libxext
      pkgs.libxrender
      pkgs.xcbutilcursor
      pkgs.fontconfig
      pkgs.freetype
      pkgs.dbus
      pkgs.wayland
    ]}:$LD_LIBRARY_PATH"

    if [ ! -d ".venv" ]; then
      python -m venv .venv
    fi
    source .venv/bin/activate
  '';
}
