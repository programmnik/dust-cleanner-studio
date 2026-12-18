{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = with pkgs; [
    python312
    stdenv.cc.cc.lib
    zlib
    libGL
    glib
    libxkbcommon
    libx11
    libxcb
    libxext
    libxrender
    fontconfig
    freetype
    dbus
    wayland
  ];

  shellHook = ''
    export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [
      pkgs.stdenv.cc.cc.lib
      pkgs.zlib
      pkgs.libGL
      pkgs.glib
      pkgs.libxkbcommon
      pkgs.libx11
      pkgs.libxcb
      pkgs.libxext
      pkgs.libxrender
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
