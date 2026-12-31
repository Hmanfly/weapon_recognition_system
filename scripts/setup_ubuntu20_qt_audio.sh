#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CONDA_PREFIX:-}" || "${CONDA_DEFAULT_ENV:-}" != weapon ]]; then
    echo '请先激活 weapon Conda 环境。' >&2
    exit 2
fi

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
package_dir="$project/logs/setup/qt-ubuntu"
mkdir -p "$package_dir"
cd "$package_dir"
if ! compgen -G 'libpulse0_*.deb' >/dev/null; then
    apt-get download libpulse0 libsndfile1 libasyncns0 libvorbisenc2 libflac8 libogg0
fi
mkdir -p extracted
for package in ./*.deb; do
    dpkg-deb -x "$package" extracted
done

libs="$CONDA_PREFIX/lib/weapon-qt-audio"
mkdir -p "$libs" "$CONDA_PREFIX/etc/conda/activate.d" "$CONDA_PREFIX/etc/conda/deactivate.d"
cp -a extracted/usr/lib/x86_64-linux-gnu/. "$libs/"

cat > "$CONDA_PREFIX/etc/conda/activate.d/weapon-qt-audio.sh" <<'ACTIVATE'
if [ -z "${WEAPON_QT_AUDIO_ACTIVE:-}" ]; then
    export WEAPON_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    export WEAPON_QT_AUDIO_ACTIVE=1
    weapon_qt_lib="$CONDA_PREFIX/lib/weapon-qt-audio"
    export LD_LIBRARY_PATH="$weapon_qt_lib:$weapon_qt_lib/pulseaudio${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset weapon_qt_lib
fi
ACTIVATE

cat > "$CONDA_PREFIX/etc/conda/deactivate.d/weapon-qt-audio.sh" <<'DEACTIVATE'
if [ -n "${WEAPON_QT_AUDIO_ACTIVE:-}" ]; then
    if [ -n "${WEAPON_OLD_LD_LIBRARY_PATH:-}" ]; then
        export LD_LIBRARY_PATH="$WEAPON_OLD_LD_LIBRARY_PATH"
    else
        unset LD_LIBRARY_PATH
    fi
    unset WEAPON_QT_AUDIO_ACTIVE WEAPON_OLD_LD_LIBRARY_PATH
fi
DEACTIVATE

LD_LIBRARY_PATH="$libs:$libs/pulseaudio${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    python -c 'from PySide6.QtMultimedia import QMediaPlayer; print("QtMultimedia import OK")'
