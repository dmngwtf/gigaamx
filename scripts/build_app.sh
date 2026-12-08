#!/usr/bin/env bash
# Сборка dist/gigaamx.app (и dist/gigaamx-<версия>-arm64.dmg с флагом --dmg).
# Внутри .app: переносимый CPython (uv, python-build-standalone 3.12) с проектом и зависимостями
# и маленький Swift-лаунчер с WKWebView. Подпись ad-hoc.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"

WANT_DMG=0
for arg in "$@"; do
  case "$arg" in
    --dmg) WANT_DMG=1 ;;
    -h|--help) echo "Использование: scripts/build_app.sh [--dmg]"; exit 0 ;;
    *) echo "Неизвестный аргумент: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }
die() { echo "Ошибка: $*" >&2; exit 1; }
size_of() { du -sh "$1" | awk '{print $1}'; }

START=$SECONDS
APP="$ROOT/dist/gigaamx.app"
BUILD="$ROOT/build/app"
CONTENTS="$APP/Contents"
PYROOT="$CONTENTS/Resources/python"

step "1/12 Проверка окружения"
[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || die "нужен macOS на Apple Silicon (arm64)"
tools=(uv realpath codesign iconutil sips ditto plutil)
[[ $WANT_DMG -eq 1 ]] && tools+=(hdiutil)
for tool in "${tools[@]}"; do
  command -v "$tool" >/dev/null || die "не найдено: $tool"
done
xcrun --find swiftc >/dev/null 2>&1 || die "не найден swiftc (xcode-select --install)"

step "2/12 Версия"
VERSION="$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml | head -n1)"
[[ -n "$VERSION" ]] || die "не удалось прочитать версию из pyproject.toml"
echo "gigaamx $VERSION"

rm -rf "$APP" "$BUILD"
mkdir -p "$CONTENTS/MacOS" "$CONTENTS/Resources" "$BUILD"

step "3/12 Переносимый Python 3.12"
uv python install 3.12
PY_FOUND="$(uv python find --managed-python 3.12)"
PY_REAL="$(realpath "$PY_FOUND")"
PY_SRC="$(dirname "$(dirname "$PY_REAL")")"
[[ -d "$PY_SRC/bin" && -d "$PY_SRC/lib" ]] || die "неожиданная структура Python: $PY_SRC"
echo "источник: $PY_SRC"
ditto "$PY_SRC" "$PYROOT"
PY="$PYROOT/bin/python3.12"
"$PY" -c 'import sys; print("python", sys.version.split()[0], "из", sys.prefix)' \
  || die "скопированный интерпретатор не запускается"

step "4/12 Колесо проекта и список зависимостей"
uv build --wheel --out-dir "$BUILD/wheel"
uv export --frozen --no-dev --no-emit-project --no-hashes --format requirements.txt -o "$BUILD/requirements.txt"
WHEEL="$(ls "$BUILD"/wheel/*.whl | head -n1)"
[[ -f "$WHEEL" ]] || die "колесо не собралось"

step "5/12 Установка зависимостей и проекта в бандл"
MACOSX_DEPLOYMENT_TARGET=14.0 uv pip install --python "$PY" --python-platform aarch64-apple-darwin --break-system-packages --link-mode copy -r "$BUILD/requirements.txt"
MACOSX_DEPLOYMENT_TARGET=14.0 uv pip install --python "$PY" --python-platform aarch64-apple-darwin --break-system-packages --link-mode copy --no-deps "$WHEEL"
# колёса mlx должны быть под macOS 14, иначе приложение пойдёт только на системе сборки
MLX_WHEEL="$(ls -d "$PYROOT"/lib/python3.12/site-packages/mlx-*.dist-info 2>/dev/null | head -n1)/WHEEL"
grep -q 'macosx_14_0_arm64' "$MLX_WHEEL" 2>/dev/null \
  || die "mlx установлен не под macosx_14_0_arm64 ($(grep -h '^Tag' "$MLX_WHEEL" 2>/dev/null | tr '\n' ' '))"
echo "mlx: $(grep -h '^Tag' "$MLX_WHEEL" | tr '\n' ' ')"
# скрипты точек входа с путями сборки в shebang в бандле не нужны
for f in "$PYROOT"/bin/*; do
  if [[ -f "$f" && ! -L "$f" ]] && head -c 2 "$f" | grep -q '^#!' && head -n1 "$f" | grep -q "$APP"; then
    rm -f "$f"
  fi
done

step "6/12 Облегчение бандла"
BEFORE="$(size_of "$PYROOT")"
LIBDIR="$(echo "$PYROOT"/lib/python3.12)"
rm -rf "$LIBDIR/test" "$LIBDIR/idlelib" "$LIBDIR/tkinter" "$LIBDIR/turtledemo" \
       "$PYROOT/include" "$PYROOT/share"
echo "Python: $BEFORE -> $(size_of "$PYROOT")"

step "7/12 Предкомпиляция .pyc"
"$PY" -m compileall -q -j 0 "$PYROOT/lib" || true

step "8/12 Лаунчер (Swift)"
xcrun swiftc -O -target arm64-apple-macos14.0 macos/Launcher.swift -o "$CONTENTS/MacOS/gigaamx"

step "9/12 Info.plist"
sed "s/__VERSION__/$VERSION/g" macos/Info.plist > "$CONTENTS/Info.plist"
plutil -lint "$CONTENTS/Info.plist"

step "10/12 Иконка"
swift macos/make_icon.swift "$BUILD/icon_1024.png"
ICONSET="$BUILD/AppIcon.iconset"
mkdir -p "$ICONSET"
for base in 16 32 128 256 512; do
  sips -z "$base" "$base" "$BUILD/icon_1024.png" --out "$ICONSET/icon_${base}x${base}.png" >/dev/null
  sips -z $((base * 2)) $((base * 2)) "$BUILD/icon_1024.png" --out "$ICONSET/icon_${base}x${base}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$CONTENTS/Resources/AppIcon.icns"

step "11/12 Подпись (ad-hoc)"
# сначала каждый Mach-O внутри Python, затем весь бандл
find "$PYROOT" -type f \( -name '*.so' -o -name '*.dylib' -o -path '*/bin/python3.12' \) -print0 \
  | xargs -0 -n 50 -P 8 codesign --force --sign - 2>&1 | { grep -v 'replacing existing signature' || true; }
codesign --force --deep --sign - "$APP" 2>&1 | { grep -v 'replacing existing signature' || true; }
codesign --verify --deep --strict "$APP"
echo "подпись проверена"

if [[ $WANT_DMG -eq 1 ]]; then
  step "12/12 DMG"
  DMG="$ROOT/dist/gigaamx-$VERSION-arm64.dmg"
  STAGE="$BUILD/dmg"
  rm -rf "$STAGE" "$DMG"
  mkdir -p "$STAGE"
  ditto "$APP" "$STAGE/gigaamx.app"
  ln -s /Applications "$STAGE/Applications"
  hdiutil create -volname gigaamx -srcfolder "$STAGE" -ov -format UDZO "$DMG" >/dev/null
  echo "$DMG ($(size_of "$DMG"))"
  shasum -a 256 "$DMG"
else
  step "12/12 DMG пропущен (флаг --dmg)"
fi

step "Готово за $((SECONDS - START)) с"
echo "$APP ($(size_of "$APP"))"
[[ $WANT_DMG -eq 1 ]] && echo "$DMG ($(size_of "$DMG"))"
exit 0
