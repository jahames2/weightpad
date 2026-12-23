#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
#
# Starts WeightPad. The first run sets up a private Python environment in .venv; later runs start
# straight away. Whatever state .venv is in (missing, half installed, moved, made by a Python that
# has since been upgraded), this script repairs it. `./run.sh --help` lists the options.
#
# Always "python -m pip", never .venv/bin/pip: scripts in .venv/bin stop working when the folder moves.
set -u

export WEIGHTPAD_STARTED_IN=$PWD   # for the names of files that are typed after ./run.sh
script=$0
while [ -L "$script" ]; do   # started through a link; older Macs have no "readlink -f"
  link=$(readlink -- "$script")
  case $link in /*) script=$link ;; *) script=$(dirname -- "$script")/$link ;; esac
done
here=$(cd -- "$(dirname -- "$script")" && pwd -P) && cd -- "$here" || exit 1
mac=
[ "${OSTYPE#darwin}" = "$OSTYPE" ] || mac=yes
venv_python=.venv/bin/python
unfinished=.venv/.weightpad-unfinished   # exists while .venv is being changed; left behind = interrupted
installed=.venv/.weightpad-installed     # fingerprint of the package lists that were installed
min_python="3.11"

# ------------------------------------------------------------------ messages
# Started from the app menu there is no terminal to read, so say it as a notification too.
notify() {
  if [ ! -t 2 ] && command -v notify-send >/dev/null; then
    notify-send --app-name=WeightPad WeightPad "$1" 2>/dev/null || true
  fi
}
say() { printf '%s\n' "$*" >&2; }
fail() {
  printf '\n%s\n' "$1" >&2
  shift
  [ $# -eq 0 ] || printf '%s\n' "$@" >&2
  notify "WeightPad couldn't start. Open a terminal in $here and run ./run.sh to see why."
  exit 1
}

show_help() {
  cat <<'HELP'
WeightPad: open a small AI model, edit its numbers and chat with the result.

  ./run.sh                    start WeightPad (the first time, install what it needs)
  ./run.sh --install-desktop  add WeightPad to your app menu (only for you, no admin rights)
  ./run.sh --remove-desktop   remove it from your app menu again
  ./run.sh check --help       ask a model your own questions, without the window
  ./run.sh health --help      look for broken numbers in a model, without the window
  ./run.sh --help             show this help

Anything else you type after ./run.sh is passed on to the app.

The first run downloads about 350 MB and uses about 1.4 GB of disk space, all inside this
folder's .venv. To uninstall: run ./run.sh --remove-desktop, then delete this folder.
HELP
}

# -------------------------------------------------------------------- Python
new_enough() {
  "$1" -c "import sys; sys.exit(sys.version_info < tuple(map(int, '$min_python'.split('.'))))" 2>/dev/null
}

# A Mac's own python3 is too old, or only a stand-in that offers to install Apple's developer tools.
apples_own() { [ -n "$mac" ] && [ "$(command -v "$1")" = /usr/bin/python3 ]; }

# the command that installs system packages here: package_command APT DNF PACMAN
package_command() {
  if command -v apt-get >/dev/null; then echo "sudo apt install $1"
  elif command -v dnf >/dev/null; then echo "sudo dnf install $2"
  elif command -v pacman >/dev/null; then echo "sudo pacman -S $3"
  elif [ -n "$mac" ] && command -v brew >/dev/null; then echo "brew install python@3.13"
  fi
}

# Sets $python to a Python that can run WeightPad and make a virtual environment.
find_python() {
  local p version command intel='' other="your system's package manager (the package is usually called"
  python=
  for p in python3 python3.14 python3.13 python3.12 python3.11; do
    command -v "$p" >/dev/null && ! apples_own "$p" && new_enough "$p" || continue
    if [ -n "$mac" ] && [ "$("$p" -c 'import platform; print(platform.machine())')" != arm64 ]; then
      intel=yes   # brought along from an older Mac; there is no PyTorch for it
      continue
    fi
    python=$p
    break
  done
  if [ -z "$python" ]; then
    [ -z "$intel" ] || fail "The Python on this Mac is made for Macs with an Intel chip, and WeightPad needs one for Apple chips." \
      "Get it from https://www.python.org/downloads/ and install it, then start WeightPad again."
    version=
    apples_own python3 || version=$(python3 -c 'import platform; print(platform.python_version())' 2>/dev/null)
    command=$(package_command "python3.11 python3.11-venv" "python3.12" "python")
    [ -z "$mac" ] || [ -n "$command" ] || fail \
      "WeightPad needs Python $min_python or newer${version:+, and this Mac has Python $version}." \
      "Get it from https://www.python.org/downloads/ and install it, then start WeightPad again."
    [ -z "$mac" ] || fail "WeightPad needs Python $min_python or newer${version:+, and this Mac has Python $version}." \
      "Install it with:" "" "    $command" "" "then start WeightPad again."
    fail "WeightPad needs Python $min_python or newer${version:+, and this computer has Python $version}." \
      "Install it with:" "" "    ${command:-$other python3)}" "" \
      "then run ./run.sh again. If that package can't be found, your Linux version is too old for it;" \
      "https://www.python.org/downloads/ has other ways to get Python."
  fi
  if ! "$python" -c 'import venv, ensurepip' 2>/dev/null; then
    version=$("$python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    command=$(package_command "python$version-venv" "python$version" "python")
    fail "Python's \"venv\" part is missing. WeightPad needs it to keep its packages in its own folder." \
      "Install it with:" "" "    ${command:-$other python3-venv)}" "" \
      "then run ./run.sh again."
  fi
}

# --------------------------------------------------------------- installation
wanted_fingerprint() { cat requirements.txt constraints.txt | cksum; }

# Quick look (no heavy imports) at whether everything is in place.
ready() {
  [ ! -e "$unfinished" ] && [ -f "$installed" ] && [ "$(cat "$installed")" = "$(wanted_fingerprint)" ] &&
    new_enough "$venv_python" && "$venv_python" -c '
import sys
from importlib.util import find_spec
names = "torch", "transformers", "accelerate", "huggingface_hub", "gguf", "numpy", "PySide6"
sys.exit(not all(find_spec(n) for n in names))' 2>/dev/null
}

venv_usable() {
  [ ! -e "$unfinished" ] && new_enough "$venv_python" && "$venv_python" -m pip --version >/dev/null 2>&1
}

pip_install() {
  # PIP_USER: a "user = true" in someone's pip settings makes every install in a venv fail
  PIP_USER=0 "$venv_python" -m pip install --disable-pip-version-check --no-input "$@"
}

# install_packages [pip options]: torch from the CPU-only index, then everything else from PyPI.
# For a Mac there is only one build of torch, and that one is on PyPI.
install_packages() {
  local torch
  if [ -n "$mac" ]; then pip_install -r requirements.txt "$@"; return; fi
  # --no-deps: the small packages torch needs come from PyPI in the second step
  pip_install "$(grep '^torch' requirements.txt)" --no-deps --index-url https://download.pytorch.org/whl/cpu "$@" ||
    return 1
  # Naming the exact build (2.x.y+cpu) keeps pip from ever swapping it for PyPI's CUDA build.
  torch=$("$venv_python" -c 'from importlib.metadata import version; print(version("torch"))') || return 1
  pip_install -r requirements.txt "torch==$torch" "$@"
}

# Whether another setup holds the lock on open file 9. If not, this one has it until 9 is closed.
# Macs have no "flock" command, but they do have a Perl that can take the same kind of lock.
locked() {
  if command -v flock >/dev/null; then ! flock -n 9; return; fi
  command -v perl >/dev/null || return 1
  perl -MFcntl=:flock -e 'open(F, "<&=", 9) or exit 0; exit(flock(F, LOCK_EX | LOCK_NB) ? 0 : 75)' 2>/dev/null
  [ $? = 75 ]
}

setup() {
  # Two windows installing at once would break each other's work.
  exec 9<run.sh
  if locked; then
    fail "WeightPad is already being set up in another window. Wait for it to finish, then start WeightPad again."
  fi
  if ready; then exec 9<&-; return; fi   # it finished while we were looking

  if [ -n "$mac" ] && [ "$(uname -m)" = x86_64 ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != 1 ]; then
    fail "WeightPad needs a Mac with an Apple chip (M1 or newer)." \
      "PyTorch, which it is built on, no longer comes in a version for Macs with an Intel chip."
  fi
  [ -w . ] || fail "WeightPad can't write to its own folder, $here." \
    "Move the folder somewhere inside your home folder and run ./run.sh there."
  trap 'printf "\nSetup was stopped. Run ./run.sh again to finish it.\n" >&2; exit 130' INT TERM HUP

  if ! venv_usable; then
    find_python
    if [ -d .venv ]; then
      say "Rebuilding WeightPad's Python environment (it was unfinished, or Python has changed since)."
    else
      say "Setting up WeightPad. This happens once and usually takes a few minutes."
    fi
    say "It downloads about 350 MB of Python packages (mostly PyTorch and Qt) and uses about 1.4 GB of disk space."
    notify "Setting up WeightPad. This can take several minutes; it opens when it's done."
    # Like "venv --clear", except that the unfinished mark is in place the whole time.
    { mkdir -p .venv && touch "$unfinished" &&
      find .venv/ -mindepth 1 -maxdepth 1 ! -name "${unfinished##*/}" -exec rm -rf -- {} + &&
      "$python" -m venv .venv; } ||
      fail "The Python environment couldn't be created in $here/.venv." \
        "The message above says why. When it's fixed, run ./run.sh again."
  else
    say "Installing the packages this version of WeightPad needs."
    notify "Updating WeightPad's packages. It opens when that's done."
  fi

  touch "$unfinished"
  # twice, because a short network failure shouldn't end in versions nobody has tested
  if ! install_packages -c constraints.txt &&
    ! { say "" "That didn't work. Trying once more."; install_packages -c constraints.txt; }; then
    say "" "The tested package versions couldn't all be installed. Trying the newest ones that fit this computer."
    if ! install_packages; then
      rm -f "$unfinished"   # pip stopped by itself, so what is there is sound and needn't be downloaded again
      fail "The packages couldn't be installed. The lines starting with ERROR above say why." \
        "Most often it's one of these:" \
        "  - no internet connection: check it and run ./run.sh again; it carries on where it stopped" \
        "  - a full disk: about 2 GB should be free in $here"
    fi
  fi
  wanted_fingerprint >"$installed"
  rm -f "$unfinished" .venv/.requirements-installed   # the second is from WeightPad 0.1
  trap - INT TERM HUP
  exec 9<&-
  ready || fail "The packages were installed, but some still can't be found." \
    "Delete the folder $here/.venv and run ./run.sh again."
  say "WeightPad is ready."
}

# ------------------------------------------------------------------ app menu
data_home=${XDG_DATA_HOME:-$HOME/.local/share}
menu_file=$data_home/applications/weightpad.desktop
made_by="# Added by WeightPad: "   # followed by the path of the run.sh that made the entry

# The path as a quoted argument for a desktop file's Exec line (freedesktop.org Desktop Entry
# specification): \ " ` $ get a backslash, then every backslash is doubled, then % is doubled.
exec_quoted() {
  local p=$1 bs='\'
  p=${p//"$bs"/"$bs$bs"}
  p=${p//'"'/"$bs"'"'}
  p=${p//'`'/"$bs"'`'}
  p=${p//'$'/"$bs"'$'}
  p=${p//"$bs"/"$bs$bs"}
  p=${p//'%'/'%%'}
  printf '"%s"' "$p"
}

refresh_menu() {
  if command -v update-desktop-database >/dev/null; then
    update-desktop-database "$data_home/applications" 2>/dev/null
  fi
  if command -v gtk-update-icon-cache >/dev/null && [ -f "$data_home/icons/hicolor/index.theme" ]; then
    gtk-update-icon-cache -q -t "$data_home/icons/hicolor" 2>/dev/null
  fi
  return 0
}

write_menu_entry() {
  mkdir -p "$data_home/applications" "$data_home/icons" &&
    cp -R packaging/icons/hicolor "$data_home/icons/" &&
    { printf '%s%s\n' "$made_by" "$here/run.sh"
      grep -v '^Exec=' packaging/weightpad.desktop
      printf 'Exec=%s\n' "$(exec_quoted "$here/run.sh")"
    } >"$menu_file.new" && mv -f -- "$menu_file.new" "$menu_file" && refresh_menu
}

install_desktop() {
  [ -z "$mac" ] || fail "This makes an entry for a Linux app menu." \
    "On a Mac, double-click WeightPad.command. You can keep it in the Dock, on the right side."
  case $here in *$'\n'*) fail "This folder's name contains a line break, which app menus can't handle. Rename it first." ;; esac
  write_menu_entry || fail "The menu entry couldn't be written to $data_home."
  say "WeightPad is now in your app menu. If you don't see it yet, log out and back in." \
    "To remove it: ./run.sh --remove-desktop"
}

remove_desktop() {
  local f found=
  [ ! -e "$menu_file" ] || found=yes
  rm -f -- "$menu_file" || fail "$menu_file couldn't be removed."
  while IFS= read -r f; do
    rm -f -- "$data_home/icons/hicolor/$f"
  done < <(cd packaging/icons/hicolor && find . -type f)
  refresh_menu
  if [ -n "$found" ]; then say "WeightPad was removed from your app menu."
  else say "WeightPad wasn't in your app menu."; fi
}

# The entry holds this folder's full path, so moving the folder breaks it: point it here again.
repair_menu_entry() {
  local old
  [ -f "$menu_file" ] || return 0
  old=$(sed -n "s/^$made_by//p" "$menu_file")
  if [ -n "$old" ] && [ "$old" != "$here/run.sh" ] && [ ! -e "$old" ]; then
    write_menu_entry && say "The WeightPad folder has moved, so its app menu entry was updated."
  fi
}

# ---------------------------------------------------------------------- main
case ${1-} in
  -h | --help) show_help; exit ;;
  --remove-desktop) remove_desktop; exit ;;
esac
if [ "${1-}" = mcp ] && ! ready; then   # an agent app starts this unseen: never download anything there
  say "WeightPad isn't set up yet. Run $here/run.sh once, then start the agent app again."
  exit 1
fi
ready || setup
if [ "${1-}" = --install-desktop ]; then
  install_desktop
  exit
fi
repair_menu_entry
exec "$venv_python" -m weightpad "$@"
