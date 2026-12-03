#!/bin/sh
# Anton install script
# curl -sSf https://raw.githubusercontent.com/mindsdb/anton/main/install.sh | sh && export PATH="$HOME/.local/bin:$PATH" && anton
# Pure POSIX sh, no sudo, idempotent.
# Pass --force to skip confirmation prompts.

set -e

CYAN='\033[36m'
GREEN='\033[32m'
RED='\033[31m'
YELLOW='\033[33m'
BOLD='\033[1m'
RESET='\033[0m'

LOCAL_BIN="$HOME/.local/bin"

FORCE=0
for arg in "$@"; do
    case "$arg" in
        --force|-f) FORCE=1 ;;
    esac
done

info()  { printf "%b\n" "$1"; }
warn()  { printf "${YELLOW}warning:${RESET} %s\n" "$1"; }
error() { printf "${RED}error:${RESET} %s\n" "$1" >&2; }

# Prompt for confirmation. Auto-yes when --force or non-interactive (piped).
confirm() {
    if [ "$FORCE" -eq 1 ]; then
        return 0
    fi
    if [ ! -t 0 ]; then
        # Non-interactive (piped install) — proceed without prompting
        return 0
    fi
    printf "%b" "  $1 [Y/n] "
    read -r REPLY
    case "$REPLY" in
        [nN]*) return 1 ;;
        *)     return 0 ;;
    esac
}

# ── 1. Branded logo ────────────────────────────────────────────────
info ""
info "${CYAN} ▄▀█ █▄ █ ▀█▀ █▀█ █▄ █${RESET}"
info "${CYAN} █▀█ █ ▀█  █  █▄█ █ ▀█${RESET}"
info "${CYAN} autonomous coworker${RESET}"
info ""

# ── 2. Check prerequisites ──────────────────────────────────────────
if ! command -v git >/dev/null 2>&1; then
    error "git is required but not found."
    info "  Install it with your package manager:"
    info "    macOS:  xcode-select --install"
    info "    Ubuntu: sudo apt install git"
    info "    Fedora: sudo dnf install git"
    exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
    error "curl is required but not found."
    info "  Install it with your package manager:"
    info "    Ubuntu: sudo apt install curl"
    info "    Fedora: sudo dnf install curl"
    exit 1
fi

# ── 3. Resolve latest release tag ─────────────────────────────────
info "  Fetching latest release..."
LATEST_TAG=$(curl -sSf "https://api.github.com/repos/mindsdb/anton/releases/latest" \
    | grep '"tag_name"' | head -1 \
    | sed 's/.*"tag_name": *"\([^"]*\)".*/\1/')
if [ -z "$LATEST_TAG" ]; then
    error "Could not determine a released version. Retry when GitHub is available."
    exit 1
fi
# Bind the code and its dependency contract to the same commit, including
# annotated tags. Never install a branch or resolve without the release lock.
RELEASE_COMMIT=$(git ls-remote https://github.com/mindsdb/anton.git \
    "refs/tags/${LATEST_TAG}" "refs/tags/${LATEST_TAG}^{}" | sort -k2 | tail -1 | cut -f1)
if ! printf '%s\n' "$RELEASE_COMMIT" | grep -Eq '^[0-9a-f]{40}$'; then
    error "Could not resolve the selected release commit."
    exit 1
fi
REPO_URL="git+https://github.com/mindsdb/anton.git@${RELEASE_COMMIT}"
RELEASE_CONTRACT=$(mktemp)
trap 'rm -f "$RELEASE_CONTRACT"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
curl -fsSL "https://raw.githubusercontent.com/mindsdb/anton/${RELEASE_COMMIT}/anton/release-requirements.txt" \
    -o "$RELEASE_CONTRACT"
test -s "$RELEASE_CONTRACT" || { error "The release dependency contract is empty."; exit 1; }

# ── 4. Find or install uv ──────────────────────────────────────────
NEED_UV=0

if command -v uv >/dev/null 2>&1; then
    info "  Found uv: $(command -v uv)"
elif [ -f "$HOME/.local/bin/uv" ]; then
    export PATH="$LOCAL_BIN:$PATH"
    info "  Found uv: $HOME/.local/bin/uv"
elif [ -f "$HOME/.cargo/bin/uv" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
    info "  Found uv: $HOME/.cargo/bin/uv"
else
    NEED_UV=1
fi

if [ "$NEED_UV" -eq 1 ]; then
    warn "uv is not installed. It is required to manage anton's isolated environment."
    info "  uv will be installed to ~/.local/bin via https://astral.sh/uv/install.sh"
    if confirm "Install uv?"; then
        info "  Installing uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
        # Source uv's env setup if available
        if [ -f "$HOME/.local/bin/env" ]; then
            . "$HOME/.local/bin/env"
        else
            export PATH="$LOCAL_BIN:$PATH"
        fi
        info "  Installed uv: $(command -v uv)"
    else
        error "uv is required. Install it manually: https://docs.astral.sh/uv/getting-started/installation/"
        exit 1
    fi
fi

# ── 5. Install anton via uv tool ───────────────────────────────────
# The Python anton runs on sits in a folder of anton's own, which only you
# can enter, as the auto-updater keeps it (anton/tool_environment.py,
# private_python_env). uv's shared interpreters folder, where your own
# `uv python install` keeps the interpreters your projects run on, keeps the
# modes your umask gave it, so another account may have changed one there.
case "${XDG_DATA_HOME:-}" in
    /*) UV_DATA="$XDG_DATA_HOME/uv" ;;
    *)  UV_DATA="$HOME/.local/share/uv" ;;
esac
ANTON_PYTHON="$UV_DATA/.anton-python"
# The Python version the release checks install the release's dependency
# contract on (.github/workflows/publish-staging.yml). uv downloads it into
# $ANTON_PYTHON, which holds no interpreter on a first install.
ANTON_PYTHON_VERSION=3.12

info ""
info "  This will install:"
info "    - ${BOLD}anton${RESET} (from ${REPO_URL})"
info "    - Into an isolated virtual environment managed by uv"
info "    - On a Python ${ANTON_PYTHON_VERSION} of its own, in ${ANTON_PYTHON}, which uv downloads if not present"
info ""

USER_ID=$(id -u)

# Whether $1, not followed, belongs to the account whose uid is $2.
owned_by() {
    [ -n "$(find "$1" -prune -user "$2" 2>/dev/null)" ]
}

# Take the group and other write permission off each folder of yours from
# your home folder down to $1, so no other account can move what it holds
# aside. A link ends the walk: it leads where you chose. A folder another
# account owns stops the install; one root owns keeps its mode.
close_folders_above() {
    case "$1" in
        "$HOME"/*) ;;
        *) return 0 ;;
    esac
    rest="${1#"$HOME"/}"
    at="$HOME"
    while [ -n "$rest" ]; do
        part="${rest%%/*}"
        if [ "$part" = "$rest" ]; then rest=""; else rest="${rest#*/}"; fi
        at="$at/$part"
        if [ -L "$at" ] || [ ! -d "$at" ]; then
            return 0
        fi
        if owned_by "$at" "$USER_ID"; then
            chmod go-w "$at"
        elif ! owned_by "$at" 0; then
            error "$at belongs to another account. Make it yours, then run the installer again."
            return 1
        fi
    done
}

# Refuse attached files or directories before either reusing the interpreter
# or letting uv write to it. Linux mountinfo also identifies bind mounts.
python_tree_on_one_mount() {
    if [ "$(uname -s)" = Linux ]; then
        [ -r /proc/self/mountinfo ] || return 1
        physical=$(cd -P "$ANTON_PYTHON" && pwd -P) || return 1
        ANTON_MOUNT_CHECK="$physical" LC_ALL=C awk '
            BEGIN {
                path = ENVIRON["ANTON_MOUNT_CHECK"]
                for (i = 1; i <= length(path); i++) {
                    c = substr(path, i, 1)
                    if (c == " ") c = "\\040"
                    else if (c == "\t") c = "\\011"
                    else if (c == "\n") c = "\\012"
                    else if (c == "\\") c = "\\134"
                    encoded = encoded c
                }
            }
            $5 == encoded || index($5, encoded "/") == 1 { attached = 1; exit }
            END { exit (!NR || attached) ? 1 : 0 }
        ' /proc/self/mountinfo
    else
        # macOS find reports each mount point itself and -xdev prevents descent.
        # Check every reported device, including the interpreter directory.
        expected=$(stat -f %d "$UV_DATA") || return 1
        devices=$(find "$ANTON_PYTHON" -xdev ! -type l -exec stat -f %d {} +) || return 1
        [ -n "$devices" ] && [ -z "$(printf '%s\n' "$devices" | grep -vx "$expected")" ]
    fi
}

# Whether the installer can vouch for $ANTON_PYTHON as anton made it: a
# folder of yours that no other account can enter, holding no entry that
# neither you nor root owns, and no file with a second name that your group
# or others could write.
python_dir_is_private() {
    # Anton records a previously refused interpreter here. Tightening its modes
    # cannot restore its original files; let uv install a fresh interpreter.
    [ ! -e "$ANTON_PYTHON/.anton-reinstall-required" ] && [ ! -L "$ANTON_PYTHON/.anton-reinstall-required" ] || return 1
    [ ! -L "$ANTON_PYTHON" ] && [ -d "$ANTON_PYTHON" ] && owned_by "$ANTON_PYTHON" "$USER_ID" && python_tree_on_one_mount \
        && [ -z "$(find "$ANTON_PYTHON" -prune \( -perm -040 -o -perm -020 -o -perm -010 -o -perm -004 -o -perm -002 -o -perm -001 \) 2>/dev/null)" ] \
        && [ -z "$(find "$ANTON_PYTHON" -xdev ! -user "$USER_ID" ! -user 0 2>/dev/null | head -n 1)" ] \
        && [ -z "$(find "$ANTON_PYTHON" -xdev -type f -links +1 \( -perm -020 -o -perm -002 \) 2>/dev/null | head -n 1)" ]
}

# Use only a rename syscall. Generic mv may copy and unlink a source across
# filesystems; neither a mounted directory nor any of its contents may be copied or removed.
quarantine_private_python() {
    previous=$(mktemp -d "$UV_DATA/.anton-python-repair.XXXXXXXX") || {
        error "Could not make a private repair folder beside $ANTON_PYTHON."
        return 1
    }
    if [ -x /usr/bin/perl ]; then
        PERL5OPT= PERL5LIB= /usr/bin/perl -e 'rename($ARGV[0], $ARGV[1]) or die "$!\n"' -- "$ANTON_PYTHON" "$previous/python" && moved=1 || moved=0
    elif [ -x /usr/bin/python3 ]; then
        /usr/bin/python3 -I -S -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$ANTON_PYTHON" "$previous/python" && moved=1 || moved=0
    else
        # GNU mv supports disabling its copy fallback. An older mv rejects
        # the option and leaves the existing directory in place.
        command -p mv --no-copy -- "$ANTON_PYTHON" "$previous/python" && moved=1 || moved=0
    fi
    if [ "$moved" -eq 1 ]; then
        warn "The previously refused Python is retained at $previous/python. Detach any mounted data before removing it."
        return 0
    fi
    rmdir "$previous" 2>/dev/null || true
    error "Could not safely move $ANTON_PYTHON. Detach any mounted data and move that directory aside, then run the installer again."
    return 1
}

# Make $ANTON_PYTHON a folder only you can enter. The folders above it are
# made under your umask and closed first, so no other account can put
# another folder at its name. What holds its name and can't be vouched for
# (python_dir_is_private) is preserved separately and uv downloads the interpreter again.
make_private_python_dir() {
    mkdir -p "$UV_DATA"
    close_folders_above "$UV_DATA" || return 1
    if { [ -L "$ANTON_PYTHON" ] || [ -e "$ANTON_PYTHON" ]; } && ! python_dir_is_private; then
        quarantine_private_python || return 1
    fi
    (umask 077 && mkdir -p "$ANTON_PYTHON")
    if ! python_dir_is_private; then
        error "$ANTON_PYTHON is not a folder only you can enter. Remove it, then run the installer again."
        return 1
    fi
}

if confirm "Proceed with installation?"; then
    info "  Installing anton into an isolated venv..."
    make_private_python_dir || exit 1
    # Under umask 077 what uv writes is the user's alone, even where the
    # shell's umask lets the group write anton's files. --no-cache: on Linux
    # uv links each file it installs to its copy in its cache, and the cache
    # the user's own uv projects share keeps the modes their umask gave it,
    # so another account may have changed a file there. UV_PYTHON_PREFERENCE
    # keeps uv from every interpreter outside $ANTON_PYTHON, and it downloads
    # one there when it holds none; UV_PYTHON_INSTALL_BIN=0 leaves
    # ~/.local/bin as it is.
    (umask 077 && UV_PYTHON_INSTALL_DIR="$ANTON_PYTHON" UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_INSTALL_BIN=0 \
        uv tool install "$REPO_URL" --force --constraints "$RELEASE_CONTRACT" --no-cache --python "$ANTON_PYTHON_VERSION")
    info "  Installed anton"
else
    info "  Installation cancelled."
    exit 0
fi

# ── 6. Verify the venv was created ─────────────────────────────────
UV_TOOL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/uv/tools/anton"
if [ -d "$UV_TOOL_DIR" ]; then
    info "  Venv: ${UV_TOOL_DIR}"
else
    warn "Could not verify anton's virtual environment."
    info "  Expected at: ${UV_TOOL_DIR}"
    info "  Anton may still work — uv manages the environment internally."
fi

# ── 7. Ensure ~/.local/bin is in PATH ──────────────────────────────
ensure_path() {
    # Check if ~/.local/bin is already in PATH
    case ":$PATH:" in
        *":$LOCAL_BIN:"*) return ;;
    esac

    # Detect shell config file
    SHELL_NAME="$(basename "$SHELL" 2>/dev/null || echo "sh")"
    case "$SHELL_NAME" in
        zsh)  SHELL_RC="$HOME/.zshrc" ;;
        bash)
            if [ -f "$HOME/.bash_profile" ]; then
                SHELL_RC="$HOME/.bash_profile"
            else
                SHELL_RC="$HOME/.bashrc"
            fi
            ;;
        fish) SHELL_RC="$HOME/.config/fish/config.fish" ;;
        *)    SHELL_RC="$HOME/.profile" ;;
    esac

    # Only append if not already present
    if [ -f "$SHELL_RC" ] && grep -qF '.local/bin' "$SHELL_RC" 2>/dev/null; then
        return
    fi

    if [ "$SHELL_NAME" = "fish" ]; then
        mkdir -p "$(dirname "$SHELL_RC")"
        printf '\n# Added by anton installer\nfish_add_path %s\n' "$LOCAL_BIN" >> "$SHELL_RC"
    else
        printf '\n# Added by anton installer\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$SHELL_RC"
    fi
    info "  Updated ${SHELL_RC}"
}

ensure_path

# ── 8. Scratchpad health check ────────────────────────────────────
# Verify that uv can create a venv — this is what the scratchpad uses at runtime.
# Catches broken Python symlinks, missing venv module, etc. before the user hits it.
info ""
info "  Running scratchpad health check..."
HEALTH_DIR=$(mktemp -d "${TMPDIR:-/tmp}/anton_healthcheck_XXXXXX")
if uv venv "$HEALTH_DIR/venv" --system-site-packages --seed --quiet 2>/dev/null; then
    HEALTH_PYTHON="$HEALTH_DIR/venv/bin/python"
    if [ -f "$HEALTH_PYTHON" ] && "$HEALTH_PYTHON" -c "print('ok')" >/dev/null 2>&1; then
        info "  ${GREEN}✓${RESET} Scratchpad environment OK"
    else
        warn "uv created a venv but the Python binary is broken."
        info "  This usually means a Homebrew Python upgrade left stale symlinks."
        info "  Fix with: ${BOLD}brew reinstall python${RESET}"
    fi
else
    warn "uv venv creation failed. The scratchpad may not work."
    info "  Try: ${BOLD}uv python install 3.12${RESET}"
    info "  Or:  ${BOLD}brew reinstall python${RESET}"
fi
rm -rf "$HEALTH_DIR" 2>/dev/null

# ── 9. Success message ──────────────────────────────────────────────
info ""
info "${GREEN}  ✓ anton installed successfully!${RESET}"
info ""
info "  Upgrade:    run this installer again to use the next release's dependency contract"
info "  Uninstall:  uv tool uninstall anton"
info ""
info "  Config: ~/.anton/.env"
info ""
