#!/usr/bin/env bash
# Builds the guide and the standard library reference and pushes them to the `gh-pages` branch, which GitHub
# Pages serves (repository Settings > Pages > Source: "Deploy from a branch", `gh-pages`, `/`).
#
#   tools/publish-docs.sh              build and push
#   tools/publish-docs.sh --no-push    build only, and say where the site is
#
# The branch holds only generated files, so each publish replaces it.
set -euo pipefail

push=1
case "${1-}" in
    "") ;;
    --no-push) push=0 ;;
    *) echo "usage: $0 [--no-push]" >&2; exit 2 ;;
esac

root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$root"
remote="$(git remote get-url origin)"
commit="$(git rev-parse --short HEAD)"
[ -z "$(git status --porcelain)" ] || echo "note: publishing with uncommitted changes" >&2

site="$(mktemp -d "${TMPDIR:-/tmp}/dark-docs.XXXXXX")"
cargo build --locked -p dark-lang-cli
"${CARGO_TARGET_DIR:-$root/target}/debug/dark" doc --std --no-open --doc-out "$site"
[ -f "$site/index.html" ] || { echo "no index.html was written to $site" >&2; exit 1; }
# GitHub would otherwise run the files through Jekyll
touch "$site/.nojekyll"

if [ "$push" = 0 ]; then
    echo "site written to $site"
    exit 0
fi

git -C "$site" init -q -b gh-pages
git -C "$site" add -A
git -C "$site" -c user.name="$(git config user.name)" -c user.email="$(git config user.email)" \
    commit -q -m "docs: built from $commit"
git -C "$site" push --force "$remote" gh-pages
rm -rf "$site"
echo "pushed to gh-pages"
