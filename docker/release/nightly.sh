#!/usr/bin/env bash
# One try at making the pre-release `nightly` hold the files of dist/ and notes.md at GITHUB_SHA; nightly.yml repeats it, and each try goes on from what the release holds (docs/RELEASE.md, The nightly channel).
set -euo pipefail
repo=$GITHUB_REPOSITORY

# A line per file of the release: its address, state, size, digest and name.
held() { gh release view nightly --repo "$repo" --json assets --jq '.assets[] | "\(.apiUrl) \(.state) \(.size) \(.digest) \(.name)"'; }

# The address of the file NAME in $now; with FILE, only when it is uploaded with FILE's size and sha256.
find_held() {
    local want=""
    if [ -n "${2:-}" ]; then want="uploaded $(stat -c %s "$2") sha256:$(sha256sum < "$2" | cut -d ' ' -f 1)"; fi
    awk -v name="$1" -v want="$want" '$5 == name && (want == "" || $2 " " $3 " " $4 == want) { print $1 }' <<< "$now"
}

refuse() { echo "::error::the release does not hold $1 as built" >&2; exit 1; }

exists=1
if ! now=$(held 2>&1); then
    if [ "$now" != "release not found" ]; then echo "$now" >&2; exit 1; fi
    exists=""
fi

# The new files go up beside the old ones as next-NAME, so an upload that fails leaves the release as it was.
if [ -n "$exists" ]; then
    mkdir -p next
    for file in dist/*; do
        name=${file##*/}
        if [ -n "$(find_held "$name" "$file")$(find_held "next-$name" "$file")" ]; then continue; fi
        ln -f "$file" "next/next-$name"
        gh release upload nightly --repo "$repo" --clobber "next/next-$name"
        now=$(held)
        if [ -z "$(find_held "next-$name" "$file")" ]; then refuse "next-$name"; fi
    done
fi

# The tag moves to this commit and the release keeps its id, so no new release is announced; it stays a pre-release and is never marked latest.
if gh api "repos/$repo/git/ref/tags/nightly" > /dev/null 2>&1; then
    gh api -X PATCH "repos/$repo/git/refs/tags/nightly" -f sha="$GITHUB_SHA" -F force=true > /dev/null
else
    gh api -X POST "repos/$repo/git/refs" -f ref=refs/tags/nightly -f sha="$GITHUB_SHA" > /dev/null
fi
if [ -n "$exists" ]; then
    gh release edit nightly --repo "$repo" --draft=false --prerelease --latest=false --title "llmx nightly" --notes-file notes.md
else
    gh release create nightly --repo "$repo" --prerelease --latest=false --verify-tag --title "llmx nightly" --notes-file notes.md dist/*
fi

# Each new file takes its name once the old one is renamed to old-NAME, so no file is deleted before a rename has worked; what dist/ does not have goes last.
now=$(held)
for file in dist/*; do
    name=${file##*/}
    if [ -n "$(find_held "$name" "$file")" ]; then continue; fi
    new=$(find_held "next-$name" "$file")
    if [ -z "$new" ]; then refuse "$name"; fi
    old=$(find_held "$name")
    if [ -n "$old" ]; then
        if [ -n "$(find_held "old-$name")" ]; then gh release delete-asset nightly "old-$name" --repo "$repo" --yes; fi
        gh api -X PATCH "$old" -f name="old-$name" > /dev/null
    fi
    gh api -X PATCH "$new" -f name="$name" > /dev/null
done
now=$(held)
while read -r _ _ _ _ name; do
    if [ ! -e "dist/$name" ]; then gh release delete-asset nightly "$name" --repo "$repo" --yes; fi
done <<< "$now"

now=$(held)
for file in dist/*; do
    if [ -z "$(find_held "${file##*/}" "$file")" ]; then refuse "${file##*/}"; fi
done
