#!/usr/bin/env bash
# Install the AU-Join jar (Xu & Lu, VLDB 2019; MIT) for semjoin's "aujoin" method.
#
# Result: $SEMJOIN_HOME/aujoin/au-join.jar + lib/*.jar + VERSION   (SEMJOIN_HOME defaults to ~/.cache/semjoin;
# on torch scripts/torch/env.sh sets it to $SCRATCH/semjoin/home). Jars are never committed (.gitignore ignores *.jar).
#
# Usage:
#   scripts/setup/aujoin.sh                  # clone github.com/HY-UDBMS/AU-Join at a pinned commit, build with Maven
#   scripts/setup/aujoin.sh --src DIR        # build from an existing local checkout instead of cloning
#   scripts/setup/aujoin.sh --from DIR       # copy a ready build: DIR holds au-join*.jar and lib/*.jar
#                                            #   (e.g. a Maven target/ folder, or a copy made on another machine)
# Options: --ref SHA (commit to build, default pinned below), --dest DIR (default $SEMJOIN_HOME/aujoin),
#          --no-test (skip the smoke test).
# Environment:
#   SEMJOIN_JAVA   java used for the smoke test (and as JAVA_HOME for Maven if JAVA_HOME is unset). Default: java.
#                  AU-Join needs Java >= 8; Java 17 is what we test with. On torch, find one with `module avail java`.
#   MVN            Maven command. Default: mvn on PATH, otherwise Apache Maven $MAVEN_VERSION is downloaded
#                  (~9 MB, checksum-verified) into a temporary folder.
#   SEMJOIN_M2     Maven local repository to use (default: a temporary folder, deleted afterwards; ~65 MB of
#                  build dependencies are downloaded into it).
# Works on Linux x86_64 and macOS (bash 3.2+, curl or wget, git, tar).
set -euo pipefail

REPO_URL="https://github.com/HY-UDBMS/AU-Join.git"
REF="5378fea9458574d6d7c457430d08131369b078ae"  # upstream master, 2019-09-25 (the version the plan was checked on)
MAVEN_VERSION="3.9.9"
MAIN_CLASS="fi.helsinki.cs.udbms.MainJoinKt"

FROM=""; SRC=""; TEST=1
DEST="${SEMJOIN_HOME:-$HOME/.cache/semjoin}/aujoin"
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --src) SRC="$2"; shift 2 ;;
    --ref) REF="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    --no-test) TEST=0; shift ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

JAVA="${SEMJOIN_JAVA:-java}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/semjoin_aujoin_setup.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
log() { echo "[aujoin setup] $*"; }

sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
sha512() { if command -v sha512sum >/dev/null 2>&1; then sha512sum "$1" | cut -d' ' -f1; else shasum -a 512 "$1" | cut -d' ' -f1; fi; }
fetch() {  # fetch URL OUT
  if command -v curl >/dev/null 2>&1; then curl -fsSL --retry 3 -o "$2" "$1"; else wget -q -O "$2" "$1"; fi
}

find_mvn() {
  if [ -n "${MVN:-}" ]; then echo "$MVN"; return; fi
  if command -v mvn >/dev/null 2>&1; then command -v mvn; return; fi
  local base="https://archive.apache.org/dist/maven/maven-3/$MAVEN_VERSION/binaries"
  local tgz="$WORK/apache-maven-$MAVEN_VERSION-bin.tar.gz"
  log "mvn not found; downloading Apache Maven $MAVEN_VERSION" >&2
  fetch "$base/apache-maven-$MAVEN_VERSION-bin.tar.gz" "$tgz"
  fetch "$base/apache-maven-$MAVEN_VERSION-bin.tar.gz.sha512" "$tgz.sha512"
  if [ "$(sha512 "$tgz")" != "$(cut -d' ' -f1 < "$tgz.sha512")" ]; then
    echo "Maven download checksum mismatch" >&2; exit 1
  fi
  tar -xzf "$tgz" -C "$WORK"
  echo "$WORK/apache-maven-$MAVEN_VERSION/bin/mvn"
}

if [ -n "$FROM" ]; then
  # ---- copy a ready build --------------------------------------------------------------------------------------
  JAR="$(ls "$FROM"/au-join*.jar 2>/dev/null | head -n 1 || true)"
  [ -n "$JAR" ] || { echo "no au-join*.jar in $FROM" >&2; exit 1; }
  [ -d "$FROM/lib" ] || { echo "no lib/ folder in $FROM" >&2; exit 1; }
  LIBDIR="$FROM/lib"
  ORIGIN="copied from $(cd "$FROM" && pwd -P)"
else
  # ---- build from source ---------------------------------------------------------------------------------------
  if [ -z "$SRC" ]; then
    command -v git >/dev/null 2>&1 || { echo "git is required to clone AU-Join (or use --src/--from)" >&2; exit 1; }
    log "cloning $REPO_URL at $REF"
    git clone --quiet "$REPO_URL" "$WORK/src"
    git -C "$WORK/src" checkout --quiet "$REF"
    SRC="$WORK/src"
  else
    # build a copy, so the checkout is left untouched
    mkdir -p "$WORK/src" && cp -R "$SRC/pom.xml" "$SRC/src" "$WORK/src/"
    REF="$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo "unknown (local --src)")"
    SRC="$WORK/src"
  fi
  if [ -z "${JAVA_HOME:-}" ] && [ -n "${SEMJOIN_JAVA:-}" ]; then
    _java="$(command -v "$SEMJOIN_JAVA" 2>/dev/null || echo "$SEMJOIN_JAVA")"   # "java" -> its real path
    JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$_java" 2>/dev/null || echo "$_java")")")"; export JAVA_HOME
  fi
  MVN_CMD="$(find_mvn)"
  M2="${SEMJOIN_M2:-$WORK/m2}"
  log "building with $MVN_CMD (local repository $M2)"
  (cd "$SRC" && "$MVN_CMD" -B -q -Dmaven.repo.local="$M2" -DskipTests package \
      dependency:copy-dependencies -DincludeScope=runtime -DoutputDirectory=target/lib)
  JAR="$(ls "$SRC"/target/au-join*.jar | head -n 1)"
  LIBDIR="$SRC/target/lib"
  ORIGIN="built from $REPO_URL at $REF"
fi

# ---- install ---------------------------------------------------------------------------------------------------
mkdir -p "$DEST"
rm -rf "$DEST/lib" "$DEST/au-join.jar"
mkdir -p "$DEST/lib"
cp "$JAR" "$DEST/au-join.jar"
cp "$LIBDIR"/*.jar "$DEST/lib/"
{
  echo "origin: $ORIGIN"
  echo "installed: $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(uname -sm)"
  echo "au-join.jar sha256: $(sha256 "$DEST/au-join.jar")"
  echo "lib: $(cd "$DEST/lib" && ls | tr '\n' ' ')"
} > "$DEST/VERSION"
log "installed into $DEST"
cat "$DEST/VERSION"

# ---- smoke test --------------------------------------------------------------------------------------------------
if [ "$TEST" = 1 ]; then
  command -v "$JAVA" >/dev/null 2>&1 || { echo "java not found ($JAVA): set SEMJOIN_JAVA to run AU-Join" >&2; exit 1; }
  printf '0\t0:united;1:states;2:of;3:america\n1\t0:germany\n' > "$WORK/l1.txt"
  printf '0\t0:united;1:states\n1\t0:germny\n' > "$WORK/l2.txt"
  "$JAVA" -Dfile.encoding=UTF-8 -cp "$DEST/au-join.jar:$DEST/lib/*" "$MAIN_CLASS" --jaccard 3 \
      --verify-squareimp-improved --filter-fast -c 1 -o "$WORK/out.csv" 0.3 "$WORK/l1.txt" "$WORK/l2.txt" \
      > "$WORK/smoke.log" 2>&1 || { cat "$WORK/smoke.log" >&2; echo "smoke test FAILED" >&2; exit 1; }
  n=$(($(wc -l < "$WORK/out.csv") - 1))
  [ "$n" -ge 1 ] || { cat "$WORK/smoke.log" >&2; echo "smoke test FAILED: no pairs" >&2; exit 1; }
  log "smoke test OK ($("$JAVA" -version 2>&1 | head -n 1); $n pairs)"
fi
