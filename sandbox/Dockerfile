# linux/amd64-only: sandbox/release-wheels.txt pins x86_64 pypdfium2 wheel hashes and libpdfium.so sha256.
FROM python:3.11-slim AS base

ARG TARGETARCH
RUN test "${TARGETARCH:-amd64}" = "amd64" || (echo "harnyx-sandbox only supports linux/amd64 (got ${TARGETARCH})" >&2 && exit 1)

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 1000 harnyx \
  && mkdir -p /sandbox/queries /gate \
  && chown harnyx:harnyx /sandbox /sandbox/queries

RUN apt-get update \
  && apt-get install -y --no-install-recommends ca-certificates \
  && update-ca-certificates --fresh \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY sandbox/release-wheels.txt ./sandbox/release-wheels.txt

RUN --mount=type=cache,target=/root/.cache/pip \
  python -m pip install --upgrade "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70" \
  && python -m pip install "certifi>=2026.10.19" \
  && python -m pip install --only-binary=:all: --no-deps --require-hashes -r ./sandbox/release-wheels.txt \
  && python -c 'import hashlib, pathlib, pypdfium2_raw, sysconfig; \
so = pathlib.Path(pypdfium2_raw.__file__).with_name("libpdfium.so"); \
expected = "c76dc0f7839644bfa7c3e3107a6068df714e339c861bb7d4519907b821d427f9"; \
actual = hashlib.sha256(so.read_bytes()).hexdigest(); \
assert actual == expected, f"libpdfium.so sha256 mismatch: {actual} != {expected}"; \
site = pathlib.Path(sysconfig.get_paths()["purelib"]); \
required = [ \
  site / "pypdfium2-5.15.2.dist-info/licenses/LICENSES/Apache-2.0.txt", \
  site / "pypdfium2-5.15.2.dist-info/licenses/BUILD_LICENSES/pdfium.txt", \
  site / "pillow-13.0.0.dist-info/licenses/LICENSE", \
]; \
missing = [str(p) for p in required if not p.is_file()]; \
assert not missing, f"missing wheel license notices: {missing}"'

COPY packages/miner-sdk/pyproject.toml ./packages/miner-sdk/pyproject.toml
COPY packages/miner-sdk/README.md ./packages/miner-sdk/README.md
COPY packages/miner-sdk/src ./packages/miner-sdk/src
COPY sandbox/pyproject.toml ./sandbox/pyproject.toml
COPY sandbox/README.md ./sandbox/README.md
COPY sandbox/src ./sandbox/src

RUN --mount=type=cache,target=/root/.cache/pip \
  python -m pip install ./packages/miner-sdk ./sandbox

ARG SOURCE_REVISION=""

ENV SOURCE_REVISION="${SOURCE_REVISION}"

LABEL ai.harnyx.sandbox.query-cgroup-isolation="v1"

USER harnyx

ENTRYPOINT ["harnyx-sandbox"]
CMD ["--serve"]
