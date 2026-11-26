# Vendored components

- `vendor/verl`: the modified verl/SenseNova-MARS runtime snapshot used by this
  training integration. The upstream verl Apache-2.0 license and copyright
  headers are retained; SenseNova-MARS's MIT notice is in
  `vendor/SenseNova-LICENSE`.
- `vendor/native-summary`: the native SenseNova summary adapter, covered by the
  retained SenseNova notice. Inference is provided by local model services.
- GPU FAISS is built separately from
  `facebookresearch/faiss@67048528df15a3c17bb5257b4b5733e9545938a5`; its MIT
  license is copied beside the locally built runtime. Binaries are not in Git.

Model weights and dataset content are downloaded from their publishers and keep
their respective licenses; they are not bundled into this repository.
