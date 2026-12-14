# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.7](https://github.com/spiraldb/alp/compare/v0.0.6...v0.0.7) - 2026-12-14

### Other

- *(alp-rd)* fuse dictionary decode with output writes ([#157](https://github.com/spiraldb/alp/pull/157))
- *(deps)* update rust to v1.100.1 ([#164](https://github.com/spiraldb/alp/pull/164))

## [0.0.6](https://github.com/spiraldb/alp/compare/v0.0.5...v0.0.6) - 2026-11-17

### Other

- Mark encode entry points and hot loops #[inline] ([#156](https://github.com/spiraldb/alp/pull/156))
- pin toolchain to stable 1.100.0 ([#155](https://github.com/spiraldb/alp/pull/155))
- Add benchmarking guide and apply it to the benchmarks ([#153](https://github.com/spiraldb/alp/pull/153))

## [0.0.5](https://github.com/spiraldb/alp/compare/v0.0.4...v0.0.5) - 2026-11-16

### Fixed

- *(deps)* update rust crate fastlanes to 0.8 ([#147](https://github.com/spiraldb/alp/pull/147))
- *(deps)* update cargo non-major dependencies ([#123](https://github.com/spiraldb/alp/pull/123))

### Other

- Add ALP decode benchmarks ([#150](https://github.com/spiraldb/alp/pull/150))
- [**breaking**] make fastlanes a dev-dependency ([#140](https://github.com/spiraldb/alp/pull/140))
- *(alp)* optimize exception compaction and exponent search ([#141](https://github.com/spiraldb/alp/pull/141))
- *(alp-rd)* add compile-time NEON and runtime AVX-512F dictionary lookup ([#143](https://github.com/spiraldb/alp/pull/143))
- use map+collect in `ALPFloat::decode` ([#121](https://github.com/spiraldb/alp/pull/121))
- *(deps)* update rust crate criterion to v6 ([#148](https://github.com/spiraldb/alp/pull/148))
- *(deps)* lock file maintenance ([#149](https://github.com/spiraldb/alp/pull/149))
- *(deps)* update rust to nightly-2026-11-12 ([#146](https://github.com/spiraldb/alp/pull/146))
- *(deps)* update rust to nightly-2026-11-01 ([#137](https://github.com/spiraldb/alp/pull/137))
- *(deps)* update rust crate criterion to v5.0.3 ([#136](https://github.com/spiraldb/alp/pull/136))
- *(deps)* update rust to nightly-2026-10-12 ([#130](https://github.com/spiraldb/alp/pull/130))
- *(deps)* update rust to nightly-2026-09-27 ([#126](https://github.com/spiraldb/alp/pull/126))
- *(deps)* update rust to nightly-2026-09-21 ([#122](https://github.com/spiraldb/alp/pull/122))

## [0.0.4](https://github.com/spiraldb/alp/compare/v0.0.3...v0.0.4) - 2026-09-08

### Other

- Sample contiguous runs in the ALP exponent search ([#113](https://github.com/spiraldb/alp/pull/113))
- *(deps)* update rust to nightly-2026-08-30 ([#112](https://github.com/spiraldb/alp/pull/112))
- *(deps)* update rust to nightly-2026-08-24 ([#109](https://github.com/spiraldb/alp/pull/109))

## [0.0.3](https://github.com/spiraldb/alp/compare/v0.0.2...v0.0.3) - 2026-08-18

### Other

- Consider equal exponents during ALP selection ([#106](https://github.com/spiraldb/alp/pull/106))
- *(deps)* update rust to nightly-2026-08-16 ([#105](https://github.com/spiraldb/alp/pull/105))
- *(deps)* lock file maintenance ([#103](https://github.com/spiraldb/alp/pull/103))
- *(deps)* update rust to nightly-2026-08-09 ([#101](https://github.com/spiraldb/alp/pull/101))

## [0.0.2](https://github.com/spiraldb/alp/compare/v0.0.1...v0.0.2) - 2026-07-30

### Added

- entrypoint functions for main the ALP components ([#14](https://github.com/spiraldb/alp/pull/14))

### Fixed

- *(deps)* update cargo non-major dependencies ([#91](https://github.com/spiraldb/alp/pull/91))
- *(deps)* update cargo non-major dependencies to 0.15.0 ([#75](https://github.com/spiraldb/alp/pull/75))
- *(deps)* update cargo non-major dependencies ([#49](https://github.com/spiraldb/alp/pull/49))
- *(deps)* update rust crate serde to v1.0.226 ([#47](https://github.com/spiraldb/alp/pull/47))
- *(deps)* update rust crate serde to v1.0.225 ([#46](https://github.com/spiraldb/alp/pull/46))
- *(deps)* update rust crate fastlanes to v0.2.2 ([#45](https://github.com/spiraldb/alp/pull/45))
- *(deps)* update rust crate serde to v1.0.223 ([#43](https://github.com/spiraldb/alp/pull/43))
- *(deps)* update rust crate serde to v1.0.221 ([#42](https://github.com/spiraldb/alp/pull/42))
- *(deps)* update rust crate fastlanes to v0.2.1 ([#41](https://github.com/spiraldb/alp/pull/41))
- *(deps)* update rust crate fastlanes to 0.2 ([#36](https://github.com/spiraldb/alp/pull/36))
- *(deps)* update rust crate serde to v1.0.218 ([#23](https://github.com/spiraldb/alp/pull/23))
- *(deps)* update rust crate serde to v1.0.217 ([#17](https://github.com/spiraldb/alp/pull/17))
- *(deps)* update rust crate serde to v1.0.216 ([#15](https://github.com/spiraldb/alp/pull/15))

### Other

- Polish docs ([#95](https://github.com/spiraldb/alp/pull/95))
- *(deps)* lock file maintenance ([#93](https://github.com/spiraldb/alp/pull/93))
- *(deps)* update rust to nightly-2026-07-30 ([#90](https://github.com/spiraldb/alp/pull/90))
- Optimise RDEncoder logic ([#86](https://github.com/spiraldb/alp/pull/86))
- Add ALP-RD RDEncoder benchmarks ([#87](https://github.com/spiraldb/alp/pull/87))
- Migrate to 2024 edition and add an msrv check ([#85](https://github.com/spiraldb/alp/pull/85))
- Port all the changes from vortex-alp to this crate ([#83](https://github.com/spiraldb/alp/pull/83))
- *(deps)* update rust to nightly-2026-07-26 ([#82](https://github.com/spiraldb/alp/pull/82))
- *(deps)* lock file maintenance ([#67](https://github.com/spiraldb/alp/pull/67))
- *(deps)* update rust to nightly-2026-07-06 ([#76](https://github.com/spiraldb/alp/pull/76))
- *(deps)* update rust-toolchain non-major dependencies ([#74](https://github.com/spiraldb/alp/pull/74))
- *(deps)* update rust-toolchain non-major dependencies to nightly-2026-06-16 ([#73](https://github.com/spiraldb/alp/pull/73))
- *(deps)* update cargo non-major dependencies to v0.5.2 ([#72](https://github.com/spiraldb/alp/pull/72))
- *(deps)* update cargo non-major dependencies to v0.5.1 ([#71](https://github.com/spiraldb/alp/pull/71))
- *(deps)* update rust to nightly-2026-06-01 ([#69](https://github.com/spiraldb/alp/pull/69))
- clean up publish ([#68](https://github.com/spiraldb/alp/pull/68))
- *(deps)* update rust to nightly-2026-05-24 ([#66](https://github.com/spiraldb/alp/pull/66))
- *(deps)* update mozilla-actions/sccache-action action to v0.0.10 ([#64](https://github.com/spiraldb/alp/pull/64))
- *(deps)* lock file maintenance ([#61](https://github.com/spiraldb/alp/pull/61))
- *(deps)* lock file maintenance ([#60](https://github.com/spiraldb/alp/pull/60))
- *(deps)* lock file maintenance ([#59](https://github.com/spiraldb/alp/pull/59))
- *(deps)* lock file maintenance ([#58](https://github.com/spiraldb/alp/pull/58))
- *(deps)* pin dependencies ([#37](https://github.com/spiraldb/alp/pull/37))
- *(deps)* update actions/checkout action to v6 ([#52](https://github.com/spiraldb/alp/pull/52))
- *(deps)* lock file maintenance ([#56](https://github.com/spiraldb/alp/pull/56))
- *(deps)* lock file maintenance ([#55](https://github.com/spiraldb/alp/pull/55))
- *(deps)* lock file maintenance ([#54](https://github.com/spiraldb/alp/pull/54))
- *(deps)* lock file maintenance ([#53](https://github.com/spiraldb/alp/pull/53))
- *(deps)* lock file maintenance ([#50](https://github.com/spiraldb/alp/pull/50))
- *(deps)* update actions/checkout digest to 93cb6ef ([#51](https://github.com/spiraldb/alp/pull/51))
- *(deps)* lock file maintenance ([#44](https://github.com/spiraldb/alp/pull/44))
- *(deps)* lock file maintenance ([#40](https://github.com/spiraldb/alp/pull/40))
- *(deps)* update actions/checkout action to v5 ([#39](https://github.com/spiraldb/alp/pull/39))
- *(deps)* lock file maintenance ([#38](https://github.com/spiraldb/alp/pull/38))
- *(deps)* lock file maintenance ([#34](https://github.com/spiraldb/alp/pull/34))
- *(deps)* lock file maintenance ([#33](https://github.com/spiraldb/alp/pull/33))
- *(deps)* lock file maintenance ([#32](https://github.com/spiraldb/alp/pull/32))
- *(deps)* lock file maintenance ([#31](https://github.com/spiraldb/alp/pull/31))
- *(deps)* update mozilla-actions/sccache-action action to v0.0.9 ([#30](https://github.com/spiraldb/alp/pull/30))
- Port over fixes from vortex repo ([#28](https://github.com/spiraldb/alp/pull/28))
- Add ci ([#25](https://github.com/spiraldb/alp/pull/25))
- *(deps)* lock file maintenance ([#24](https://github.com/spiraldb/alp/pull/24))
- *(deps)* lock file maintenance ([#22](https://github.com/spiraldb/alp/pull/22))
- *(deps)* lock file maintenance ([#21](https://github.com/spiraldb/alp/pull/21))
- *(deps)* lock file maintenance ([#20](https://github.com/spiraldb/alp/pull/20))
- *(deps)* lock file maintenance ([#19](https://github.com/spiraldb/alp/pull/19))
- *(deps)* lock file maintenance ([#18](https://github.com/spiraldb/alp/pull/18))
- *(deps)* lock file maintenance ([#16](https://github.com/spiraldb/alp/pull/16))
- Lock file maintenance ([#13](https://github.com/spiraldb/alp/pull/13))
- Lock file maintenance ([#12](https://github.com/spiraldb/alp/pull/12))
- Update Rust crate serde to v1.0.215 ([#11](https://github.com/spiraldb/alp/pull/11))
- Lock file maintenance ([#10](https://github.com/spiraldb/alp/pull/10))
- Update Rust crate serde to v1.0.214 ([#9](https://github.com/spiraldb/alp/pull/9))
- Lock file maintenance ([#8](https://github.com/spiraldb/alp/pull/8))
- Update Rust crate serde to v1.0.213 ([#7](https://github.com/spiraldb/alp/pull/7))
- Update Rust crate serde to v1.0.211 ([#6](https://github.com/spiraldb/alp/pull/6))
- Lock file maintenance ([#5](https://github.com/spiraldb/alp/pull/5))
