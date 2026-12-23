# Running on a device

- `device-check` is the check. It knows nothing about the device except for a
  clock, a place to print to and the flash, so every board runs the same code.
  `cargo test --release` in that directory runs it on simulated flash, with
  power cuts.
- `esp32` runs it on an ESP32, ESP32-S3, C3, C6 or H2.

Each time the device starts, it verifies everything that was committed before,
checks a vector index, commits ten more transactions and restarts, until there
are 1000 commits. You can press reset or pull the plug at any time.

## ESP32

The board needs at least 4 MB of flash. PSRAM is not used.

**This replaces the program and the partition table on the board.**

Install the tools once:

```sh
cargo +stable install --locked espflash

# ESP32 and ESP32-S3, which are not supported by the normal Rust toolchain
cargo +stable install --locked espup
espup install

# ESP32-C3, C6 and H2
rustup toolchain install stable --target riscv32imc-unknown-none-elf,riscv32imac-unknown-none-elf
```

On Linux and macOS, also run `. ~/export-esp.sh` in each new terminal before
building for the ESP32 or ESP32-S3.

Connect the board, and in the `esp32` directory run one of

```sh
cargo +esp esp32s3
cargo +esp esp32
cargo +stable esp32c3
cargo +stable esp32c6
cargo +stable esp32h2
```

It builds, flashes and then shows what the board prints. `PASS` follows each
round. After `FAIL` it stops and prints the reason. To check that a power cut
loses nothing, compare the last `committed` line before it with the `recovered`
line after it: that number must be the same or one higher.

To start over with an empty database, run
`espflash erase-region 0x210000 0x100000`.

## Other boards

Any NOR flash with an `embedded-storage` driver works through `NorFlashRange`.
For other flash, implement `FlashHardware`. Then implement `device_check::Board`
and call `device_check::run`; `esp32/src/main.rs` is an example.

Chips without atomic compare-and-swap, such as the Cortex-M0+ and the ESP32-C3,
need a `portable-atomic` feature. The HAL may have selected one already.
Otherwise the build fails with an explanation; see the comment in the
`Cargo.toml` of shodh-redb.
