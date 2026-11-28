.PHONY: code audit lint docs check fix nextest test nextest-cov test-cov clean upgrade requirements

# The same targets as voice-notes, so both repos are checked the same way.
# Every cargo command uses --all-features so the `test-support` feature is built and tested too.

# --- Developer targets (require extra tools; see `make requirements`) ---

# Read-only: reports problems but never rewrites files. `git status` stays clean.
# CI calls `lint`, `audit`, `docs` and `nextest` directly, so local and CI checks are the same.
code: audit lint docs

audit:
	@echo "voice-core: supply chain check\n"
	@rustup run nightly cargo machete
	@rustup run nightly cargo audit
	@rustup run nightly cargo deny --log-level error check
	@typos

lint:
	@echo "voice-core: lint\n"
	@rustup run nightly cargo fmt --all --check
	@rustup run nightly cargo clippy --all-targets --all-features -- --deny warnings
	@rustup run nightly cargo test --doc --all-features

# Checks that the docs match the code (module tables, the menu). CI runs the same tests.
docs:
	@echo "voice-core: docs check\n"
	@PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts

# Mandatory before every push; CI runs the same checks on pull requests.
# Applies `cargo fix` and `cargo fmt` first, so it may rewrite files.
check:
	@echo "voice-core: cargo fix + fmt\n"
	@rustup run nightly cargo fix --allow-dirty --allow-staged --all-features
	@rustup run nightly cargo fmt --all
	@$(MAKE) --no-print-directory code nextest

# Applies the automatic fixers. Review the diff afterwards.
fix:
	@echo "voice-core: fix\n"
	@rustup run nightly cargo fmt --all
	@rustup run nightly cargo fix --allow-dirty --allow-no-vcs --allow-staged --all-features
	@rustup run nightly cargo clippy --fix --allow-dirty --allow-staged --all-targets --all-features -- --deny warnings

# --- Test targets ---

nextest:
	@echo "voice-core: test (nextest)\n"
	@rustup run nightly cargo nextest run --all-features

test:
	@echo "voice-core: test\n"
	@rustup run nightly cargo test --all-features

# --- Code coverage ---

nextest-cov:
	@echo "voice-core: code coverage (nextest)\n"
	@rustup run nightly cargo llvm-cov --all-features --open nextest

test-cov:
	@echo "voice-core: code coverage\n"
	@rustup run nightly cargo llvm-cov --all-features --open

# --- Misc ---

clean:
	cargo clean

# Updates the toolchain and dependencies. Rewrites Cargo.toml and Cargo.lock.
upgrade:
	@echo "voice-core: upgrade\n"
	@rustup update
	@rustup run nightly cargo update
	@rustup run nightly cargo upgrade --verbose

requirements:
	@echo "voice-core: requirements\n"
	@rustup update
	@rustup install nightly
	@rustup component add rustfmt clippy llvm-tools-preview --toolchain nightly
	@cargo install cargo-audit
	@cargo install cargo-deny
	@cargo install cargo-edit
	@cargo install cargo-llvm-cov
	@cargo install cargo-machete
	@cargo install cargo-nextest --locked
	@cargo install typos-cli
	@echo "Linux system packages (Debian/Ubuntu): sudo apt-get install -y libasound2-dev pkg-config build-essential"
	@echo "macOS needs no extra system packages."
